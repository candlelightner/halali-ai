"""Game-state neural network architectures for Halali.

All models consume the exact structured public Markov state tensor of shape
(B, 36, 7, 7) and output a dictionary:
  - "policy_logits": (B, 1421) logits over the (29, 7, 7) canonical action space
  - "wdl_logits":    (B, 3) logits for [Loss, Draw, Win] from current player's view
  - "score_diff":    (B,) predicted normalized final score diff (my - opp) / 30.0
  - "margin_logits" (optional): exact final score margins from -168 to +168
  - "value":         (B,) scalar expected outcome P(Win) - P(Loss) in [-1, 1]
"""

from typing import Dict, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from halali.constants import (
    ACTION_SPACE_SIZE,
    BOARD_SIZE,
    OBS_CHANNELS,
    TOTAL_ACTION_PLANES,
)


# All 48 tiles together are worth 168 points. Each can score at most once.
MAX_MARGIN = 168
MARGIN_BINS = 2 * MAX_MARGIN + 1


def value_from_wdl(wdl_logits: torch.Tensor) -> torch.Tensor:
    """Convert (B, 3) [Loss, Draw, Win] logits to scalar value P(Win) - P(Loss)."""
    probs = F.softmax(wdl_logits, dim=-1)
    return probs[..., 2] - probs[..., 0]


class GlobalPoolingSEBlock(nn.Module):
    """KataGo-inspired Residual Block with Mean+Max Global Pooling Squeeze-Excitation."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

        hidden = max(channels // reduction, 16)
        # Takes both global average and global max pooling (2 * C)
        self.se = nn.Sequential(
            nn.Linear(2 * channels, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, 2 * channels),  # produces scale (gamma) + shift (beta)
        )
        # Zero-init final SE bias/weight scale near identity for stable deep training
        nn.init.zeros_(self.se[-1].weight)
        nn.init.zeros_(self.se[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))

        # Global mean + max pooling
        g_mean = h.mean(dim=(2, 3))
        g_max = h.amax(dim=(2, 3))
        g = self.se(torch.cat([g_mean, g_max], dim=-1))
        gamma, beta = g.chunk(2, dim=-1)
        h = h * (1.0 + torch.tanh(gamma).unsqueeze(-1).unsqueeze(-1)) + beta.unsqueeze(-1).unsqueeze(-1)
        return F.silu(x + h, inplace=True)


class SpatialPolicyValueHeads(nn.Module):
    """Shared spatial policy head (29x7x7 -> 1421) + WDL & score-margin value heads."""

    def __init__(self, channels: int, policy_hidden: int = 64, value_hidden: int = 128, cls_dim: int = 0):
        super().__init__()
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, policy_hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(policy_hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(policy_hidden, TOTAL_ACTION_PLANES, kernel_size=1),
        )
        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        # Combine global mean+max of full trunk + 32*49 spatial summary + optional CLS
        val_in_dim = 2 * channels + 32 * 2 + cls_dim
        # Also include a compact strided spatial summary (3x3 avg pool -> 32*9 = 288)
        self.spatial_pool = nn.AdaptiveAvgPool2d((3, 3))
        val_in_dim += 32 * 9

        self.value_mlp = nn.Sequential(
            nn.Linear(val_in_dim, value_hidden),
            nn.SiLU(inplace=True),
            nn.Linear(value_hidden, value_hidden),
            nn.SiLU(inplace=True),
        )
        self.wdl_out = nn.Linear(value_hidden, 3)
        self.score_out = nn.Linear(value_hidden, 1)
        self.margin_head = None

    def forward(self, feat: torch.Tensor, cls_tok: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        b = feat.shape[0]
        p = self.policy_head(feat).reshape(b, ACTION_SPACE_SIZE)

        v_map = self.value_conv(feat)
        parts = [
            feat.mean(dim=(2, 3)),
            feat.amax(dim=(2, 3)),
            v_map.mean(dim=(2, 3)),
            v_map.amax(dim=(2, 3)),
            self.spatial_pool(v_map).reshape(b, -1),
        ]
        if cls_tok is not None:
            parts.append(cls_tok)
        v_h = self.value_mlp(torch.cat(parts, dim=-1))
        wdl_logits = self.wdl_out(v_h)
        score_diff = self.score_out(v_h).squeeze(-1)
        val = value_from_wdl(wdl_logits)
        result = {
            "policy_logits": p,
            "wdl_logits": wdl_logits,
            "score_diff": score_diff,
            "value": val,
        }

        if self.margin_head is not None:
            result["margin_logits"] = self.margin_head(v_h)
        return result


class HalaliSEResNet(nn.Module):
    """KataGo-style SE-ResNet for Halali game-state tensors (B, 36, 7, 7)."""

    def __init__(
        self,
        in_channels: int = OBS_CHANNELS,
        channels: int = 128,
        num_blocks: int = 8,
        policy_hidden: int = 64,
        value_hidden: int = 128,
    ):
        super().__init__()
        self.arch_name = f"se_resnet_{num_blocks}x{channels}"
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            *[GlobalPoolingSEBlock(channels) for _ in range(num_blocks)]
        )
        self.heads = SpatialPolicyValueHeads(
            channels=channels,
            policy_hidden=policy_hidden,
            value_hidden=value_hidden,
        )

    def forward(self, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.stem(obs)
        h = self.blocks(h)
        return self.heads(h)


class RelPos2DAttention(nn.Module):
    """Multi-head self-attention over 1 CLS + 49 board tokens with 2D relative position bias.

    Because Halali features long-range orthogonal slides (Foxes, Hunters, Birds),
    fixed Hunter rifle lines, and 4 edge exits, 2D relative offset bias (dr, dc)
    allows every square to attend directly along rows/columns in a single layer.
    """

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)

        # 2D relative offset table for 7x7 board: dr in [-6..6], dc in [-6..6] -> 13x13 = 169
        # Plus 3 special biases: CLS->spatial, spatial->CLS, CLS->CLS
        num_rel = (2 * BOARD_SIZE - 1) * (2 * BOARD_SIZE - 1) + 3
        self.rel_bias_table = nn.Parameter(torch.zeros(num_heads, num_rel))
        nn.init.trunc_normal_(self.rel_bias_table, std=0.02)

        # Precompute (50, 50) index matrix into rel_bias_table
        idx = torch.zeros(50, 50, dtype=torch.long)
        cls_cls = 169
        cls_sp = 170
        sp_cls = 171
        idx[0, 0] = cls_cls
        idx[0, 1:] = cls_sp
        idx[1:, 0] = sp_cls
        for sq1 in range(49):
            r1, c1 = divmod(sq1, BOARD_SIZE)
            for sq2 in range(49):
                r2, c2 = divmod(sq2, BOARD_SIZE)
                dr = (r2 - r1) + (BOARD_SIZE - 1)
                dc = (c2 - c1) + (BOARD_SIZE - 1)
                idx[sq1 + 1, sq2 + 1] = dr * (2 * BOARD_SIZE - 1) + dc
        self.register_buffer("rel_idx", idx, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        bias = self.rel_bias_table[:, self.rel_idx]  # (H, 50, 50)
        attn = attn + bias.unsqueeze(0)
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class TransformerBlock(nn.Module):
    """Pre-LayerNorm Transformer block with 2D relative position attention and GELU FFN."""

    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 3.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = RelPos2DAttention(dim, num_heads=num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class HalaliConvTransformer(nn.Module):
    """Hybrid 2-layer Conv Stem + 49-token Spatial Transformer with 2D Relative Position Bias.

    Combines local convolutional adjacency features (Bears/Lumberjacks/blockers)
    with full-board relational self-attention (Hunter rifle lines, Fox rook slides,
    global exit races, and card-counting probabilities).
    """

    def __init__(
        self,
        in_channels: int = OBS_CHANNELS,
        dim: int = 128,
        num_layers: int = 6,
        num_heads: int = 4,
        mlp_ratio: float = 3.0,
        policy_hidden: int = 64,
        value_hidden: int = 128,
    ):
        super().__init__()
        self.arch_name = f"conv_transformer_{num_layers}x{dim}_h{num_heads}"
        self.dim = dim
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        # Subtle absolute positional embedding (exit gates, center, corners have distinct roles)
        self.pos_embed = nn.Parameter(torch.zeros(1, 50, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, num_heads=num_heads, mlp_ratio=mlp_ratio) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(dim)
        self.heads = SpatialPolicyValueHeads(
            channels=dim,
            policy_hidden=policy_hidden,
            value_hidden=value_hidden,
            cls_dim=dim,
        )

    def forward(self, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        b = obs.shape[0]
        feat = self.stem(obs)  # (B, D, 7, 7)
        tokens = feat.flatten(2).transpose(1, 2)  # (B, 49, D)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, tokens], dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x)
        cls_out = x[:, 0]
        sp_out = x[:, 1:].transpose(1, 2).reshape(b, self.dim, BOARD_SIZE, BOARD_SIZE)
        # Residual fuse with local stem features
        sp_out = sp_out + feat
        return self.heads(sp_out, cls_tok=cls_out)


class HalaliHybridAttnSEResNet(nn.Module):
    """Fused Architecture: KataGo Global-Pooling SE-ResNet + 2D RelPos Attention + Tile-Fate Head.

    Combines the two winning findings from Phases 3-5:
      - 2D Relative Position Self-Attention (best single-pass tactical policy along rows/cols)
      - KataGo Global-Pooling SE-ResNet (sharpest WDL value calibration under Chance-Node MCTS)
      - Auxiliary Tile-Fate Head (49x4 per-square dense supervision: 0=stays/empty, 1=cap_by_me,
        2=cap_by_opp, 3=exited_by_owner — Halali's equivalent of KataGo's Go ownership head).
    """

    def __init__(
        self,
        in_channels: int = OBS_CHANNELS,
        channels: int = 128,
        pre_se_blocks: int = 3,
        attn_layers: int = 2,
        post_se_blocks: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 3.0,
        policy_hidden: int = 64,
        value_hidden: int = 160,
    ):
        super().__init__()
        self.arch_name = f"hybrid_attn_se_{pre_se_blocks}s_{attn_layers}a_{post_se_blocks}s_c{channels}"
        self.channels = channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.pre_blocks = nn.Sequential(
            *[GlobalPoolingSEBlock(channels) for _ in range(pre_se_blocks)]
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, channels))
        self.pos_embed = nn.Parameter(torch.zeros(1, 50, channels))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.attn_blocks = nn.ModuleList(
            [TransformerBlock(channels, num_heads=num_heads, mlp_ratio=mlp_ratio) for _ in range(attn_layers)]
        )
        self.attn_norm = nn.LayerNorm(channels)

        self.post_blocks = nn.Sequential(
            *[GlobalPoolingSEBlock(channels) for _ in range(post_se_blocks)]
        )
        self.heads = SpatialPolicyValueHeads(
            channels=channels,
            policy_hidden=policy_hidden,
            value_hidden=value_hidden,
            cls_dim=channels,
        )
        # Auxiliary 4-class per-square Tile-Fate head (B, 4, 7, 7)
        # Optionally attach a trained forecast to bias flip priors during PUCT.
        self.flip_forecast = None
        self.flip_scale = 0.
        self.fate_head = nn.Sequential(
            nn.Conv2d(channels, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 4, kernel_size=1),
        )

    def forward(self, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        b = obs.shape[0]
        h = self.pre_blocks(self.stem(obs))  # (B, C, 7, 7)

        # 2D Relative Position Self-Attention stage
        tokens = h.flatten(2).transpose(1, 2)  # (B, 49, C)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, tokens], dim=1) + self.pos_embed
        for blk in self.attn_blocks:
            x = blk(x)
        x = self.attn_norm(x)
        cls_out = x[:, 0]
        sp_attn = x[:, 1:].transpose(1, 2).reshape(b, self.channels, BOARD_SIZE, BOARD_SIZE)

        # Residual fusion into post SE-ResNet refinement trunk
        h = self.post_blocks(h + sp_attn)
        out = self.heads(h, cls_tok=cls_out)
        out["fate_logits"] = self.fate_head(h)  # (B, 4, 7, 7)
        if self.flip_forecast is not None:
            delta = self.flip_forecast(h, obs)["delta"].clamp(-.25, .25)
            logits = out["policy_logits"].float()
            flips = logits[:, :49] + self.flip_scale * delta
            out["policy_logits"] = torch.cat((flips, logits[:, 49:]), dim=1)
        return out


def build_model(arch: str = "se_resnet_small", **kwargs) -> nn.Module:
    """Factory for standard Halali neural architectures."""
    presets = {
        "se_resnet_tiny": lambda: HalaliSEResNet(channels=64, num_blocks=4, policy_hidden=48, value_hidden=96, **kwargs),
        "se_resnet_small": lambda: HalaliSEResNet(channels=96, num_blocks=6, policy_hidden=64, value_hidden=128, **kwargs),
        "se_resnet_med": lambda: HalaliSEResNet(channels=128, num_blocks=8, policy_hidden=64, value_hidden=128, **kwargs),
        "se_resnet_large": lambda: HalaliSEResNet(channels=160, num_blocks=10, policy_hidden=80, value_hidden=160, **kwargs),
        "conv_transformer_small": lambda: HalaliConvTransformer(dim=96, num_layers=4, num_heads=4, policy_hidden=64, value_hidden=128, **kwargs),
        "conv_transformer_med": lambda: HalaliConvTransformer(dim=128, num_layers=6, num_heads=4, policy_hidden=64, value_hidden=128, **kwargs),
        "hybrid_attn_se_small": lambda: HalaliHybridAttnSEResNet(
            channels=96, pre_se_blocks=2, attn_layers=2, post_se_blocks=3, num_heads=4, policy_hidden=64, value_hidden=128, **kwargs
        ),
        "hybrid_attn_se_med": lambda: HalaliHybridAttnSEResNet(
            channels=128, pre_se_blocks=3, attn_layers=2, post_se_blocks=4, num_heads=4, policy_hidden=64, value_hidden=160, **kwargs
        ),
        "hybrid_attn_se_large": lambda: HalaliHybridAttnSEResNet(
            channels=176, pre_se_blocks=4, attn_layers=3, post_se_blocks=5, num_heads=4, policy_hidden=80, value_hidden=192, **kwargs
        ),
    }
    if arch in ("hybrid_attn_se_large_counts", "hybrid_attn_se_large_probabilities"):
        from models.flip_forecast import PublicInput
        model = presets["hybrid_attn_se_large"]()
        model.stem[0] = PublicInput(model.stem[0], arch.rsplit("_", 1)[1])
        model.arch_name = arch
        return model
    if arch == "hybrid_attn_se_large_distribution":
        model = presets["hybrid_attn_se_large"]()
        model.heads.margin_head = nn.Sequential(
            nn.Linear(model.heads.score_out.in_features, 256), nn.SiLU(),
            nn.Linear(256, MARGIN_BINS),
        )
        model.arch_name = arch
        return model
    if arch in ("halaliformer_base", "halaliformer_med", "halaliformer_large", "halaliformer_base_notact"):
        from models.halaliformer import HalaliFormer
        cfgs = {
            "halaliformer_base": dict(dim=192, num_layers=8, num_heads=8, ffn_hidden=512, policy_dim=64, value_hidden=256, use_tactical_planes=True),
            "halaliformer_base_notact": dict(dim=192, num_layers=8, num_heads=8, ffn_hidden=512, policy_dim=64, value_hidden=256, use_tactical_planes=False),
            "halaliformer_med": dict(dim=224, num_layers=8, num_heads=8, ffn_hidden=576, policy_dim=64, value_hidden=256, use_tactical_planes=True),
            "halaliformer_large": dict(dim=256, num_layers=10, num_heads=8, ffn_hidden=672, policy_dim=64, value_hidden=256, use_tactical_planes=True),
        }
        return HalaliFormer(arch_name=arch, **cfgs[arch], **kwargs)
    if arch not in presets:
        raise ValueError(f"Unknown arch '{arch}'. Available: {sorted(presets.keys())}")
    return presets[arch]()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class EnsembleModel(nn.Module):
    """Search-time architectural ensemble averaging policy log-probs, WDL probs, and score diff."""

    def __init__(self, models: list[nn.Module], weights: Optional[list[float]] = None):
        super().__init__()
        self.models = nn.ModuleList(models)
        if weights is None:
            w = [1.0 / len(models)] * len(models)
        else:
            s = sum(weights)
            w = [float(x) / s for x in weights]
        self.weights = w

    def forward(self, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        pol_logp = None
        wdl_prob = None
        score_acc = None
        for m, w in zip(self.models, self.weights):
            out = m(obs)
            lp = F.log_softmax(out["policy_logits"].float(), dim=-1)
            wp = F.softmax(out["wdl_logits"].float(), dim=-1)
            sc = out["score_diff"].float()
            pol_logp = lp * w if pol_logp is None else pol_logp + lp * w
            wdl_prob = wp * w if wdl_prob is None else wdl_prob + wp * w
            score_acc = sc * w if score_acc is None else score_acc + sc * w
        return {
            "policy_logits": pol_logp,
            "wdl_logits": torch.log(wdl_prob.clamp_min(1e-7)),
            "score_diff": score_acc,
        }


class DistributionSearch(nn.Module):
    """Use E[tanh(margin/30)] in the existing search utility, keeping WDL unchanged."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        device = next(model.parameters()).device
        support = torch.arange(-MAX_MARGIN, MAX_MARGIN + 1, device=device, dtype=torch.float32)
        self.register_buffer("utilities", torch.tanh(support / 30), persistent=False)
        self.eval()

    def forward(self, obs):
        out = self.model(obs)
        probs = out["margin_logits"].float().softmax(-1)
        utility = (probs * self.utilities).sum(-1)
        # The existing CPU/GPU search interface applies tanh to score_diff.
        out["score_diff"] = torch.atanh(utility.clamp(-0.999999, 0.999999))
        return out


def margin_forecast(logits: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Summarize final material from the side to move. A deficit can coexist with a draw."""
    if logits.ndim != 2 or logits.shape[1] != MARGIN_BINS:
        raise ValueError(f"Expected (batch, {MARGIN_BINS}) margin logits")
    probs = logits.float().softmax(-1)
    support = torch.arange(-MAX_MARGIN, MAX_MARGIN + 1, device=logits.device)
    cdf = probs.cumsum(-1)
    return {
        "probabilities": probs,
        "mean_points": (probs * support).sum(-1),
        "p_behind_20_plus": cdf[:, MAX_MARGIN - 20],
        "p10_points": (cdf < .10).sum(-1) - MAX_MARGIN,
        "p90_points": (cdf < .90).sum(-1) - MAX_MARGIN,
    }
