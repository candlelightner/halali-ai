"""HalaliFormer: BatchNorm-free 2D-RelPos Transformer with Lc0 src×dst policy head
and KataGo-style multi-horizon tactical auxiliary heads.

Directly addresses the empirical Track 18 failure modes:
  1. Long-range Hunter/Fox vision cliff at dist >= 4 (8–10 full-board attention layers
     with 8 heads + QK-RMSNorm + 2D relative position bias).
  2. Source-only 1x1 policy head blindness (Lc0-style Q(src)·K(dst) attention policy
     matching source square features directly with destination / exit-gate features).
  3. BatchNorm fine-tuning shock & plasticity loss (zero BatchNorm2d anywhere; Pre-RMSNorm).
  4. Suicidal flip & ray blindness (56-plane public input = 36 raw + 10 exact public flip
     odds + 10 exact C++ tactical & flip-risk planes from track17_features.cpp).
  5. Long-game credit assignment & despair collapse (6-ply & 16-ply short-horizon value
     and score-delta heads, opponent-reply policy head, soft policy head, tile-fate head).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from halali.constants import (
    ACTION_SPACE_SIZE,
    BOARD_SIZE,
    DC,
    DR,
    INITIAL_TILE_COUNTS,
    NUM_MOVE_PLANES,
    NUM_SQUARES,
    OBS_CHANNELS,
    TOTAL_ACTION_PLANES,
)
from models.flip_forecast import _odds
from models.networks import value_from_wdl

TACTICAL_CHANNELS = 10
ODDS_CHANNELS = 10
HALALIFORMER_IN_CHANNELS = OBS_CHANNELS + ODDS_CHANNELS + TACTICAL_CHANNELS  # 56


def _build_dst_index_table() -> torch.Tensor:
    """Precompute (28, 49) destination token index for every move action.

    Token indices:
      0..48 : on-board destination square (nr * 7 + nc)
      49    : shared D4-invariant off-board exit gate token ((-1,3), (3,7), (7,3), (3,-1))
      50    : out-of-bounds illegal placeholder (always masked out by legal mask)
    """
    tbl = torch.full((NUM_MOVE_PLANES, NUM_SQUARES), 50, dtype=torch.long)
    exit_coords = {(-1, 3), (3, 7), (7, 3), (3, -1)}
    for d in range(4):
        for dist in range(1, 8):
            plane = d * 7 + (dist - 1)
            for sq in range(NUM_SQUARES):
                r, c = divmod(sq, BOARD_SIZE)
                nr = r + DR[d] * dist
                nc = c + DC[d] * dist
                if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                    tbl[plane, sq] = nr * BOARD_SIZE + nc
                elif (nr, nc) in exit_coords:
                    tbl[plane, sq] = 49
    return tbl


def _build_d4_orbit_index() -> torch.Tensor:
    """Map each of the 49 board squares to its D4 symmetry orbit id in 0..9."""
    orbits = {}
    idx = torch.zeros(NUM_SQUARES, dtype=torch.long)
    for sq in range(NUM_SQUARES):
        r, c = divmod(sq, BOARD_SIZE)
        rr = min(r, BOARD_SIZE - 1 - r)
        cc = min(c, BOARD_SIZE - 1 - c)
        key = (min(rr, cc), max(rr, cc))
        if key not in orbits:
            orbits[key] = len(orbits)
        idx[sq] = orbits[key]
    assert len(orbits) == 10
    return idx


def _build_rel_pos_index() -> torch.Tensor:
    """Precompute (50, 50) 2D relative position index for [CLS] + 49 board tokens."""
    span = 2 * BOARD_SIZE - 1  # 13
    num_sp = span * span  # 169
    idx = torch.zeros((50, 50), dtype=torch.long)
    idx[0, 0] = num_sp
    idx[0, 1:] = num_sp + 1
    idx[1:, 0] = num_sp + 2
    for sq1 in range(NUM_SQUARES):
        r1, c1 = divmod(sq1, BOARD_SIZE)
        for sq2 in range(NUM_SQUARES):
            r2, c2 = divmod(sq2, BOARD_SIZE)
            dr = (r2 - r1) + (BOARD_SIZE - 1)
            dc = (c2 - c1) + (BOARD_SIZE - 1)
            idx[sq1 + 1, sq2 + 1] = dr * span + dc
    return idx


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (zero batch statistics, RL-stable)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm * self.weight.float()).to(x.dtype)


class RelPos2DQKNormAttention(nn.Module):
    """Multi-head 2D relative-position attention with QK-RMSNorm for stable deep RL."""

    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)

        num_rel = (2 * BOARD_SIZE - 1) ** 2 + 3  # 172
        self.rel_bias = nn.Parameter(torch.zeros(num_heads, num_rel))
        nn.init.trunc_normal_(self.rel_bias, std=0.02)
        self.register_buffer("rel_idx", _build_rel_pos_index(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each (B, N, H, D)
        q = self.q_norm(q).transpose(1, 2)  # (B, H, N, D)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        bias = self.rel_bias[:, self.rel_idx].unsqueeze(0).to(q.dtype)  # (1, H, 50, 50)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        out = out.transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class SwiGLUBlock(nn.Module):
    """Pre-RMSNorm Transformer block with QK-Norm 2D-RelPos Attention + SwiGLU FFN."""

    def __init__(self, dim: int, num_heads: int = 8, ffn_hidden: int = 512):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = RelPos2DQKNormAttention(dim, num_heads=num_heads)
        self.norm2 = RMSNorm(dim)
        self.w_gate_up = nn.Linear(dim, 2 * ffn_hidden, bias=False)
        self.w_down = nn.Linear(ffn_hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        h = self.norm2(x)
        gate, up = self.w_gate_up(h).chunk(2, dim=-1)
        x = x + self.w_down(F.silu(gate) * up)
        return x


class SrcDstPolicyHead(nn.Module):
    """Lc0-style bilinear src × dst attention policy head over all 1,421 Halali actions.

    For flip actions (plane 0): scores each square token directly.
    For move/capture/exit actions (planes 1..28): combines Q(src)·K(dst)/sqrt(d)
    (directly matching source and destination/exit tokens at any distance 1..6!)
    with a lightweight source directional bias.
    """

    def __init__(self, dim: int, policy_dim: int = 64):
        super().__init__()
        self.policy_dim = policy_dim
        self.scale = policy_dim ** -0.5

        self.norm = RMSNorm(dim)
        self.flip_head = nn.Linear(dim, 1)
        self.q_proj = nn.Linear(dim, policy_dim, bias=False)
        self.k_proj = nn.Linear(dim, policy_dim, bias=False)
        self.exit_key = nn.Parameter(torch.zeros(1, 1, policy_dim))
        nn.init.trunc_normal_(self.exit_key, std=0.02)
        self.dir_bias = nn.Linear(dim, NUM_MOVE_PLANES)

        self.register_buffer("dst_idx", _build_dst_index_table(), persistent=False)  # (28, 49)

    def forward(self, h_sq: torch.Tensor) -> torch.Tensor:
        """h_sq: (B, 49, D) -> policy_logits: (B, 1421)."""
        b = h_sq.shape[0]
        h = self.norm(h_sq)
        flip_logits = self.flip_head(h).squeeze(-1)  # (B, 49)

        q = self.q_proj(h)  # (B, 49, P)
        k_board = self.k_proj(h)  # (B, 49, P)
        k_exit = self.exit_key.expand(b, 1, self.policy_dim).to(k_board.dtype)
        k_oob = torch.zeros((b, 1, self.policy_dim), device=h.device, dtype=k_board.dtype)
        k_all = torch.cat((k_board, k_exit, k_oob), dim=1)  # (B, 51, P)

        # Pairwise (B, 49, 51) dot product is a single fast GEMM on Tensor Cores!
        sim = torch.bmm(q, k_all.transpose(1, 2)) * self.scale  # (B, 49, 51)
        # Gather dst_idx (28, 49) -> for each (src, plane) pick sim[b, src, dst_idx[plane, src]]
        dst_t = self.dst_idx.transpose(0, 1).unsqueeze(0).expand(b, -1, -1)  # (B, 49, 28)
        move_attn = torch.gather(sim, dim=2, index=dst_t)  # (B, 49, 28)
        move_logits = (move_attn + self.dir_bias(h)).transpose(1, 2)  # (B, 28, 49)

        out = torch.cat((flip_logits.unsqueeze(1), move_logits), dim=1)  # (B, 29, 49)
        return out.reshape(b, ACTION_SPACE_SIZE)


class HalaliFormer(nn.Module):
    """BatchNorm-free 2D-RelPos Transformer for Halali with tactical/flip-risk input
    and Lc0 src×dst policy head + KataGo multi-horizon auxiliary heads."""

    def __init__(
        self,
        dim: int = 192,
        num_layers: int = 8,
        num_heads: int = 8,
        ffn_hidden: int = 512,
        policy_dim: int = 64,
        value_hidden: int = 256,
        use_tactical_planes: bool = True,
        arch_name: Optional[str] = None,
    ):
        super().__init__()
        self.dim = dim
        self.use_tactical_planes = bool(use_tactical_planes)
        self.tactical_mode = 3 if self.use_tactical_planes else 0
        self.arch_name = arch_name or f"halaliformer_{num_layers}x{dim}_h{num_heads}"

        in_ch = OBS_CHANNELS + ODDS_CHANNELS + (TACTICAL_CHANNELS if self.use_tactical_planes else 0)
        self.register_buffer("initial", torch.tensor(INITIAL_TILE_COUNTS, dtype=torch.float32), persistent=False)
        self.register_buffer("orbit_idx", _build_d4_orbit_index(), persistent=False)

        # Local 3x3 stem (zero BatchNorm!) -> token projection
        self.stem_conv = nn.Conv2d(in_ch, dim, kernel_size=3, padding=1, bias=True)
        self.stem_norm = RMSNorm(dim)
        self.stem_proj = nn.Linear(dim, dim, bias=False)

        # D4-invariant 10-orbit spatial positional embedding + CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.orbit_embed = nn.Parameter(torch.zeros(10, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.orbit_embed, std=0.02)

        self.blocks = nn.ModuleList(
            [SwiGLUBlock(dim=dim, num_heads=num_heads, ffn_hidden=ffn_hidden) for _ in range(num_layers)]
        )
        self.final_norm = RMSNorm(dim)

        # Main inference heads
        self.policy_head = SrcDstPolicyHead(dim=dim, policy_dim=policy_dim)

        self.value_mlp = nn.Sequential(
            nn.Linear(3 * dim, value_hidden),
            RMSNorm(value_hidden),
            nn.SiLU(),
            nn.Linear(value_hidden, value_hidden),
            RMSNorm(value_hidden),
            nn.SiLU(),
        )
        self.wdl_out = nn.Linear(value_hidden, 3)
        self.score_out = nn.Linear(value_hidden, 1)

        # Auxiliary heads (KataGo-inspired; skipped at inference for zero latency cost)
        self.st_val_out = nn.Linear(value_hidden, 2)    # 6-ply & 16-ply future root value
        self.st_score_out = nn.Linear(value_hidden, 2)  # 6-ply & 16-ply future score-diff delta / 30
        self.fate_head = nn.Sequential(
            nn.Linear(dim, 64),
            nn.SiLU(),
            nn.Linear(64, 4),
        )
        self.soft_policy_head = nn.Linear(dim, TOTAL_ACTION_PLANES)
        self.opp_policy_head = nn.Linear(dim, TOTAL_ACTION_PLANES)

    def _prepare_planes(self, obs: torch.Tensor) -> torch.Tensor:
        """Accept either (B, 36, 7, 7) raw obs or (B, 46, 7, 7) pre-augmented [raw, tactical]."""
        raw = obs[:, :OBS_CHANNELS]
        odds = _odds(raw[:, 25:32, 0, 0], self.initial).to(obs.dtype)
        odds_planes = odds[:, :, None, None].expand(-1, -1, BOARD_SIZE, BOARD_SIZE)

        if not self.use_tactical_planes:
            return torch.cat((raw, odds_planes), dim=1).to(self.stem_conv.weight.dtype)

        if obs.shape[1] == OBS_CHANNELS + TACTICAL_CHANNELS:
            tact = obs[:, OBS_CHANNELS:]
        elif obs.shape[1] == OBS_CHANNELS:
            # Safe fallback if caller passed raw 36-plane tensor without host pre-augmentation
            from models.track17 import features as t17_features
            tact_np = t17_features(raw.detach().float().cpu().numpy(), mode=3)
            tact = torch.from_numpy(tact_np).to(device=obs.device, dtype=obs.dtype)
        else:
            raise ValueError(f"Unexpected obs channel count {obs.shape[1]} for HalaliFormer")
        return torch.cat((raw, odds_planes, tact), dim=1).to(self.stem_conv.weight.dtype)

    def forward(self, obs: torch.Tensor, return_aux: bool = False) -> Dict[str, torch.Tensor]:
        b = obs.shape[0]
        x_in = self._prepare_planes(obs)  # (B, 56, 7, 7)

        h = self.stem_conv(x_in)  # (B, D, 7, 7)
        tokens = h.flatten(2).transpose(1, 2)  # (B, 49, D)
        tokens = self.stem_proj(F.silu(self.stem_norm(tokens)))
        tokens = tokens + self.orbit_embed[self.orbit_idx].unsqueeze(0).to(tokens.dtype)

        cls = self.cls_token.expand(b, -1, -1).to(tokens.dtype)
        seq = torch.cat((cls, tokens), dim=1)  # (B, 50, D)

        for blk in self.blocks:
            seq = blk(seq)
        seq = self.final_norm(seq)

        cls_out = seq[:, 0]      # (B, D)
        h_sq = seq[:, 1:]        # (B, 49, D)

        policy_logits = self.policy_head(h_sq)  # (B, 1421)

        v_in = torch.cat((cls_out, h_sq.mean(dim=1), h_sq.amax(dim=1)), dim=-1)
        v_h = self.value_mlp(v_in)
        wdl_logits = self.wdl_out(v_h)
        score_diff = self.score_out(v_h).squeeze(-1)
        val = value_from_wdl(wdl_logits)

        out: Dict[str, torch.Tensor] = {
            "policy_logits": policy_logits.float(),
            "wdl_logits": wdl_logits.float(),
            "score_diff": score_diff.float(),
            "value": val.float(),
        }
        if return_aux or self.training:
            out["st_val"] = self.st_val_out(v_h).float()        # (B, 2)
            out["st_score"] = self.st_score_out(v_h).float()    # (B, 2)
            out["fate_logits"] = self.fate_head(h_sq).transpose(1, 2).reshape(b, 4, BOARD_SIZE, BOARD_SIZE).float()
            out["soft_policy_logits"] = self.soft_policy_head(h_sq).transpose(1, 2).reshape(b, ACTION_SPACE_SIZE).float()
            out["opp_policy_logits"] = self.opp_policy_head(h_sq).transpose(1, 2).reshape(b, ACTION_SPACE_SIZE).float()
        return out
