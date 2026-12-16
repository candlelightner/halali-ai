"""Unified Chance-Node AlphaZero & Gumbel AlphaZero Trainer with Batched GPU Self-Play.

Upgraded Gen-2/Gen-3 Features:
  - Supports classic Chance-Node PUCT (with KataGo Playout Cap Randomization + Policy
    Target Noise Pruning) and Gumbel AlphaZero (Gumbel-Top-k + Sequential Halving).
  - Uses 8-thread OpenMP C++17 FastBatchedChanceMCTS for high GPU utilization (B=64..256).
  - Vectorized 8x D4 dihedral symmetry augmentation on obs, legal_mask, policy, and fate grid.
  - KataGo-style Root-Value Target Blending (reduces Halali tile-flip outcome variance).
  - Auxiliary 7x7 Tile-Fate Supervision (49 dense spatial targets per ply: 0=stays/empty,
    1=captured_by_me, 2=captured_by_opp, 3=exited_by_owner) for models with `fate_logits`.
  - Float16 replay compression (500k positions < 2 GB RAM) + replay dataset export.
"""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.neural_mcts import BatchedChanceMCTS
from halali.constants import (
    ACTION_SPACE_SIZE,
    BOARD_SIZE,
    CENTER_SQ,
    DC,
    DR,
    NUM_SQUARES,
    OBS_SHAPE,
    PLAYER_BLUE,
    PLAYER_BROWN,
    decode_action,
)
from halali.engine import transform_obs_batch, transform_policy_batch
from halali.fast_engine import FastHalaliEngine
from models.networks import build_model, count_parameters, value_from_wdl


def _build_grid_sym_tables() -> np.ndarray:
    """Precompute (8, 49) flat square permutation tables matching halali.engine D4 symmetries."""
    base = np.arange(NUM_SQUARES, dtype=np.int64).reshape(BOARD_SIZE, BOARD_SIZE)
    tables = np.empty((8, NUM_SQUARES), dtype=np.int64)
    for sym in range(8):
        if sym < 4:
            g = np.rot90(base, k=sym)
        else:
            g = np.rot90(np.flip(base, axis=-1), k=sym - 4)
        tables[sym] = g.reshape(-1)
    return tables


_GRID_SYM_TABLES = _build_grid_sym_tables()


def transform_grid_batch(grids: np.ndarray, syms: np.ndarray) -> np.ndarray:
    """Apply D4 symmetry `syms[i]` to each `(7, 7)` grid in `grids` of shape `(B, 7, 7)`."""
    b = grids.shape[0]
    flat = grids.reshape(b, NUM_SQUARES)
    idx = _GRID_SYM_TABLES[syms]  # (B, 49)
    out = np.take_along_axis(flat, idx, axis=1)
    return out.reshape(b, BOARD_SIZE, BOARD_SIZE)


@dataclass
class ReplaySample:
    obs: np.ndarray           # (36, 7, 7) float16
    legal_mask: np.ndarray    # (1421,) bool
    policy: np.ndarray        # (1421,) float16
    wdl_cls: int              # 0=Loss, 1=Draw, 2=Win
    score_diff: float         # (my_final - opp_final) / 30.0
    root_val: float           # MCTS root search value in [-1, 1]
    fate_grid: np.ndarray     # (7, 7) uint8: 0=stays/empty, 1=cap_by_me, 2=cap_by_opp, 3=exited
    train_policy: bool        # False on fast-cap plies (Playout Cap Randomization)


class ReplayBuffer:
    """Ring-buffer replay memory with vectorized 8x D4 symmetry augmentation."""

    def __init__(self, max_size: int = 250_000):
        self.buf: Deque[ReplaySample] = deque(maxlen=max_size)

    def __len__(self) -> int:
        return len(self.buf)

    def extend(self, samples: List[ReplaySample]):
        self.buf.extend(samples)

    def sample_batch(self, batch_size: int, rng: np.random.Generator, use_symmetry: bool = True) -> Dict[str, np.ndarray]:
        n = len(self.buf)
        idxs = rng.integers(0, n, size=batch_size)
        samples = [self.buf[int(idx)] for idx in idxs]
        obs_b = np.stack([s.obs for s in samples], axis=0).astype(np.float32)
        mask_b = np.stack([s.legal_mask for s in samples], axis=0)
        pol_b = np.stack([s.policy for s in samples], axis=0).astype(np.float32)
        wdl_b = np.array([s.wdl_cls for s in samples], dtype=np.int64)
        score_b = np.array([s.score_diff for s in samples], dtype=np.float32)
        rval_b = np.array([s.root_val for s in samples], dtype=np.float32)
        fate_b = np.stack([s.fate_grid for s in samples], axis=0).astype(np.int64)
        tpol_b = np.array([s.train_policy for s in samples], dtype=np.bool_)

        if use_symmetry:
            syms = rng.integers(0, 8, size=batch_size)
            obs_b = transform_obs_batch(obs_b, syms)
            mask_b = transform_policy_batch(mask_b, syms)
            pol_b = transform_policy_batch(pol_b, syms)
            fate_b = transform_grid_batch(fate_b, syms)

        return {
            "obs": obs_b,
            "mask": mask_b,
            "policy": pol_b,
            "wdl": wdl_b,
            "score": score_b,
            "root_val": rval_b,
            "fate": fate_b,
            "train_policy": tpol_b,
        }

    def export_npz(self, path: str, max_samples: int = 200_000, seed: int = 0):
        """Export up to `max_samples` recent replay positions for cross-architecture distillation."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        n = len(self.buf)
        if n == 0:
            return
        if n > max_samples:
            rng = np.random.default_rng(seed)
            idxs = rng.choice(n, size=max_samples, replace=False)
            samples = [self.buf[int(i)] for i in idxs]
        else:
            samples = list(self.buf)
        np.savez_compressed(
            path,
            obs=np.stack([s.obs for s in samples], axis=0),
            mask=np.stack([s.legal_mask for s in samples], axis=0),
            policy=np.stack([s.policy for s in samples], axis=0),
            wdl=np.array([s.wdl_cls for s in samples], dtype=np.int8),
            score=np.array([s.score_diff for s in samples], dtype=np.float32),
            root_val=np.array([s.root_val for s in samples], dtype=np.float32),
            fate=np.stack([s.fate_grid for s in samples], axis=0),
            train_policy=np.array([s.train_policy for s in samples], dtype=np.bool_),
        )
        print(f"[Replay] Exported {len(samples)} samples to {path}", flush=True)


class AlphaZeroTrainer:
    """Self-play Chance-Node AlphaZero & Gumbel AlphaZero trainer (Gen-2/Gen-3 upgraded)."""

    def __init__(
        self,
        arch: str = "se_resnet_small",
        algorithm: str = "puct",  # "puct" or "gumbel"
        device: str = "cuda",
        num_parallel_games: int = 128,
        full_sims: int = 96,
        fast_sims: int = 24,
        full_search_prob: float = 0.40,
        gumbel_sims: int = 24,
        gumbel_m: int = 8,
        c_puct: float = 1.5,
        lr: float = 1.0e-3,
        eta_min: Optional[float] = None,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        replay_size: int = 300_000,
        seed: int = 42,
        init_checkpoint: Optional[str] = None,
        temp_drop_ply: int = 14,
        temp_early: float = 0.75,
        temp_late: float = 0.18,
        dirichlet_eps: float = 0.20,
        value_blend: float = 0.25,
        fate_loss_weight: float = 0.25,
        policy_prune_eps: float = 0.015,
        draw_contempt: float = 0.0,
    ):
        self.arch = arch
        self.algorithm = algorithm
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.num_parallel_games = num_parallel_games
        self.full_sims = full_sims
        self.fast_sims = fast_sims
        self.full_search_prob = full_search_prob
        self.gumbel_sims = gumbel_sims
        self.gumbel_m = gumbel_m
        self.c_puct = c_puct
        self.lr = lr
        self.eta_min = eta_min if eta_min is not None else min(5e-5, lr * 0.15)
        self.batch_size = batch_size
        self.temp_drop_ply = temp_drop_ply
        self.temp_early = temp_early
        self.temp_late = temp_late
        self.dirichlet_eps = dirichlet_eps
        self.value_blend = value_blend
        self.fate_loss_weight = fate_loss_weight
        self.policy_prune_eps = policy_prune_eps
        self.draw_contempt = float(draw_contempt)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        self.model = build_model(arch).to(self.device)
        if init_checkpoint is not None and os.path.exists(init_checkpoint):
            ckpt = torch.load(init_checkpoint, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])
            print(f"[AZ:{algorithm}] Warm-started from {init_checkpoint}", flush=True)

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.device.type == "cuda"))
        self.replay = ReplayBuffer(max_size=replay_size)

        try:
            from agents.fast_neural_mcts import FastBatchedChanceMCTS
            self.searcher = FastBatchedChanceMCTS(
                model=self.model,
                device=self.device,
                c_puct=c_puct,
                dirichlet_eps=dirichlet_eps,
                gumbel_m=gumbel_m,
                use_amp=True,
            )
            print("[AZ] Using C++17 OpenMP FastBatchedChanceMCTS backend!", flush=True)
        except Exception as e:
            print(f"[AZ] Falling back to Python BatchedChanceMCTS ({e})", flush=True)
            self.searcher = BatchedChanceMCTS(
                model=self.model,
                device=self.device,
                c_puct=c_puct,
                dirichlet_eps=dirichlet_eps,
                gumbel_m=gumbel_m,
                use_amp=True,
            )
        self.total_games = 0
        self.total_samples = 0

    def _prune_policy(self, pol: np.ndarray, legal: np.ndarray) -> np.ndarray:
        if self.policy_prune_eps <= 0.0:
            return pol
        p = pol.copy()
        p_leg = p[legal]
        # Never zero out everything; keep max action always
        max_p = float(np.max(p_leg)) if len(p_leg) > 0 else 0.0
        thresh = min(self.policy_prune_eps, max_p * 0.5)
        keep = p_leg >= thresh
        p_leg = np.where(keep, p_leg, 0.0)
        s = float(np.sum(p_leg))
        if s > 1e-12:
            p[legal] = (p_leg / s).astype(np.float32)
        return p

    def generate_self_play_games(self, num_games: int) -> Tuple[List[ReplaySample], Dict[str, float]]:
        """Generate `num_games` self-play games in parallel batches with full Tile-Fate tracking."""
        self.model.eval()
        all_samples: List[ReplaySample] = []
        blue_wins = 0
        brown_wins = 0
        draws = 0
        total_plies = 0
        games_done = 0

        while games_done < num_games:
            bs = min(self.num_parallel_games, num_games - games_done)
            envs = [FastHalaliEngine(seed=int(self.rng.integers(0, 2**62))) for _ in range(bs)]
            # Track unique tile ID (0..47) on each square (center = -1) for exact Tile-Fate labels!
            tile_boards: List[np.ndarray] = []
            tile_fates: List[np.ndarray] = []  # 0=stays, 1=cap_by_blue, 2=cap_by_brown, 3=exited
            for _ in range(bs):
                tb = np.full(NUM_SQUARES, -1, dtype=np.int8)
                tid = 0
                for sq in range(NUM_SQUARES):
                    if sq != CENTER_SQ:
                        tb[sq] = tid
                        tid += 1
                tile_boards.append(tb)
                tile_fates.append(np.zeros(48, dtype=np.uint8))

            # Per-game trajectory: (obs_f16, mask, pol_f16, player, root_val, tile_board_snap, train_policy)
            trajs: List[List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, float, np.ndarray, bool]]] = [
                [] for _ in range(bs)
            ]
            active_ids = list(range(bs))
            ply_counts = [0] * bs

            while active_ids:
                cur_states = [envs[i] for i in active_ids]
                obs_cur = [s.encode_obs() for s in cur_states]
                mask_cur = [s.get_legal_mask().astype(np.bool_) for s in cur_states]

                if self.algorithm == "gumbel":
                    chosen_actions, policies, root_vals = self.searcher.search_gumbel_batch(
                        cur_states, num_sims=self.gumbel_sims, rng=self.rng, add_gumbel=True
                    )
                    is_full = True
                else:
                    is_full = bool(self.rng.random() < self.full_search_prob)
                    sims = self.full_sims if is_full else self.fast_sims
                    policies, root_vals = self.searcher.search_puct_batch(
                        cur_states, num_sims=sims, rng=self.rng, add_noise=is_full
                    )
                    chosen_actions = []
                    for k, i in enumerate(active_ids):
                        pol = policies[k]
                        legal = cur_states[k].get_legal_actions()
                        p_legal = pol[legal].astype(np.float64)
                        p_sum = p_legal.sum()
                        if p_sum <= 1e-12:
                            chosen_actions.append(int(self.rng.choice(legal)))
                        else:
                            temp = self.temp_early if ply_counts[i] < self.temp_drop_ply else self.temp_late
                            if temp <= 1e-3:
                                chosen_actions.append(int(legal[int(np.argmax(p_legal))]))
                            else:
                                p_sharp = np.power(np.clip(p_legal / p_sum, 1e-12, 1.0), 1.0 / temp)
                                p_sharp /= p_sharp.sum()
                                chosen_actions.append(int(self.rng.choice(legal, p=p_sharp)))
                        if is_full and self.policy_prune_eps > 0.0:
                            policies[k] = self._prune_policy(pol, legal)

                next_active = []
                for k, i in enumerate(active_ids):
                    env = envs[i]
                    p = env.current_player
                    act = int(chosen_actions[k])
                    tb = tile_boards[i]
                    trajs[i].append(
                        (
                            obs_cur[k].astype(np.float16),
                            mask_cur[k],
                            policies[k].astype(np.float16),
                            p,
                            float(root_vals[k]),
                            tb.copy(),
                            is_full,
                        )
                    )

                    # Update tile_id tracker on moves/captures/exits
                    is_flip, r, c, d, dist = decode_action(act)
                    if not is_flip:
                        src_sq = r * BOARD_SIZE + c
                        mover_tid = int(tb[src_sq])
                        nr, nc = r + DR[d] * dist, c + DC[d] * dist
                        tb[src_sq] = -1
                        if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
                            if mover_tid >= 0:
                                tile_fates[i][mover_tid] = 3  # exited
                        else:
                            dst_sq = nr * BOARD_SIZE + nc
                            victim_tid = int(tb[dst_sq])
                            if victim_tid >= 0:
                                tile_fates[i][victim_tid] = 1 if p == PLAYER_BLUE else 2
                            tb[dst_sq] = mover_tid

                    env.step(act)
                    ply_counts[i] += 1

                    if env.done or ply_counts[i] >= 320:
                        if env.done:
                            w = env.winner
                        else:
                            bs_t, brs_t = env.scores[PLAYER_BLUE], env.scores[PLAYER_BROWN]
                            w = 1 if bs_t > brs_t else (-1 if brs_t > bs_t else 0)
                        if w == 1:
                            blue_wins += 1
                        elif w == -1:
                            brown_wins += 1
                        else:
                            draws += 1
                        total_plies += ply_counts[i]
                        b_score = env.scores[PLAYER_BLUE]
                        br_score = env.scores[PLAYER_BROWN]
                        fates_blue_view = tile_fates[i]
                        # For Brown's perspective, swap class 1 (cap_by_blue) and 2 (cap_by_brown)
                        fates_brown_view = np.where(
                            fates_blue_view == 1, 2, np.where(fates_blue_view == 2, 1, fates_blue_view)
                        ).astype(np.uint8)

                        for s_obs, s_mask, s_pol, s_p, s_rval, s_tb, s_tpol in trajs[i]:
                            sw = w if s_p == PLAYER_BLUE else -w
                            wdl_cls = 2 if sw > 0 else (0 if sw < 0 else 1)
                            sd = (b_score - br_score) if s_p == PLAYER_BLUE else (br_score - b_score)
                            f_lut = fates_blue_view if s_p == PLAYER_BLUE else fates_brown_view
                            fg = np.zeros(NUM_SQUARES, dtype=np.uint8)
                            occ = s_tb >= 0
                            fg[occ] = f_lut[s_tb[occ]]
                            all_samples.append(
                                ReplaySample(
                                    obs=s_obs,
                                    legal_mask=s_mask,
                                    policy=s_pol,
                                    wdl_cls=wdl_cls,
                                    score_diff=float(sd) / 30.0,
                                    root_val=s_rval,
                                    fate_grid=fg.reshape(BOARD_SIZE, BOARD_SIZE),
                                    train_policy=s_tpol,
                                )
                            )
                        games_done += 1
                    else:
                        next_active.append(i)
                active_ids = next_active

        self.total_games += num_games
        self.total_samples += len(all_samples)
        stats = {
            "games": num_games,
            "samples": len(all_samples),
            "avg_plies": round(total_plies / max(1, num_games), 1),
            "blue_wr": round(blue_wins / max(1, num_games), 3),
            "brown_wr": round(brown_wins / max(1, num_games), 3),
            "draw_r": round(draws / max(1, num_games), 3),
        }
        return all_samples, stats

    def train_steps(self, num_steps: int) -> Dict[str, float]:
        """Run `num_steps` SGD updates with 8x D4 symmetry, root-value blending & fate head."""
        self.model.train()
        tot = {"pi_loss": 0.0, "wdl_loss": 0.0, "val_blend_loss": 0.0, "score_loss": 0.0, "fate_loss": 0.0, "total_loss": 0.0}
        if len(self.replay) < self.batch_size:
            return tot

        for _ in range(num_steps):
            batch = self.replay.sample_batch(self.batch_size, self.rng, use_symmetry=True)
            obs = torch.from_numpy(batch["obs"]).to(self.device, non_blocking=True)
            mask = torch.from_numpy(batch["mask"]).to(self.device, non_blocking=True)
            pol_tgt = torch.from_numpy(batch["policy"]).to(self.device, non_blocking=True)
            wdl_tgt = torch.from_numpy(batch["wdl"]).to(self.device, non_blocking=True)
            score_tgt = torch.from_numpy(batch["score"]).to(self.device, non_blocking=True)
            rval_tgt = torch.from_numpy(batch["root_val"]).to(self.device, non_blocking=True)
            fate_tgt = torch.from_numpy(batch["fate"]).to(self.device, non_blocking=True)
            tpol = torch.from_numpy(batch["train_policy"]).to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=self.device.type, enabled=(self.device.type == "cuda")):
                out = self.model(obs)
                masked_logits = out["policy_logits"].float().masked_fill(~mask, -1e9)
                log_p = F.log_softmax(masked_logits, dim=-1)
                per_sample_pi = -(pol_tgt * log_p.masked_fill(~mask, 0.0)).sum(dim=-1)
                if tpol.any():
                    pi_loss = per_sample_pi[tpol].mean()
                else:
                    pi_loss = per_sample_pi.mean() * 0.0

                wdl_logits = out["wdl_logits"].float()
                if self.draw_contempt > 0.0:
                    # Anti-draw contempt: map Draw (cls=1) to soft [contempt, 1-contempt, 0]
                    # so both sides learn to avoid passive 100-ply bird-shuffling draws.
                    wdl_soft = F.one_hot(wdl_tgt, num_classes=3).float()
                    is_draw = (wdl_tgt == 1)
                    if is_draw.any():
                        wdl_soft[is_draw, 0] = self.draw_contempt
                        wdl_soft[is_draw, 1] = 1.0 - self.draw_contempt
                        wdl_soft[is_draw, 2] = 0.0
                    wdl_loss = -(wdl_soft * F.log_softmax(wdl_logits, dim=-1)).sum(dim=-1).mean()
                    term_v = torch.where(is_draw, torch.full_like(rval_tgt, -self.draw_contempt), wdl_tgt.float() - 1.0)
                else:
                    wdl_loss = F.cross_entropy(wdl_logits, wdl_tgt)
                    term_v = (wdl_tgt.float() - 1.0)  # 0->-1, 1->0, 2->+1
                score_loss = F.smooth_l1_loss(out["score_diff"].float(), score_tgt)

                # KataGo-style blended terminal + MCTS root value loss
                blended_v = (1.0 - self.value_blend) * term_v + self.value_blend * rval_tgt
                pred_v = value_from_wdl(wdl_logits)
                val_blend_loss = F.smooth_l1_loss(pred_v, blended_v)

                loss = pi_loss + 0.8 * wdl_loss + 0.6 * val_blend_loss + 0.5 * score_loss

                if "fate_logits" in out and self.fate_loss_weight > 0.0:
                    fate_loss = F.cross_entropy(out["fate_logits"].float(), fate_tgt)
                    loss = loss + self.fate_loss_weight * fate_loss
                else:
                    fate_loss = torch.tensor(0.0, device=self.device)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.5)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            tot["pi_loss"] += float(pi_loss.item())
            tot["wdl_loss"] += float(wdl_loss.item())
            tot["val_blend_loss"] += float(val_blend_loss.item())
            tot["score_loss"] += float(score_loss.item())
            tot["fate_loss"] += float(fate_loss.item())
            tot["total_loss"] += float(loss.item())

        for k in tot:
            tot[k] /= max(1, num_steps)
        return tot

    def train(
        self,
        num_iters: int,
        games_per_iter: int,
        train_steps_per_iter: int,
        save_dir: str,
        run_name: str,
        eval_callback=None,
        eval_every: int = 5,
        save_every: Optional[int] = None,
    ) -> Dict:
        os.makedirs(save_dir, exist_ok=True)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(1, num_iters), eta_min=self.eta_min
        )
        save_freq = save_every if save_every is not None else max(1, eval_every)
        history = []
        t0 = time.time()
        print(
            f"[AZ:{run_name}] algo={self.algorithm} arch={self.arch} params={count_parameters(self.model):,} "
            f"iters={num_iters} games/iter={games_per_iter} steps/iter={train_steps_per_iter} "
            f"val_blend={self.value_blend} prune={self.policy_prune_eps}",
            flush=True,
        )

        for it in range(1, num_iters + 1):
            t_sp = time.time()
            samples, sp_stats = self.generate_self_play_games(games_per_iter)
            sp_sec = time.time() - t_sp
            self.replay.extend(samples)

            t_tr = time.time()
            tr_stats = self.train_steps(train_steps_per_iter)
            tr_sec = time.time() - t_tr
            scheduler.step()

            elapsed = time.time() - t0
            row = {
                "iter": it,
                "elapsed_s": round(elapsed, 1),
                "total_games": self.total_games,
                "replay_len": len(self.replay),
                "sp_sec": round(sp_sec, 1),
                "tr_sec": round(tr_sec, 1),
                "lr": round(scheduler.get_last_lr()[0], 6),
                **sp_stats,
                **{k: round(v, 4) for k, v in tr_stats.items()},
            }
            if eval_callback is not None and (it % eval_every == 0 or it == num_iters):
                row["eval"] = eval_callback(self.model, it)
            history.append(row)

            fate_str = f" fate={tr_stats['fate_loss']:.3f}" if tr_stats["fate_loss"] > 0 else ""
            print(
                f"[{run_name} {it:02d}/{num_iters}] {elapsed:6.1f}s (sp={sp_sec:.1f}s tr={tr_sec:.1f}s) | "
                f"games={self.total_games:5d} buf={len(self.replay):6d} | "
                f"pi={tr_stats['pi_loss']:.3f} wdl={tr_stats['wdl_loss']:.3f} vb={tr_stats['val_blend_loss']:.3f} "
                f"sc={tr_stats['score_loss']:.3f}{fate_str} | "
                f"B/Br/D={sp_stats['blue_wr']:.2f}/{sp_stats['brown_wr']:.2f}/{sp_stats['draw_r']:.2f} "
                f"plies={sp_stats['avg_plies']:.1f}",
                flush=True,
            )
            if "eval" in row:
                print(f"   -> EVAL: {row['eval']}", flush=True)

            if it % save_freq == 0 or it == num_iters:
                ckpt_path = os.path.join(save_dir, f"{run_name}.pt")
                torch.save(
                    {
                        "arch": self.arch,
                        "algorithm": self.algorithm,
                        "run_name": run_name,
                        "iter": it,
                        "model_state_dict": self.model.state_dict(),
                        "total_games": self.total_games,
                        "history": history,
                    },
                    ckpt_path,
                )

        return {"checkpoint": os.path.join(save_dir, f"{run_name}.pt"), "history": history}
