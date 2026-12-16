"""Unified Chance-Node AlphaZero & Gumbel AlphaZero Trainer with Batched GPU Self-Play.

Features:
  - Supports both classic Chance-Node PUCT (with KataGo Playout Cap Randomization)
    and Gumbel AlphaZero (Gumbel-Top-k + Sequential Halving + completed-Q target).
  - Runs B parallel games concurrently for high GPU utilization on Colab T4/A100.
  - Exact 8x D4 dihedral symmetry augmentation on every replay sample during training.
  - Multi-head loss: legal-masked Policy CE + 3-class WDL CE + final score-margin Huber.
  - Supports training from scratch OR fine-tuning from any checkpoint (e.g., supervised
    warm-start or PPO weights).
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
from halali.constants import ACTION_SPACE_SIZE, OBS_SHAPE, PLAYER_BLUE, PLAYER_BROWN
from halali.engine import transform_obs_batch, transform_policy_batch
from halali.fast_engine import FastHalaliEngine
from models.networks import build_model, count_parameters


@dataclass
class ReplaySample:
    obs: np.ndarray           # (36, 7, 7) float32
    legal_mask: np.ndarray    # (1421,) bool
    policy: np.ndarray        # (1421,) float32
    wdl_cls: int              # 0=Loss, 1=Draw, 2=Win
    score_diff: float         # (my_final - opp_final) / 30.0
    train_policy: bool        # False on fast-cap plies (Playout Cap Randomization)


class ReplayBuffer:
    """Ring-buffer replay memory with on-the-fly 8x D4 symmetry augmentation."""

    def __init__(self, max_size: int = 120_000):
        self.buf: Deque[ReplaySample] = deque(maxlen=max_size)

    def __len__(self) -> int:
        return len(self.buf)

    def extend(self, samples: List[ReplaySample]):
        self.buf.extend(samples)

    def sample_batch(self, batch_size: int, rng: np.random.Generator, use_symmetry: bool = True) -> Dict[str, np.ndarray]:
        n = len(self.buf)
        idxs = rng.integers(0, n, size=batch_size)
        samples = [self.buf[int(idx)] for idx in idxs]
        obs_b = np.stack([s.obs for s in samples], axis=0)
        mask_b = np.stack([s.legal_mask for s in samples], axis=0)
        pol_b = np.stack([s.policy for s in samples], axis=0)
        wdl_b = np.array([s.wdl_cls for s in samples], dtype=np.int64)
        score_b = np.array([s.score_diff for s in samples], dtype=np.float32)
        tpol_b = np.array([s.train_policy for s in samples], dtype=np.bool_)

        if use_symmetry:
            syms = rng.integers(0, 8, size=batch_size)
            obs_b = transform_obs_batch(obs_b, syms)
            mask_b = transform_policy_batch(mask_b, syms)
            pol_b = transform_policy_batch(pol_b, syms)

        return {
            "obs": obs_b,
            "mask": mask_b,
            "policy": pol_b,
            "wdl": wdl_b,
            "score": score_b,
            "train_policy": tpol_b,
        }


class AlphaZeroTrainer:
    """Self-play Chance-Node AlphaZero & Gumbel AlphaZero trainer."""

    def __init__(
        self,
        arch: str = "se_resnet_small",
        algorithm: str = "puct",  # "puct" or "gumbel"
        device: str = "cuda",
        num_parallel_games: int = 64,
        full_sims: int = 80,
        fast_sims: int = 24,
        full_search_prob: float = 0.35,  # Playout Cap Randomization (used in puct)
        gumbel_sims: int = 24,
        gumbel_m: int = 12,
        c_puct: float = 1.5,
        lr: float = 1.5e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        replay_size: int = 120_000,
        seed: int = 42,
        init_checkpoint: Optional[str] = None,
        temp_drop_ply: int = 16,
        temp_early: float = 0.8,
        temp_late: float = 0.2,
        dirichlet_eps: float = 0.25,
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
        self.batch_size = batch_size
        self.temp_drop_ply = temp_drop_ply
        self.temp_early = temp_early
        self.temp_late = temp_late
        self.dirichlet_eps = dirichlet_eps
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
            print("[AZ] Using C++17 FastBatchedChanceMCTS backend!", flush=True)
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

    def generate_self_play_games(self, num_games: int) -> Tuple[List[ReplaySample], Dict[str, float]]:
        """Generate `num_games` self-play games in batches of `num_parallel_games`."""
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
            # Per-game pending trajectory: list of (obs, mask, policy, player, train_policy)
            trajs: List[List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, bool]]] = [[] for _ in range(bs)]
            active_ids = list(range(bs))
            ply_counts = [0] * bs

            while active_ids:
                cur_states = [envs[i] for i in active_ids]
                obs_cur = [s.encode_obs() for s in cur_states]
                mask_cur = [s.get_legal_mask().astype(np.bool_) for s in cur_states]

                if self.algorithm == "gumbel":
                    chosen_actions, policies, _ = self.searcher.search_gumbel_batch(
                        cur_states, num_sims=self.gumbel_sims, rng=self.rng, add_gumbel=True
                    )
                    is_full = True
                else:
                    # Playout Cap Randomization
                    is_full = bool(self.rng.random() < self.full_search_prob)
                    sims = self.full_sims if is_full else self.fast_sims
                    policies, _ = self.searcher.search_puct_batch(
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

                next_active = []
                for k, i in enumerate(active_ids):
                    env = envs[i]
                    p = env.current_player
                    trajs[i].append((obs_cur[k], mask_cur[k], policies[k], p, is_full))
                    env.step(int(chosen_actions[k]))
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
                        for s_obs, s_mask, s_pol, s_p, s_tpol in trajs[i]:
                            sw = w if s_p == PLAYER_BLUE else -w
                            wdl_cls = 2 if sw > 0 else (0 if sw < 0 else 1)
                            sd = (b_score - br_score) if s_p == PLAYER_BLUE else (br_score - b_score)
                            all_samples.append(
                                ReplaySample(
                                    obs=s_obs,
                                    legal_mask=s_mask,
                                    policy=s_pol,
                                    wdl_cls=wdl_cls,
                                    score_diff=float(sd) / 30.0,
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
        """Run `num_steps` SGD updates with 8x D4 symmetry augmentation."""
        self.model.train()
        tot = {"pi_loss": 0.0, "wdl_loss": 0.0, "score_loss": 0.0, "total_loss": 0.0}
        if len(self.replay) < self.batch_size:
            return tot

        for _ in range(num_steps):
            batch = self.replay.sample_batch(self.batch_size, self.rng, use_symmetry=True)
            obs = torch.from_numpy(batch["obs"]).to(self.device, non_blocking=True)
            mask = torch.from_numpy(batch["mask"]).to(self.device, non_blocking=True)
            pol_tgt = torch.from_numpy(batch["policy"]).to(self.device, non_blocking=True)
            wdl_tgt = torch.from_numpy(batch["wdl"]).to(self.device, non_blocking=True)
            score_tgt = torch.from_numpy(batch["score"]).to(self.device, non_blocking=True)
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

                wdl_loss = F.cross_entropy(out["wdl_logits"].float(), wdl_tgt)
                score_loss = F.smooth_l1_loss(out["score_diff"].float(), score_tgt)
                loss = pi_loss + 1.0 * wdl_loss + 0.5 * score_loss

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.5)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            tot["pi_loss"] += float(pi_loss.item())
            tot["wdl_loss"] += float(wdl_loss.item())
            tot["score_loss"] += float(score_loss.item())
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
        eval_every: int = 4,
    ) -> Dict:
        os.makedirs(save_dir, exist_ok=True)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(1, num_iters), eta_min=1e-4
        )
        history = []
        t0 = time.time()
        print(
            f"[AZ:{run_name}] algo={self.algorithm} arch={self.arch} params={count_parameters(self.model):,} "
            f"iters={num_iters} games/iter={games_per_iter} steps/iter={train_steps_per_iter}",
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

            print(
                f"[{run_name} {it:02d}/{num_iters}] {elapsed:5.1f}s (sp={sp_sec:.1f}s tr={tr_sec:.1f}s) | "
                f"games={self.total_games:4d} buf={len(self.replay):6d} | "
                f"pi={tr_stats['pi_loss']:.3f} wdl={tr_stats['wdl_loss']:.3f} sc={tr_stats['score_loss']:.3f} | "
                f"B/Br/D={sp_stats['blue_wr']:.2f}/{sp_stats['brown_wr']:.2f}/{sp_stats['draw_r']:.2f} "
                f"plies={sp_stats['avg_plies']:.1f}",
                flush=True,
            )
            if "eval" in row:
                print(f"   -> EVAL: {row['eval']}", flush=True)

            # Periodic checkpoint save
            if it % max(1, eval_every) == 0 or it == num_iters:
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
