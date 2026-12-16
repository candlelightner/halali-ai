"""Action-Masked PPO with Prioritized Fictitious Self-Play (PFSP) League for Halali.

Uses the exact same multi-head architecture (policy + WDL + score_diff) as AlphaZero,
allowing:
  1. Direct comparison of model-free RL (PPO) vs search-based RL (AlphaZero / Gumbel)
  2. Zero-shot search boost (evaluating PPO weights inside Chance-Node MCTS)
  3. Cross-algorithm fine-tuning (warm-starting AlphaZero/Gumbel from PPO weights)
"""

from __future__ import annotations

import copy
import json
import os
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from halali.constants import ACTION_SPACE_SIZE, OBS_SHAPE, PLAYER_BLUE, PLAYER_BROWN
from halali.fast_engine import FastHalaliEngine
from models.networks import build_model, count_parameters, value_from_wdl


def masked_categorical_sample(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample actions from masked logits and return (actions, log_probs, entropies)."""
    masked_logits = logits.masked_fill(~legal_mask, -1e9)
    log_probs_all = F.log_softmax(masked_logits, dim=-1)
    probs = log_probs_all.exp()
    # Guard numerical edge cases on masked entries
    probs = probs * legal_mask.float()
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    dist = torch.distributions.Categorical(probs=probs)
    actions = dist.sample()
    log_p = log_probs_all.gather(1, actions.unsqueeze(-1)).squeeze(-1)
    ent = -(probs * log_probs_all.masked_fill(~legal_mask, 0.0)).sum(dim=-1)
    return actions, log_p, ent


def masked_logprob_entropy(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
    actions: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute log_prob(actions) and entropy for masked categorical logits."""
    masked_logits = logits.masked_fill(~legal_mask, -1e9)
    log_probs_all = F.log_softmax(masked_logits, dim=-1)
    probs = log_probs_all.exp() * legal_mask.float()
    log_p = log_probs_all.gather(1, actions.unsqueeze(-1)).squeeze(-1)
    ent = -(probs * log_probs_all.masked_fill(~legal_mask, 0.0)).sum(dim=-1)
    return log_p, ent


class PPOTrainer:
    """Vectorized Action-Masked PPO with Self-Play + Historical Snapshot Pool."""

    def __init__(
        self,
        arch: str = "se_resnet_small",
        device: str = "cuda",
        num_envs: int = 128,
        rollout_steps: int = 64,
        lr: float = 3e-4,
        gamma: float = 0.995,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        vf_coef: float = 0.7,
        score_coef: float = 0.3,
        ent_coef_start: float = 0.025,
        ent_coef_end: float = 0.005,
        ppo_epochs: int = 4,
        minibatch_size: int = 512,
        score_shaping_scale: float = 0.025,
        target_kl: Optional[float] = None,
        seed: int = 42,
        init_checkpoint: Optional[str] = None,
    ):
        self.arch = arch
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.num_envs = num_envs
        self.rollout_steps = rollout_steps
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.vf_coef = vf_coef
        self.score_coef = score_coef
        self.ent_coef_start = ent_coef_start
        self.ent_coef_end = ent_coef_end
        self.ppo_epochs = ppo_epochs
        self.minibatch_size = minibatch_size
        self.score_shaping_scale = score_shaping_scale
        self.target_kl = target_kl
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        self.model = build_model(arch).to(self.device)
        if init_checkpoint is not None and os.path.exists(init_checkpoint):
            ckpt = torch.load(init_checkpoint, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])
            print(f"[PPO] Warm-started from {init_checkpoint}", flush=True)

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.device.type == "cuda"))

        # Historical snapshot pool for PFSP diversity
        self.snapshot_pool: List[nn.Module] = []
        self.snapshot_stats: List[List[float]] = []  # [learner_pts, games]
        self.max_snapshots = 10

        # Parallel game environments
        self.envs: List[FastHalaliEngine] = [
            FastHalaliEngine(seed=int(self.rng.integers(0, 2**62)))
            for _ in range(num_envs)
        ]
        # Per-env opponent mode: -1 = pure self-play (both players trained),
        # >= 0 = snapshot index playing opposite color of `train_color[i]`
        self.env_opp_snap = np.full(num_envs, -1, dtype=np.int32)
        self.env_train_color = np.zeros(num_envs, dtype=np.int32)

        # Stats
        self.total_games = 0
        self.total_plies = 0
        self.recent_blue_wins = 0
        self.recent_brown_wins = 0
        self.recent_draws = 0

    def _add_snapshot(self):
        snap = copy.deepcopy(self.model).eval()
        for p in snap.parameters():
            p.requires_grad_(False)
        self.snapshot_pool.append(snap)
        self.snapshot_stats.append([0.5, 1.0])
        if len(self.snapshot_pool) > self.max_snapshots:
            # Keep earliest + evenly spread recent snapshots
            self.snapshot_pool.pop(1)
            self.snapshot_stats.pop(1)
            for j in range(self.num_envs):
                if self.env_opp_snap[j] == 1:
                    self.env_opp_snap[j] = 0
                elif self.env_opp_snap[j] > 1:
                    self.env_opp_snap[j] -= 1

    def _reset_env(self, i: int):
        self.envs[i].reset(seed=int(self.rng.integers(0, 2**62)))
        # 65% pure self-play, 35% vs PFSP-weighted historical snapshot (once pool exists)
        if len(self.snapshot_pool) > 0 and self.rng.random() < 0.35:
            wrs = np.array([w / g for w, g in self.snapshot_stats], dtype=np.float64)
            weights = (1.0 - wrs + 0.05) ** 2
            probs = weights / weights.sum()
            self.env_opp_snap[i] = int(self.rng.choice(len(self.snapshot_pool), p=probs))
            self.env_train_color[i] = int(self.rng.integers(0, 2))
        else:
            self.env_opp_snap[i] = -1
            self.env_train_color[i] = -1  # both players are learner

    @torch.no_grad()
    def _advance_snapshot_turns(self, env_ids: Optional[List[int]] = None):
        """Advance envs where it is currently a snapshot opponent's turn (without auto-resetting)."""
        if not self.snapshot_pool:
            return
        ids = env_ids if env_ids is not None else list(range(self.num_envs))
        by_snap: Dict[int, List[int]] = {}
        for i in ids:
            env = self.envs[i]
            snap_id = int(self.env_opp_snap[i])
            if snap_id >= 0 and not env.done and env.current_player != int(self.env_train_color[i]):
                by_snap.setdefault(snap_id, []).append(i)
        for snap_id, group in by_snap.items():
            snap_model = self.snapshot_pool[snap_id]
            obs_b = np.stack([self.envs[i].encode_obs() for i in group], axis=0)
            mask_b = np.stack([self.envs[i].get_legal_mask() for i in group], axis=0)
            x = torch.from_numpy(obs_b).to(self.device)
            m = torch.from_numpy(mask_b.astype(bool)).to(self.device)
            with torch.amp.autocast(device_type=self.device.type, enabled=(self.device.type == "cuda")):
                out = snap_model(x)
            actions, _, _ = masked_categorical_sample(out["policy_logits"].float(), m)
            acts_np = actions.cpu().numpy()
            for idx, i in enumerate(group):
                self.envs[i].step(int(acts_np[idx]))
                self.total_plies += 1

    def _ensure_learner_turn(self):
        """After resets, advance any snapshot-first (Blue) turns so every env is on learner's turn."""
        if not self.snapshot_pool:
            return
        for _ in range(3):
            self._advance_snapshot_turns()
            # In the rare case a snapshot somehow ended the game on ply 1 (impossible in Halali, but safe)
            any_done = False
            for i, env in enumerate(self.envs):
                if env.done:
                    self._record_finished(env, i)
                    self._reset_env(i)
                    any_done = True
            if not any_done:
                break

    def _record_finished(self, env: FastHalaliEngine, env_idx: int = -1):
        self.total_games += 1
        if env.winner == 1:
            self.recent_blue_wins += 1
        elif env.winner == -1:
            self.recent_brown_wins += 1
        else:
            self.recent_draws += 1
        if env_idx >= 0:
            sid = int(self.env_opp_snap[env_idx])
            if 0 <= sid < len(self.snapshot_stats):
                col = int(self.env_train_color[env_idx])
                w = env.winner
                if (w == 1 and col == PLAYER_BLUE) or (w == -1 and col == PLAYER_BROWN):
                    pts = 1.0
                elif w == 0:
                    pts = 0.5
                else:
                    pts = 0.0
                self.snapshot_stats[sid][0] += pts
                self.snapshot_stats[sid][1] += 1.0

    @torch.no_grad()
    def collect_rollout(self) -> Dict[str, np.ndarray]:
        """Collect vectorized trajectories with exact alternating zero-sum GAE."""
        self.model.eval()
        T = self.rollout_steps
        N = self.num_envs

        obs_buf = np.zeros((T, N, *OBS_SHAPE), dtype=np.float32)
        mask_buf = np.zeros((T, N, ACTION_SPACE_SIZE), dtype=np.bool_)
        act_buf = np.zeros((T, N), dtype=np.int64)
        logp_buf = np.zeros((T, N), dtype=np.float32)
        val_buf = np.zeros((T, N), dtype=np.float32)
        player_buf = np.zeros((T, N), dtype=np.int8)
        rew_buf = np.zeros((T, N), dtype=np.float32)
        done_buf = np.zeros((T, N), dtype=np.bool_)
        wdl_tgt_buf = np.full((T, N), -1, dtype=np.int64)
        score_tgt_buf = np.zeros((T, N), dtype=np.float32)
        has_term_buf = np.zeros((T, N), dtype=np.bool_)

        ep_start = np.zeros(N, dtype=np.int32)
        self._ensure_learner_turn()

        for t in range(T):
            obs_step = np.stack([e.encode_obs() for e in self.envs], axis=0)
            mask_step = np.stack([e.get_legal_mask() for e in self.envs], axis=0).astype(np.bool_)
            players = np.array([e.current_player for e in self.envs], dtype=np.int8)
            prev_diffs = np.array(
                [e.scores[int(players[i])] - e.scores[1 - int(players[i])] for i, e in enumerate(self.envs)],
                dtype=np.float32,
            )

            x = torch.from_numpy(obs_step).to(self.device)
            m = torch.from_numpy(mask_step).to(self.device)
            with torch.amp.autocast(device_type=self.device.type, enabled=(self.device.type == "cuda")):
                out = self.model(x)
                val = value_from_wdl(out["wdl_logits"].float())
            actions, logp, _ = masked_categorical_sample(out["policy_logits"].float(), m)

            acts_np = actions.cpu().numpy()
            obs_buf[t] = obs_step
            mask_buf[t] = mask_step
            act_buf[t] = acts_np
            logp_buf[t] = logp.cpu().numpy()
            val_buf[t] = val.cpu().numpy()
            player_buf[t] = players

            # 1. Apply learner actions
            for i, env in enumerate(self.envs):
                env.step(int(acts_np[i]))
                self.total_plies += 1

            # 2. Immediately step snapshot opponents in batch (for non-self-play envs)
            # so learner receives the exact round-trip score delta AND terminal outcome!
            self._advance_snapshot_turns()

            # 3. Compute exact rewards & handle episode terminations
            for i, env in enumerate(self.envs):
                p = int(players[i])
                new_diff = float(env.scores[p] - env.scores[1 - p])
                r = self.score_shaping_scale * (new_diff - float(prev_diffs[i]))

                if env.done:
                    w = env.winner  # +1 Blue, -1 Brown, 0 Draw
                    v_win = float(w) if p == PLAYER_BLUE else float(-w)
                    r += v_win
                    done_buf[t, i] = True
                    self._record_finished(env, i)

                    final_blue = env.scores[PLAYER_BLUE]
                    final_brown = env.scores[PLAYER_BROWN]
                    for s_t in range(int(ep_start[i]), t + 1):
                        sp = int(player_buf[s_t, i])
                        sw = w if sp == PLAYER_BLUE else -w
                        wdl_tgt_buf[s_t, i] = 2 if sw > 0 else (0 if sw < 0 else 1)
                        sd = (final_blue - final_brown) if sp == PLAYER_BLUE else (final_brown - final_blue)
                        score_tgt_buf[s_t, i] = float(sd) / 30.0
                        has_term_buf[s_t, i] = True

                    self._reset_env(i)
                    ep_start[i] = t + 1
                else:
                    done_buf[t, i] = False

                rew_buf[t, i] = r

            # If any reset env has snapshot moving first as Blue, advance it now
            self._ensure_learner_turn()

        # Bootstrap value for step T
        obs_last = np.stack([e.encode_obs() for e in self.envs], axis=0)
        x_last = torch.from_numpy(obs_last).to(self.device)
        with torch.amp.autocast(device_type=self.device.type, enabled=(self.device.type == "cuda")):
            out_last = self.model(x_last)
            next_val = value_from_wdl(out_last["wdl_logits"].float()).cpu().numpy()
        next_player = np.array([e.current_player for e in self.envs], dtype=np.int8)

        # Compute Alternating Zero-Sum GAE!
        # In pure self-play, next state is opponent's turn -> next value & advantage have NEGATED sign!
        # When playing vs snapshot, next buffered state is SAME player -> POSITIVE sign!
        adv_buf = np.zeros((T, N), dtype=np.float32)
        last_gae = np.zeros(N, dtype=np.float32)

        for t in reversed(range(T)):
            if t == T - 1:
                nv = next_val
                np_arr = next_player
            else:
                nv = val_buf[t + 1]
                np_arr = player_buf[t + 1]

            non_term = (~done_buf[t]).astype(np.float32)
            # Sign flip if next buffered state belongs to the opponent
            sign = np.where(np_arr == player_buf[t], 1.0, -1.0).astype(np.float32)
            delta = rew_buf[t] + self.gamma * sign * nv * non_term - val_buf[t]
            last_gae = delta + self.gamma * self.gae_lambda * sign * non_term * last_gae
            adv_buf[t] = last_gae

        ret_buf = np.clip(adv_buf + val_buf, -1.5, 1.5)

        return {
            "obs": obs_buf.reshape(T * N, *OBS_SHAPE),
            "mask": mask_buf.reshape(T * N, ACTION_SPACE_SIZE),
            "actions": act_buf.reshape(T * N),
            "logp": logp_buf.reshape(T * N),
            "adv": adv_buf.reshape(T * N),
            "ret": ret_buf.reshape(T * N),
            "wdl_tgt": wdl_tgt_buf.reshape(T * N),
            "score_tgt": score_tgt_buf.reshape(T * N),
            "has_term": has_term_buf.reshape(T * N),
        }

    def update(self, batch: Dict[str, np.ndarray], ent_coef: float) -> Dict[str, float]:
        """Run PPO clipped surrogate + WDL + score-margin optimization epochs."""
        self.model.train()
        n = len(batch["actions"])
        obs_t = torch.from_numpy(batch["obs"])
        mask_t = torch.from_numpy(batch["mask"])
        act_t = torch.from_numpy(batch["actions"])
        old_logp_t = torch.from_numpy(batch["logp"])
        adv_t = torch.from_numpy(batch["adv"])
        ret_t = torch.from_numpy(batch["ret"])
        wdl_tgt_t = torch.from_numpy(batch["wdl_tgt"])
        score_tgt_t = torch.from_numpy(batch["score_tgt"])
        has_term_t = torch.from_numpy(batch["has_term"])

        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        stats = {"pi_loss": 0.0, "vf_loss": 0.0, "score_loss": 0.0, "ent": 0.0, "kl": 0.0, "clipfrac": 0.0}
        updates = 0

        for _ in range(self.ppo_epochs):
            perm = torch.randperm(n)
            epoch_kl = 0.0
            epoch_mb = 0
            for start in range(0, n, self.minibatch_size):
                idx = perm[start : start + self.minibatch_size]
                b_obs = obs_t[idx].to(self.device, non_blocking=True)
                b_mask = mask_t[idx].to(self.device, non_blocking=True)
                b_act = act_t[idx].to(self.device, non_blocking=True)
                b_old_logp = old_logp_t[idx].to(self.device, non_blocking=True)
                b_adv = adv_t[idx].to(self.device, non_blocking=True)
                b_ret = ret_t[idx].to(self.device, non_blocking=True)
                b_wdl = wdl_tgt_t[idx].to(self.device, non_blocking=True)
                b_score = score_tgt_t[idx].to(self.device, non_blocking=True)
                b_term = has_term_t[idx].to(self.device, non_blocking=True)

                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=self.device.type, enabled=(self.device.type == "cuda")):
                    out = self.model(b_obs)
                    new_logp, ent = masked_logprob_entropy(out["policy_logits"].float(), b_mask, b_act)
                    log_ratio = new_logp - b_old_logp
                    ratio = log_ratio.exp()

                    pg1 = -b_adv * ratio
                    pg2 = -b_adv * torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps)
                    pi_loss = torch.max(pg1, pg2).mean()

                    # Value loss: MSE on scalar value from WDL vs GAE return + CE on exact terminal WDL
                    val_pred = value_from_wdl(out["wdl_logits"].float())
                    vf_mse = F.smooth_l1_loss(val_pred, b_ret.clamp(-1.0, 1.0))

                    if b_term.any():
                        wdl_ce = F.cross_entropy(out["wdl_logits"].float()[b_term], b_wdl[b_term])
                        score_loss = F.smooth_l1_loss(out["score_diff"].float()[b_term], b_score[b_term])
                    else:
                        wdl_ce = torch.tensor(0.0, device=self.device)
                        score_loss = torch.tensor(0.0, device=self.device)

                    vf_loss = vf_mse + 0.5 * wdl_ce
                    ent_mean = ent.mean()
                    loss = pi_loss + self.vf_coef * vf_loss + self.score_coef * score_loss - ent_coef * ent_mean

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clipfrac = ((ratio - 1.0).abs() > self.clip_eps).float().mean().item()
                stats["pi_loss"] += float(pi_loss.item())
                stats["vf_loss"] += float(vf_loss.item())
                stats["score_loss"] += float(score_loss.item())
                stats["ent"] += float(ent_mean.item())
                stats["kl"] += approx_kl
                stats["clipfrac"] += clipfrac
                updates += 1
                epoch_kl += approx_kl
                epoch_mb += 1
            if self.target_kl is not None and epoch_mb > 0 and (epoch_kl / epoch_mb) > self.target_kl:
                break

        for k in stats:
            stats[k] /= max(1, updates)
        return stats

    def train(
        self,
        num_updates: int,
        save_dir: str,
        run_name: str = "ppo_se_resnet",
        snapshot_every: int = 25,
        log_every: int = 10,
        eval_callback=None,
        eval_every: int = 50,
    ) -> Dict:
        os.makedirs(save_dir, exist_ok=True)
        history = []
        t0 = time.time()
        print(
            f"[PPO:{run_name}] arch={self.arch} params={count_parameters(self.model):,} "
            f"device={self.device} envs={self.num_envs} steps={self.rollout_steps} updates={num_updates}",
            flush=True,
        )

        for upd in range(1, num_updates + 1):
            frac = (upd - 1) / max(1, num_updates - 1)
            ent_coef = self.ent_coef_start + frac * (self.ent_coef_end - self.ent_coef_start)

            batch = self.collect_rollout()
            metrics = self.update(batch, ent_coef=ent_coef)

            if upd % snapshot_every == 0:
                self._add_snapshot()

            if upd % log_every == 0 or upd == 1 or upd == num_updates:
                elapsed = time.time() - t0
                g_tot = max(1, self.recent_blue_wins + self.recent_brown_wins + self.recent_draws)
                b_wr = self.recent_blue_wins / g_tot
                br_wr = self.recent_brown_wins / g_tot
                row = {
                    "update": upd,
                    "elapsed_s": round(elapsed, 1),
                    "total_games": self.total_games,
                    "total_plies": self.total_plies,
                    "plies_per_s": round(self.total_plies / max(1e-3, elapsed), 1),
                    "blue_wr_recent": round(b_wr, 3),
                    "brown_wr_recent": round(br_wr, 3),
                    "ent_coef": round(ent_coef, 4),
                    **{k: round(v, 4) for k, v in metrics.items()},
                }
                if eval_callback is not None and (upd % eval_every == 0 or upd == num_updates):
                    row["eval"] = eval_callback(self.model, upd)
                history.append(row)
                print(
                    f"[PPO {upd:03d}/{num_updates}] {elapsed:5.1f}s | games={self.total_games:5d} "
                    f"({row['plies_per_s']:.0f} ply/s) | pi={metrics['pi_loss']:+.3f} "
                    f"vf={metrics['vf_loss']:.3f} sc={metrics['score_loss']:.3f} "
                    f"ent={metrics['ent']:.2f} kl={metrics['kl']:.4f} | B/Br={b_wr:.2f}/{br_wr:.2f}",
                    flush=True,
                )
                if "eval" in row:
                    print(f"   -> EVAL: {row['eval']}", flush=True)
                self.recent_blue_wins = 0
                self.recent_brown_wins = 0
                self.recent_draws = 0

        ckpt_path = os.path.join(save_dir, f"{run_name}.pt")
        torch.save(
            {
                "arch": self.arch,
                "run_name": run_name,
                "model_state_dict": self.model.state_dict(),
                "total_games": self.total_games,
                "total_plies": self.total_plies,
                "history": history,
            },
            ckpt_path,
        )
        print(f"[PPO:{run_name}] Saved final checkpoint to {ckpt_path}", flush=True)
        return {"checkpoint": ckpt_path, "history": history}
