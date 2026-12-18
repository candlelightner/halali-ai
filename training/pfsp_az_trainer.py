"""AlphaStar-Style PFSP League + Diversified Opening AlphaZero Trainer (Track 5).

Addresses the two key scaling bottlenecks discovered in Tracks 1-4:
  1. Pure self-play Blue/Brown drift (Brown reached 90% WR vs ExpectiAB-d4 while Blue
     lagged at 40-50% because self-play settled at 36% Blue / 60% Brown).
  2. Stylistic inbreeding against unseen heuristic geometries (e.g. ExpectiAB-d3-V2).

Mechanisms (100% zero-leakage — classical verifiers remain strictly held out!):
  - Mixed batch generation every iteration:
      * 60% Latest Self-Play (with 15% randomized 4-8 ply openings for board diversity)
      * 40% PFSP League Games against a pool of diverse frozen past champions
        (Gen-1 SE-ResNet, Gen-2 SE-ResNet, Track-2 Hybrid, Track-3 Alien Tabula-Rasa,
        Track-4 Gen-3 Contempt, plus newly promoted Track-5 snapshots every 6 iters).
  - Separate per-(opponent, learner_color) EMA win-rate tracking with AlphaStar
    PFSP priority `w ~ (1 - wr)^2 + 0.08`, automatically focusing extra training
    games on whichever color & opponent exploits the learner most!
  - Uniform replay sampling across stored positions.
  - Anti-draw contempt (`draw_contempt=0.25`) + KataGo root-value blending +
    49x4 Tile-Fate spatial auxiliary supervision.
"""

from __future__ import annotations

import copy
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from agents.fast_neural_mcts import FastBatchedChanceMCTS
from halali.constants import (
    BOARD_SIZE,
    CENTER_SQ,
    DC,
    DR,
    NUM_SQUARES,
    PLAYER_BLUE,
    PLAYER_BROWN,
    decode_action,
)
from halali.fast_engine import FastHalaliEngine
from models.networks import build_model, count_parameters
from training.az_trainer import AlphaZeroTrainer, ReplaySample


@dataclass
class LeagueMember:
    name: str
    arch: str
    model: torch.nn.Module
    searcher: FastBatchedChanceMCTS
    sims: int = 80
    # Running EMA of learner's win rate when learner plays Blue (0) or Brown (1)
    learner_wr_as_blue: float = 0.50
    learner_wr_as_brown: float = 0.50
    games_as_blue: int = 0
    games_as_brown: int = 0


class PFSPAlphaZeroTrainer(AlphaZeroTrainer):
    """PFSP League + Diversified Opening Chance-Node AlphaZero Trainer."""

    def __init__(
        self,
        *args,
        league_specs: Optional[List[Tuple[str, str, int]]] = None,
        league_fraction: float = 0.40,
        rand_open_prob: float = 0.15,
        rand_open_min_plies: int = 4,
        rand_open_max_plies: int = 8,
        snapshot_every: int = 6,
        max_snapshots: int = 4,
        league_blue_fraction: Optional[float] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.league_fraction = float(league_fraction)
        self.rand_open_prob = float(rand_open_prob)
        self.rand_open_min_plies = int(rand_open_min_plies)
        self.rand_open_max_plies = int(rand_open_max_plies)
        self.snapshot_every = int(snapshot_every)
        self.max_snapshots = int(max_snapshots)
        if league_blue_fraction is not None and not 0 <= league_blue_fraction <= 1:
            raise ValueError("league_blue_fraction must be between zero and one")
        self.league_blue_fraction = league_blue_fraction

        self.league: List[LeagueMember] = []
        self._snapshot_names: List[str] = []
        for name, ckpt_path, opp_sims in (league_specs or []):
            if os.path.exists(ckpt_path):
                self._add_league_from_ckpt(name, ckpt_path, opp_sims)
            else:
                print(f"[PFSP] Warning: skipping missing league ckpt {ckpt_path}", flush=True)

        print(
            f"[PFSP] Initialized league with {len(self.league)} diverse frozen opponents "
            f"(league_frac={self.league_fraction:.2f}, rand_open={self.rand_open_prob:.2f}): "
            f"{[m.name for m in self.league]}",
            flush=True,
        )

    def _add_league_from_ckpt(self, name: str, ckpt_path: str, opp_sims: int):
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        arch = ckpt["arch"]
        m = build_model(arch).to(self.device).eval()
        m.load_state_dict(ckpt["model_state_dict"])
        for p in m.parameters():
            p.requires_grad_(False)
        searcher = FastBatchedChanceMCTS(
            model=m,
            device=self.device,
            c_puct=self.c_puct,
            dirichlet_eps=0.10,
        )
        self.league.append(LeagueMember(name=name, arch=arch, model=m, searcher=searcher, sims=opp_sims))

    def add_live_snapshot(self, label: str, opp_sims: int = 96):
        """Freeze a snapshot of the current model into the PFSP league pool."""
        m = copy.deepcopy(self.model).to(self.device).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        searcher = FastBatchedChanceMCTS(
            model=m,
            device=self.device,
            c_puct=self.c_puct,
            dirichlet_eps=0.10,
        )
        # Keep snapshot pool bounded so VRAM stays tiny
        if len(self._snapshot_names) >= self.max_snapshots:
            oldest = self._snapshot_names.pop(0)
            self.league = [x for x in self.league if x.name != oldest]
        self._snapshot_names.append(label)
        self.league.append(LeagueMember(name=label, arch=self.arch, model=m, searcher=searcher, sims=opp_sims))
        print(f"[PFSP] Added live snapshot '{label}' to league (pool size={len(self.league)})", flush=True)

    def _init_tile_tracker(self) -> Tuple[np.ndarray, np.ndarray]:
        tb = np.full(NUM_SQUARES, -1, dtype=np.int8)
        tid = 0
        for sq in range(NUM_SQUARES):
            if sq != CENTER_SQ:
                tb[sq] = tid
                tid += 1
        return tb, np.zeros(48, dtype=np.uint8)

    def _update_tile_tracker(self, tb: np.ndarray, fates: np.ndarray, act: int, player: int):
        is_flip, r, c, d, dist = decode_action(act)
        if is_flip:
            return
        src_sq = r * BOARD_SIZE + c
        mover_tid = int(tb[src_sq])
        nr, nc = r + DR[d] * dist, c + DC[d] * dist
        tb[src_sq] = -1
        if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
            if mover_tid >= 0:
                fates[mover_tid] = 3
        else:
            dst_sq = nr * BOARD_SIZE + nc
            victim_tid = int(tb[dst_sq])
            if victim_tid >= 0:
                fates[victim_tid] = 1 if player == PLAYER_BLUE else 2
            tb[dst_sq] = mover_tid

    def _sample_puct_action(self, pol: np.ndarray, legal: np.ndarray, ply: int) -> int:
        p_legal = pol[legal].astype(np.float64)
        p_sum = p_legal.sum()
        if p_sum <= 1e-12:
            return int(self.rng.choice(legal))
        temp = self.temp_early if ply < self.temp_drop_ply else self.temp_late
        if temp <= 1e-3:
            return int(legal[int(np.argmax(p_legal))])
        p_sharp = np.power(np.clip(p_legal / p_sum, 1e-12, 1.0), 1.0 / temp)
        p_sharp /= p_sharp.sum()
        return int(self.rng.choice(legal, p=p_sharp))

    def _finalize_game_samples(
        self,
        env: FastHalaliEngine,
        traj: list,
        fates_blue_view: np.ndarray,
    ) -> Tuple[List[ReplaySample], int]:
        if env.done:
            w = env.winner
        else:
            bs_t, brs_t = env.scores[PLAYER_BLUE], env.scores[PLAYER_BROWN]
            w = 1 if bs_t > brs_t else (-1 if brs_t > bs_t else 0)
        b_score = env.scores[PLAYER_BLUE]
        br_score = env.scores[PLAYER_BROWN]
        fates_brown_view = np.where(
            fates_blue_view == 1, 2, np.where(fates_blue_view == 2, 1, fates_blue_view)
        ).astype(np.uint8)

        out: List[ReplaySample] = []
        for s_obs, s_mask, s_pol, s_p, s_rval, s_tb, s_tpol in traj:
            sw = w if s_p == PLAYER_BLUE else -w
            wdl_cls = 2 if sw > 0 else (0 if sw < 0 else 1)
            sd = (b_score - br_score) if s_p == PLAYER_BLUE else (br_score - b_score)
            f_lut = fates_blue_view if s_p == PLAYER_BLUE else fates_brown_view
            fg = np.zeros(NUM_SQUARES, dtype=np.uint8)
            occ = s_tb >= 0
            fg[occ] = f_lut[s_tb[occ]]
            out.append(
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
        return out, w

    def _new_game(self, seed: int) -> FastHalaliEngine:
        return FastHalaliEngine(seed=seed)

    def _finish_game(self, env: FastHalaliEngine) -> bool:
        """Historical training rule. Matched experiments can override this for both sources."""
        return env.done or env.ply_count >= 320

    def _generate_diversified_selfplay(self, num_games: int) -> Tuple[List[ReplaySample], Dict[str, float]]:
        """Self-play games where `rand_open_prob` start from 4-8 random plies for board diversity."""
        self.model.eval()
        all_samples: List[ReplaySample] = []
        blue_wins = brown_wins = draws = total_plies = 0
        games_done = 0

        while games_done < num_games:
            bs = min(self.num_parallel_games, num_games - games_done)
            envs = [self._new_game(int(self.rng.integers(0, 2**62))) for _ in range(bs)]
            tile_boards, tile_fates = [], []
            ply_counts = [0] * bs
            for i in range(bs):
                tb, tf = self._init_tile_tracker()
                # KataGo-style opening diversification
                if self.rand_open_prob > 0.0 and self.rng.random() < self.rand_open_prob:
                    n_rand = int(self.rng.integers(self.rand_open_min_plies, self.rand_open_max_plies + 1))
                    for _ in range(n_rand):
                        if envs[i].done:
                            break
                        legal = envs[i].get_legal_actions()
                        act = int(self.rng.choice(legal))
                        p_cur = envs[i].current_player
                        self._update_tile_tracker(tb, tf, act, p_cur)
                        envs[i].step(act)
                        ply_counts[i] += 1
                tile_boards.append(tb)
                tile_fates.append(tf)

            trajs = [[] for _ in range(bs)]
            active_ids = [i for i in range(bs) if not envs[i].done]

            while active_ids:
                cur_states = [envs[i] for i in active_ids]
                obs_cur = [s.encode_obs() for s in cur_states]
                mask_cur = [s.get_legal_mask().astype(np.bool_) for s in cur_states]

                is_full = bool(self.rng.random() < self.full_search_prob)
                sims = self.full_sims if is_full else self.fast_sims
                policies, root_vals = self.searcher.search_puct_batch(
                    cur_states, num_sims=sims, rng=self.rng, add_noise=is_full
                )

                next_active = []
                for k, i in enumerate(active_ids):
                    env = envs[i]
                    p = env.current_player
                    legal = env.get_legal_actions()
                    pol = policies[k]
                    act = self._sample_puct_action(pol, legal, ply_counts[i])
                    if is_full and self.policy_prune_eps > 0.0:
                        pol = self._prune_policy(pol, legal)

                    trajs[i].append(
                        (
                            obs_cur[k].astype(np.float16),
                            mask_cur[k],
                            pol.astype(np.float16),
                            p,
                            float(root_vals[k]),
                            tile_boards[i].copy(),
                            is_full,
                        )
                    )
                    self._update_tile_tracker(tile_boards[i], tile_fates[i], act, p)
                    env.step(act)
                    ply_counts[i] += 1

                    if self._finish_game(env):
                        samps, w = self._finalize_game_samples(env, trajs[i], tile_fates[i])
                        all_samples.extend(samps)
                        if w == 1:
                            blue_wins += 1
                        elif w == -1:
                            brown_wins += 1
                        else:
                            draws += 1
                        total_plies += ply_counts[i]
                        games_done += 1
                    else:
                        next_active.append(i)
                active_ids = next_active

        return all_samples, {
            "sp_games": num_games,
            "sp_blue_wr": round(blue_wins / max(1, num_games), 3),
            "sp_brown_wr": round(brown_wins / max(1, num_games), 3),
            "sp_draw_r": round(draws / max(1, num_games), 3),
            "sp_plies": round(total_plies / max(1, num_games), 1),
        }

    def _generate_league_games(
        self, num_games: int, *, opponent_index: Optional[int] = None, extra_blue: Optional[bool] = None
    ) -> Tuple[List[ReplaySample], Dict[str, float]]:
        """Play one fully GPU-saturated batch of games against a PFSP-sampled frozen opponent.

        Instead of fracturing `num_games` across all N opponents sequentially (tiny B~10 GPU
        batches -> 8x slower!), we sample ONE opponent per iteration from the AlphaStar PFSP
        distribution and allocate the Blue/Brown split within that batch proportionally to
        `(1 - wr_blue)^2` vs `(1 - wr_brown)^2`. Over iterations this yields the exact same
        PFSP opponent distribution at full L4 GPU batch saturation (~8.5x faster!).
        """
        if not self.league or num_games <= 0:
            return [], {}
        self.model.eval()

        # 1. Sample 1 opponent for this iteration weighted by max/mean weakness across colors
        opp_weights = np.array(
            [
                ((1.0 - m.learner_wr_as_blue) ** 2 + (1.0 - m.learner_wr_as_brown) ** 2) * 0.5 + 0.08
                for m in self.league
            ],
            dtype=np.float64,
        )
        opp_weights /= opp_weights.sum()
        m_idx = opponent_index if opponent_index is not None else int(self.rng.choice(len(self.league), p=opp_weights))
        mem = self.league[m_idx]

        # 2. Allocate Blue vs Brown games within the batch via per-color PFSP priority
        w_blue = (1.0 - mem.learner_wr_as_blue) ** 2 + 0.08
        w_brown = (1.0 - mem.learner_wr_as_brown) ** 2 + 0.08
        p_blue = float(np.clip(w_blue / (w_blue + w_brown), 0.25, 0.75))
        if self.league_blue_fraction is not None:
            p_blue = self.league_blue_fraction
        n_blue = int(round(num_games * p_blue))
        if extra_blue is not None and p_blue == 0.5 and num_games % 2:
            n_blue = num_games // 2 + int(extra_blue)
        n_brown = num_games - n_blue
        learner_colors = [PLAYER_BLUE] * n_blue + [PLAYER_BROWN] * n_brown

        all_samples: List[ReplaySample] = []
        l_blue_w = l_blue_n = l_brown_w = l_brown_n = l_draws = total_plies = 0

        n_g = len(learner_colors)
        envs = [self._new_game(int(self.rng.integers(0, 2**62))) for _ in range(n_g)]
        tile_boards, tile_fates = [], []
        for _ in range(n_g):
            tb, tf = self._init_tile_tracker()
            tile_boards.append(tb)
            tile_fates.append(tf)
        trajs = [[] for _ in range(n_g)]
        ply_counts = [0] * n_g
        active_ids = list(range(n_g))

        while active_ids:
            l_ids = [i for i in active_ids if envs[i].current_player == learner_colors[i]]
            o_ids = [i for i in active_ids if envs[i].current_player != learner_colors[i]]

            actions_map: Dict[int, int] = {}

            if l_ids:
                l_states = [envs[i] for i in l_ids]
                obs_cur = [s.encode_obs() for s in l_states]
                mask_cur = [s.get_legal_mask().astype(np.bool_) for s in l_states]
                is_full = bool(self.rng.random() < self.full_search_prob)
                sims = self.full_sims if is_full else self.fast_sims
                policies, root_vals = self.searcher.search_puct_batch(
                    l_states, num_sims=sims, rng=self.rng, add_noise=is_full
                )
                for k, i in enumerate(l_ids):
                    legal = envs[i].get_legal_actions()
                    pol = policies[k]
                    act = self._sample_puct_action(pol, legal, ply_counts[i])
                    actions_map[i] = act
                    if is_full and self.policy_prune_eps > 0.0:
                        pol = self._prune_policy(pol, legal)
                    trajs[i].append(
                        (
                            obs_cur[k].astype(np.float16),
                            mask_cur[k],
                            pol.astype(np.float16),
                            envs[i].current_player,
                            float(root_vals[k]),
                            tile_boards[i].copy(),
                            is_full,
                        )
                    )

            if o_ids:
                o_states = [envs[i] for i in o_ids]
                o_pols, _ = mem.searcher.search_puct_batch(
                    o_states, num_sims=mem.sims, rng=self.rng, add_noise=True
                )
                for k, i in enumerate(o_ids):
                    legal = envs[i].get_legal_actions()
                    act = self._sample_puct_action(o_pols[k], legal, ply_counts[i])
                    actions_map[i] = act

            next_active = []
            for i in active_ids:
                env = envs[i]
                p = env.current_player
                act = actions_map[i]
                self._update_tile_tracker(tile_boards[i], tile_fates[i], act, p)
                env.step(act)
                ply_counts[i] += 1

                if self._finish_game(env):
                    samps, w = self._finalize_game_samples(env, trajs[i], tile_fates[i])
                    all_samples.extend(samps)
                    total_plies += ply_counts[i]
                    l_col = learner_colors[i]
                    l_score = (
                        0.5
                        if w == 0
                        else (
                            1.0
                            if (w == 1 and l_col == PLAYER_BLUE) or (w == -1 and l_col == PLAYER_BROWN)
                            else 0.0
                        )
                    )
                    if w == 0:
                        l_draws += 1
                    if l_col == PLAYER_BLUE:
                        l_blue_n += 1
                        l_blue_w += l_score
                        mem.games_as_blue += 1
                        mem.learner_wr_as_blue = 0.85 * mem.learner_wr_as_blue + 0.15 * l_score
                    else:
                        l_brown_n += 1
                        l_brown_w += l_score
                        mem.games_as_brown += 1
                        mem.learner_wr_as_brown = 0.85 * mem.learner_wr_as_brown + 0.15 * l_score
                else:
                    next_active.append(i)
            active_ids = next_active

        return all_samples, {
            "lg_opp": mem.name,
            "lg_games": num_games,
            "lg_blue_n": l_blue_n,
            "lg_blue_wr": round(l_blue_w / max(1, l_blue_n), 3),
            "lg_brown_n": l_brown_n,
            "lg_brown_wr": round(l_brown_w / max(1, l_brown_n), 3),
            "lg_draw_r": round(l_draws / max(1, num_games), 3),
            "lg_plies": round(total_plies / max(1, num_games), 1),
        }

    def generate_self_play_games(self, num_games: int) -> Tuple[List[ReplaySample], Dict[str, float]]:
        n_league = int(round(num_games * self.league_fraction)) if self.league else 0
        n_sp = num_games - n_league

        sp_samples, sp_stats = self._generate_diversified_selfplay(n_sp)
        lg_samples, lg_stats = self._generate_league_games(n_league)

        samples = sp_samples + lg_samples
        self.total_games += num_games
        self.total_samples += len(samples)

        stats = {
            "games": num_games,
            "samples": len(samples),
            "avg_plies": sp_stats.get("sp_plies", 0.0),
            "blue_wr": sp_stats.get("sp_blue_wr", 0.0),
            "brown_wr": sp_stats.get("sp_brown_wr", 0.0),
            "draw_r": sp_stats.get("sp_draw_r", 0.0),
            **lg_stats,
        }
        return samples, stats

    def train(
        self,
        num_iters: int,
        games_per_iter: int,
        train_steps_per_iter: int,
        save_dir: str,
        run_name: str,
        eval_callback=None,
        eval_every: int = 6,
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
            f"[PFSP-AZ:{run_name}] arch={self.arch} params={count_parameters(self.model):,} "
            f"iters={num_iters} games/iter={games_per_iter} steps/iter={train_steps_per_iter} "
            f"league_frac={self.league_fraction} contempt={self.draw_contempt}",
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
                "lr": round(float(self.optimizer.param_groups[0]["lr"]), 6),
                **sp_stats,
                **{k: round(v, 4) for k, v in tr_stats.items()},
            }
            fate_str = f" fate={tr_stats['fate_loss']:.3f}" if tr_stats.get("fate_loss", 0.0) > 0.0 else ""
            lg_str = (
                f" | LG({sp_stats.get('lg_opp','?')}: B={sp_stats.get('lg_blue_wr',0):.2f}[{sp_stats.get('lg_blue_n',0)}] "
                f"Br={sp_stats.get('lg_brown_wr',0):.2f}[{sp_stats.get('lg_brown_n',0)}])"
                if self.league
                else ""
            )
            print(
                f"[{run_name} {it:02d}/{num_iters}] {elapsed:6.1f}s (sp={sp_sec:5.1f}s tr={tr_sec:4.1f}s) | "
                f"games={self.total_games:5d} buf={len(self.replay):6d} | "
                f"pi={tr_stats['pi_loss']:.3f} wdl={tr_stats['wdl_loss']:.3f} "
                f"vb={tr_stats['val_blend_loss']:.3f} sc={tr_stats['score_loss']:.3f}{fate_str} | "
                f"SP B/Br/D={sp_stats['blue_wr']:.2f}/{sp_stats['brown_wr']:.2f}/{sp_stats['draw_r']:.2f} "
                f"plies={sp_stats['avg_plies']:.1f}{lg_str}",
                flush=True,
            )

            if self.snapshot_every > 0 and it % self.snapshot_every == 0 and it < num_iters:
                self.add_live_snapshot(f"{run_name}_i{it}", opp_sims=96)

            if it % save_freq == 0 or it == num_iters:
                ckpt_path = os.path.join(save_dir, f"{run_name}.pt")
                torch.save(
                    {
                        "arch": self.arch,
                        "algorithm": "pfsp_puct",
                        "run_name": run_name,
                        "iter": it,
                        "model_state_dict": self.model.state_dict(),
                        "total_games": self.total_games,
                    },
                    ckpt_path,
                )

            if eval_callback is not None and (it % eval_every == 0 or it == num_iters):
                row["eval"] = eval_callback(self.model, it)
                print(f"   -> EVAL: {row['eval']}", flush=True)

            history.append(row)

        return {
            "run_name": run_name,
            "arch": self.arch,
            "algorithm": "pfsp_puct",
            "total_games": self.total_games,
            "history": history,
            "checkpoint": os.path.join(save_dir, f"{run_name}.pt"),
        }
