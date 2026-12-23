"""Track 19 Stage 2: Online Gumbel AlphaZero RL + Decaying Classical/PFSP League + EMA.

Trains HalaliFormer (from Stage 1 warmstart) online with:
  - 100% Gumbel-Top-m (m=16) Sequential Halving completedQ targets (zero Dirichlet, zero prune_eps)
  - Decaying opponent league per generation (self-play + ExpectiAB-d4 + ExpectiAB-d4-V2 + Track15/PFSP/past)
  - Decaying d4 advisor candidate injection during early generations (eliminated once net surpasses d4)
  - Zero-BatchNorm Pre-RMSNorm + EMA shadow weights (decay=0.995) + gentle R-NaD KL anchor (0.01)
  - Zero-sum TD(lambda=0.85) + KataGo 6/16-ply short-horizon value/score + soft-policy + opp-reply + fate
  - Live Tactical Probe Suite + periodic P128 gates vs Track 15 extended AND ExpectiAB-d4
  - Resumable generation checkpoints & final fresh 256-pair P128 confirmation arena.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ["HALALI_CHANCE_MODE"] = "baseline"

import numpy as np
import torch
import torch.nn.functional as F

from agents.fast_neural_mcts import FastBatchedChanceMCTS, load_fast_mcts_lib
from agents.search_agents import ExpectiAlphaBetaAgent
from eval.batched_arena import play_batched_duplicate_match
from halali.constants import ACTION_SPACE_SIZE, OBS_SHAPE
from models.networks import build_model, count_parameters
from models.track17 import augment, features
from scripts.collect_track15 import BucketedReplay
from scripts.eval_track8_matched import SAFETY_LIMIT, board_values, bootstrap, load_model, record_match
from scripts.eval_track13 import Player
from scripts.eval_track16 import Classical
from scripts.probe_track19 import run_probes
from scripts.run_track9_distill import atomic, digest, restore_state
from scripts.track19_stage1 import _apply_d4_batch_gpu, collect_arm

PARENT = ROOT / "checkpoints/track15_extended.pt"
PFSP5A = ROOT / "checkpoints/pfsp_league_s5a.pt"


class TacticalBucketedReplay(BucketedReplay):
    """Host-side C++ OpenMP tactical augmentation before single CUDA-graph upload."""

    def __call__(self, obs):
        return super().__call__(augment(obs, self.reference.tactical_mode))


def make_replay_evaluator(model, device, score_weight: float):
    if device.type != "cuda":
        return None
    if getattr(model, "tactical_mode", 0):
        return TacticalBucketedReplay(model, device, score_weight)
    return BucketedReplay(model, device, score_weight)


def pack_rows_to_arrays(rows: List[dict]) -> dict:
    """Convert raw list of row dicts into decoded float16 RAM arrays for fast training."""
    n = len(rows)
    states_raw = np.stack([r["state"] for r in rows], axis=0)
    obs36 = np.empty((n, *OBS_SHAPE), dtype=np.float32)
    for i in range(n):
        obs36[i] = restore_state(states_raw[i]).encode_obs()
    tact10 = features(obs36, mode=3)
    obs46 = np.concatenate((obs36, tact10), axis=1).astype(np.float16)

    widths = np.array([len(r["pol_actions"]) for r in rows], dtype=np.uint16)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(widths, out=offsets[1:])

    return dict(
        n=n,
        obs46=obs46,
        offsets=offsets,
        actions=np.concatenate([r["pol_actions"] for r in rows], axis=0),
        probs=np.concatenate([r["pol_probs"] for r in rows], axis=0),
        td_v=np.array([r["td_v"] for r in rows], dtype=np.float32),
        term_v=np.array([r["term_v"] for r in rows], dtype=np.float32),
        wdl_cls=np.array([r["wdl_cls"] for r in rows], dtype=np.int64),
        final_margin=np.array([r["final_margin"] for r in rows], dtype=np.float32) / 30.0,
        st_val=np.stack([r["st_val"] for r in rows], axis=0).astype(np.float32),
        st_score=np.stack([r["st_score"] for r in rows], axis=0).astype(np.float32),
        opp_action=np.array([r["opp_action"] for r in rows], dtype=np.int64),
        fate=np.stack([r["fate"] for r in rows], axis=0).astype(np.uint8),
    )


def load_anchor_buffer(path: Path, max_rows: int, seed: int) -> Optional[dict]:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as d:
        n_all = len(d["states"])
        rng = np.random.default_rng(seed)
        if n_all > max_rows:
            keep = np.sort(rng.choice(n_all, size=max_rows, replace=False))
        else:
            keep = np.arange(n_all)
        states_raw = d["states"][keep]
        widths_all = d["widths"]
        offs_all = np.zeros(n_all + 1, dtype=np.int64)
        np.cumsum(widths_all, out=offs_all[1:])
        actions_all = d["actions"]
        probs_all = d["probs"]
        act_list, prob_list, w_list = [], [], []
        for i in keep:
            s, e = offs_all[i], offs_all[i + 1]
            act_list.append(actions_all[s:e])
            prob_list.append(probs_all[s:e])
            w_list.append(e - s)
        n = len(keep)
        obs36 = np.empty((n, *OBS_SHAPE), dtype=np.float32)
        for j in range(n):
            obs36[j] = restore_state(states_raw[j]).encode_obs()
        tact10 = features(obs36, mode=3)
        obs46 = np.concatenate((obs36, tact10), axis=1).astype(np.float16)
        offsets = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(np.array(w_list, dtype=np.int64), out=offsets[1:])
        return dict(
            n=n,
            obs46=obs46,
            offsets=offsets,
            actions=np.concatenate(act_list, axis=0),
            probs=np.concatenate(prob_list, axis=0),
            td_v=d["td_v"][keep].astype(np.float32),
            term_v=d["term_v"][keep].astype(np.float32),
            wdl_cls=d["wdl_cls"][keep].astype(np.int64),
            final_margin=d["final_margin"][keep].astype(np.float32) / 30.0,
            st_val=d["st_val"][keep].astype(np.float32),
            st_score=d["st_score"][keep].astype(np.float32),
            opp_action=d["opp_action"][keep].astype(np.int64),
            fate=d["fate"][keep].astype(np.uint8),
        )


def league_schedule(gen: int, games_per_gen: int, smoke: bool) -> List[Tuple[str, int, str, bool]]:
    """Return list of (arm_name, n_games, opp_kind, use_d4_advisor) for this generation."""
    if smoke:
        return [("self", 4, "self", False), ("d4", 2, "d4", True), ("past", 2, "track15", False)]
    if gen < 4:
        # Early RL: strong tactical diversity (25% classical d4/d4v2 + 15% neural league + 60% self)
        n_d4 = int(round(games_per_gen * 0.15))
        n_d4v2 = int(round(games_per_gen * 0.10))
        n_past = int(round(games_per_gen * 0.15))
        n_self = games_per_gen - n_d4 - n_d4v2 - n_past
        use_adv = (gen < 2)
        return [
            ("self", n_self, "self", False),
            ("d4", n_d4, "d4", use_adv),
            ("d4v2", n_d4v2, "d4v2", use_adv),
            ("league", n_past, "league", False),
        ]
    elif gen < 8:
        # Mid RL: decay classical to 15%, increase self-play to 75%
        n_d4 = int(round(games_per_gen * 0.08))
        n_d4v2 = int(round(games_per_gen * 0.07))
        n_past = int(round(games_per_gen * 0.10))
        n_self = games_per_gen - n_d4 - n_d4v2 - n_past
        return [
            ("self", n_self, "self", False),
            ("d4", n_d4, "d4", False),
            ("d4v2", n_d4v2, "d4v2", False),
            ("league", n_past, "league", False),
        ]
    else:
        # Late scaling RL: 85% self-play + 5% classical anti-forgetting + 10% past snapshots
        n_d4 = int(round(games_per_gen * 0.03))
        n_d4v2 = int(round(games_per_gen * 0.02))
        n_past = int(round(games_per_gen * 0.10))
        n_self = games_per_gen - n_d4 - n_d4v2 - n_past
        return [
            ("self", n_self, "self", False),
            ("d4", n_d4, "d4", False),
            ("d4v2", n_d4v2, "d4v2", False),
            ("league", n_past, "league", False),
        ]


def run_gate_eval(
    ema_model: torch.nn.Module,
    t15_search: FastBatchedChanceMCTS,
    device: torch.device,
    pairs: int,
    sims: int,
    depth: int,
    seed_base: int,
) -> dict:
    """Fast matched-P128 gate vs Track 15 extended AND ExpectiAB-d4."""
    cand_search = FastBatchedChanceMCTS(ema_model, device, fpu_reduction=0.15, score_weight=0.08)
    cand_search.puct_evaluator = make_replay_evaluator(ema_model, device, cand_search.score_weight)

    class EvalPlayer(Player):
        def __init__(self, name, search, cfg):
            super().__init__(name, search, cfg)
            self.adaptive = False

    out = {}
    for mname, opp_kind, s_off in [("vs_track15", "t15", 0), ("vs_d4", "d4", 50_000)]:
        seed = seed_base + s_off
        cfg = dict(seed=seed, pairs=pairs, classical_depth=depth, schedule=dict(base=sims))
        pa = EvalPlayer("cand", cand_search, cfg)
        pb = Classical(cfg) if opp_kind == "d4" else EvalPlayer("track15", t15_search, cfg)
        if opp_kind == "d4":
            pb.name = "d4"
        snaps = {}
        try:
            summary, games = play_batched_duplicate_match(
                pa, pb, paired_boards=pairs, seed_offset=seed, max_plies_safety=SAFETY_LIMIT, scores_at_350=snaps
            )
        finally:
            if isinstance(pb, Classical):
                pb.pool.shutdown()
        full = record_match(summary, games, snaps)
        vals = board_values(full, "cand", pb.name, seed, pairs)
        est = bootstrap(vals)["natural"]["overall"]
        margins = [((g.blue_score - g.brown_score) if g.blue_name == "cand" else (g.brown_score - g.blue_score)) for g in games]
        outcomes = [((1.0 + g.winner) / 2.0 if g.blue_name == "cand" else (1.0 - g.winner) / 2.0) for g in games]
        l_m = [m for m, o in zip(margins, outcomes) if o == 0.0]
        out[mname] = dict(
            score=round(est["score"], 4),
            ci95=[round(x, 4) for x in est["score_ci95"]],
            margin=round(est["margin"], 2),
            blow50=sum(1 for m in l_m if m <= -50),
            losses=len(l_m),
            mean_plies=round(float(np.mean([g.plies for g in games])), 1),
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-ckpt", default=str(ROOT / "checkpoints/track19_s1_med.pt"))
    p.add_argument("--anchor-data", default=str(ROOT / "data/track19_s1_data.npz"))
    p.add_argument("--run-name", default="track19_s2_gumbel")
    p.add_argument("--gens", type=int, default=12)
    p.add_argument("--games-per-gen", type=int, default=512)
    p.add_argument("--sims", type=int, default=192)
    p.add_argument("--steps-per-gen", type=int, default=450)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--eta-min", type=float, default=3e-5)
    p.add_argument("--kl-anchor", type=float, default=0.01)
    p.add_argument("--window-gens", type=int, default=4)
    p.add_argument("--anchor-frac", type=float, default=0.0)
    p.add_argument("--gumbel-c-visit", type=float, default=16.0)
    p.add_argument("--gumbel-c-scale", type=float, default=0.16)
    p.add_argument("--seed", type=int, default=19_200_001)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    assert load_fast_mcts_lib().mcts_chance_mode() == 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    init_path = Path(args.init_ckpt)
    ckpt_obj = torch.load(init_path, map_location="cpu", weights_only=False)
    arch = ckpt_obj["arch"]
    model = build_model(arch).to(device)
    model.load_state_dict(ckpt_obj["model_state_dict"], strict=True)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    print(f"Loaded Stage-1 init {init_path} ({arch}, {count_parameters(model):,} params) on {device}", flush=True)

    t15_model = load_model(PARENT, device)
    t15_search = FastBatchedChanceMCTS(t15_model, device, fpu_reduction=0.15, score_weight=0.08)
    t15_search.puct_evaluator = make_replay_evaluator(t15_model, device, t15_search.score_weight)

    pfsp_model = load_model(PFSP5A, device)
    pfsp_search = FastBatchedChanceMCTS(pfsp_model, device, fpu_reduction=0.15, score_weight=0.08)
    pfsp_search.puct_evaluator = make_replay_evaluator(pfsp_model, device, pfsp_search.score_weight)

    d4_v0 = ExpectiAlphaBetaAgent(depth=2 if args.smoke else 4, eval_mode=0)
    d4_v1 = ExpectiAlphaBetaAgent(depth=2 if args.smoke else 4, eval_mode=1)

    n_gens = 2 if args.smoke else args.gens
    games_per_gen = 8 if args.smoke else args.games_per_gen
    sims = 16 if args.smoke else args.sims
    steps_per_gen = 15 if args.smoke else args.steps_per_gen
    batch_size = 64 if args.smoke else args.batch_size
    batch_g = 8 if args.smoke else 128
    max_plies = 120 if args.smoke else 450
    max_rows = 40 if args.smoke else 150

    anchor_buf = load_anchor_buffer(Path(args.anchor_data), max_rows=500 if args.smoke else 60_000, seed=args.seed) if args.anchor_frac > 0 else None
    if anchor_buf is not None:
        print(f"Loaded Stage-1 anchor buffer: {anchor_buf['n']} rows", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-4, betas=(0.9, 0.95))
    total_steps = n_gens * steps_per_gen
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    window_bufs: List[dict] = []
    past_snapshots: List[dict] = [copy.deepcopy(ema_model.state_dict())]
    out_dir = ROOT / ("logs" if args.smoke else "checkpoints")
    exp_dir = ROOT / ("logs" if args.smoke else "experiments")
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_out = out_dir / f"{args.run_name}.pt"
    best_ckpt_out = out_dir / f"{args.run_name}_best.pt"
    report_out = exp_dir / f"{args.run_name}.json"

    rng = np.random.default_rng(args.seed + 100)
    history = []
    best_gate_score = -1.0
    gstep = 0
    t_all = time.monotonic()

    def sample_batch_from_buf(buf: dict, k: int):
        idxs = rng.integers(0, buf["n"], size=k)
        pi = np.zeros((k, ACTION_SPACE_SIZE), dtype=np.float32)
        offs, acts, prs = buf["offsets"], buf["actions"], buf["probs"]
        for j, i in enumerate(idxs):
            s, e = offs[i], offs[i + 1]
            pi[j, acts[s:e]] = prs[s:e].astype(np.float32)
        syms = rng.integers(0, 8, size=k)
        x_np, pi_np, opp_np, fate_np = _apply_d4_batch_gpu(
            buf["obs46"][idxs].astype(np.float32), pi, buf["opp_action"][idxs], buf["fate"][idxs], syms
        )
        w_term = np.zeros((k, 3), dtype=np.float32)
        w_term[np.arange(k), buf["wdl_cls"][idxs]] = 1.0
        tv = np.clip(buf["td_v"][idxs], -1.0, 1.0)
        w_td = np.zeros((k, 3), dtype=np.float32)
        w_td[:, 2] = 0.5 * (1.0 + tv)
        w_td[:, 0] = 0.5 * (1.0 - tv)
        wdl_np = 0.45 * w_term + 0.55 * w_td
        return x_np, pi_np, wdl_np, buf["final_margin"][idxs], buf["st_val"][idxs], buf["st_score"][idxs], opp_np, fate_np

    for gen in range(n_gens):
        gen_t0 = time.monotonic()
        ema_model.eval()
        # Use EMA model for clean, low-variance Gumbel data collection!
        gen_search = FastBatchedChanceMCTS(
            ema_model, device, fpu_reduction=0.15, score_weight=0.12, gumbel_m=16,
            gumbel_c_visit=args.gumbel_c_visit, gumbel_c_scale=args.gumbel_c_scale,
        )
        gen_search.puct_evaluator = make_replay_evaluator(ema_model, device, gen_search.score_weight)

        sched = league_schedule(gen, games_per_gen, args.smoke)
        gen_rows: List[dict] = []
        arm_reports = []
        gid_off = gen * 10_000

        for aid, (aname, ng, okind, use_adv) in enumerate(sched):
            if ng <= 0:
                continue
            sbase = args.seed + gen * 1_000_000 + aid * 100_000
            if okind == "self":
                rows, st = collect_arm(
                    aname, aid, ng, sbase, gen_search, "self", None, sims, 0, None,
                    batch_g, max_plies, max_rows, 0.15, gid_off,
                )
            elif okind == "d4":
                rows, st = collect_arm(
                    aname, aid, ng, sbase, gen_search, "classical", d4_v0, sims, 0, d4_v0 if use_adv else None,
                    batch_g, max_plies, max_rows, 0.15, gid_off,
                )
            elif okind == "d4v2":
                rows, st = collect_arm(
                    aname, aid, ng, sbase, gen_search, "classical", d4_v1, sims, 0, d4_v1 if use_adv else None,
                    batch_g, max_plies, max_rows, 0.15, gid_off,
                )
            elif okind == "track15":
                rows, st = collect_arm(
                    aname, aid, ng, sbase, gen_search, "pfsp", t15_search, sims, 16 if args.smoke else 128, None,
                    batch_g, max_plies, max_rows, 0.15, gid_off,
                )
            else:
                # Rotate league opponent among Track 15, PFSP-5A, and past snapshots
                pick = gen % 3
                if pick == 0:
                    opp_s, opp_tag = t15_search, "league_t15"
                elif pick == 1:
                    opp_s, opp_tag = pfsp_search, "league_pfsp"
                else:
                    snap_m = build_model(arch).to(device).eval().requires_grad_(False)
                    snap_m.load_state_dict(past_snapshots[int(rng.integers(0, len(past_snapshots)))], strict=True)
                    opp_s = FastBatchedChanceMCTS(snap_m, device, fpu_reduction=0.15, score_weight=0.08)
                    opp_s.puct_evaluator = make_replay_evaluator(snap_m, device, opp_s.score_weight)
                    opp_tag = "league_past"
                rows, st = collect_arm(
                    opp_tag, aid, ng, sbase, gen_search, "pfsp", opp_s, sims, 16 if args.smoke else 128, None,
                    batch_g, max_plies, max_rows, 0.15, gid_off,
                )
            gen_rows.extend(rows)
            arm_reports.append(st)
            gid_off += ng

        # Release CUDA graph cache from gen_search before training
        del gen_search
        if device.type == "cuda":
            torch.cuda.empty_cache()

        gen_buf = pack_rows_to_arrays(gen_rows)
        window_bufs.append(gen_buf)
        if len(window_bufs) > args.window_gens:
            window_bufs.pop(0)

        # Measure Gumbel policy entropy of newly collected data (watch for v3/v4 drift!)
        offs, prs = gen_buf["offsets"], gen_buf["probs"]
        ents = []
        for i in range(min(2000, gen_buf["n"])):
            pr = prs[offs[i] : offs[i + 1]].astype(np.float64)
            pr = pr[pr > 1e-9]
            ents.append(float(-np.sum(pr * np.log(pr))))
        gen_pi_ent = round(float(np.mean(ents)), 4)

        # Freeze EMA snapshot for R-NaD KL anchor during this generation's updates
        ref_model = copy.deepcopy(ema_model).eval().requires_grad_(False)

        # Online RL updates across sliding window + anchor buffer
        model.train()
        loss_acc = {k: 0.0 for k in ("pol", "soft", "opp", "wdl", "score", "stv", "fate", "kl")}
        for st_i in range(steps_per_gen):
            prog = gstep / max(1, total_steps - 1)
            cur_lr = args.eta_min + 0.5 * (args.lr - args.eta_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            # Split batch across newest gen (35%), older window gens (50%), and Stage-1 anchor (15%)
            k_anc = int(round(batch_size * args.anchor_frac)) if anchor_buf is not None else 0
            k_win = batch_size - k_anc
            parts = []
            if len(window_bufs) == 1:
                parts.append(sample_batch_from_buf(window_bufs[0], k_win))
            else:
                k_new = int(round(k_win * 0.42))
                k_old = k_win - k_new
                parts.append(sample_batch_from_buf(window_bufs[-1], k_new))
                old_list = window_bufs[:-1]
                per_old = [k_old // len(old_list)] * len(old_list)
                for r_i in range(k_old % len(old_list)):
                    per_old[r_i] += 1
                for ob, ko in zip(old_list, per_old):
                    if ko > 0:
                        parts.append(sample_batch_from_buf(ob, ko))
            if k_anc > 0:
                parts.append(sample_batch_from_buf(anchor_buf, k_anc))

            x_np = np.concatenate([q[0] for q in parts], axis=0)
            pi_np = np.concatenate([q[1] for q in parts], axis=0)
            wdl_np = np.concatenate([q[2] for q in parts], axis=0)
            m_np = np.concatenate([q[3] for q in parts], axis=0)
            stv_np = np.concatenate([q[4] for q in parts], axis=0)
            sts_np = np.concatenate([q[5] for q in parts], axis=0)
            opp_np = np.concatenate([q[6] for q in parts], axis=0)
            fate_np = np.concatenate([q[7] for q in parts], axis=0)

            x_t = torch.from_numpy(x_np).to(device, non_blocking=True)
            pi_t = torch.from_numpy(pi_np).to(device, non_blocking=True)
            wdl_t = torch.from_numpy(wdl_np).to(device, non_blocking=True)
            m_t = torch.from_numpy(m_np).to(device, non_blocking=True)
            stv_t = torch.from_numpy(stv_np).to(device, non_blocking=True)
            sts_t = torch.from_numpy(sts_np).to(device, non_blocking=True)
            opp_t = torch.from_numpy(opp_np).to(device, non_blocking=True)
            fate_t = torch.from_numpy(fate_np).long().to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                out = model(x_t, return_aux=True)
                logp = F.log_softmax(out["policy_logits"], dim=-1)
                l_pol = -(pi_t * logp).sum(dim=-1).mean()
                pi_soft = torch.where(pi_t > 0, pi_t.clamp_min(1e-8).pow(0.25), torch.zeros_like(pi_t))
                pi_soft = pi_soft / pi_soft.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                l_soft = -(pi_soft * F.log_softmax(out["soft_policy_logits"], dim=-1)).sum(dim=-1).mean()
                valid_opp = opp_t >= 0
                l_opp = F.cross_entropy(out["opp_policy_logits"][valid_opp], opp_t[valid_opp]) if valid_opp.any() else logp.new_zeros(())
                l_wdl = -(wdl_t * F.log_softmax(out["wdl_logits"], dim=-1)).sum(dim=-1).mean()
                l_score = F.smooth_l1_loss(out["score_diff"], m_t, beta=0.5)
                l_stv = F.mse_loss(out["st_val"].tanh(), stv_t)
                l_sts = F.smooth_l1_loss(out["st_score"], sts_t, beta=0.3)
                l_fate = F.cross_entropy(out["fate_logits"], fate_t)

                # Gentle R-NaD KL anchor toward frozen gen-start EMA policy
                with torch.no_grad():
                    ref_p = F.softmax(ref_model(x_t)["policy_logits"].float(), dim=-1)
                l_kl = -(ref_p * logp.float()).sum(dim=-1).mean() + (ref_p * ref_p.clamp_min(1e-8).log()).sum(dim=-1).mean()

                loss = (
                    1.0 * l_pol
                    + 0.4 * l_soft
                    + 0.25 * l_opp
                    + 1.0 * l_wdl
                    + 0.35 * l_score
                    + 0.30 * l_stv
                    + 0.20 * l_sts
                    + 0.25 * l_fate
                    + args.kl_anchor * l_kl
                )

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            with torch.no_grad():
                for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                    p_ema.lerp_(p_cur, 1.0 - 0.995)

            for k, v in zip(loss_acc.keys(), (l_pol, l_soft, l_opp, l_wdl, l_score, l_stv, l_fate, l_kl)):
                loss_acc[k] += float(v.detach())
            gstep += 1

        del ref_model
        ema_model.eval()

        # Save latest checkpoint every gen
        payload = dict(
            arch=arch,
            params=count_parameters(ema_model),
            model_state_dict={k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
            generation=gen,
            total_games=(gen + 1) * games_per_gen,
        )
        atomic(ckpt_out, lambda f: torch.save(payload, f))

        if (gen + 1) % 2 == 0:
            past_snapshots.append(copy.deepcopy(ema_model.state_dict()))
            if len(past_snapshots) > 6:
                past_snapshots.pop(0)

        # Periodic Tactical Probes + P128 Gate every 2 gens (and last gen)
        gate_res = None
        probe_res = None
        if (gen + 1) % 2 == 0 or gen == n_gens - 1:
            probe_res = run_probes(str(ckpt_out), device.type)
            gate_res = run_gate_eval(
                ema_model, t15_search, device,
                pairs=4 if args.smoke else 64,
                sims=8 if args.smoke else 128,
                depth=2 if args.smoke else 4,
                seed_base=198_000_001 + gen * 200_000,
            )
            g_t15 = gate_res["vs_track15"]
            g_d4 = gate_res["vs_d4"]
            esc = probe_res["long_range_hunter_escape"]
            sht = probe_res["long_range_hunter_capture"]
            fl = probe_res["open_ray_flip_risk"]
            print(
                f"  [GATE gen {gen}] vs_T15={g_t15['score']*100:.1f}% (m={g_t15['margin']:+.1f}) "
                f"| vs_d4={g_d4['score']*100:.1f}% (m={g_d4['margin']:+.1f}, blow50={g_d4['blow50']}/{g_d4['losses']}) "
                f"| esc_d4={esc['4']['mass']*100:.0f}% shoot_d4={sht['4']['mass']*100:.0f}% flip_risk={fl['risk_share_of_flips']*100:.1f}%",
                flush=True,
            )
            comb = 0.65 * g_t15["score"] + 0.35 * g_d4["score"]
            if comb > best_gate_score:
                best_gate_score = comb
                atomic(best_ckpt_out, lambda f: torch.save(payload, f))

        row = dict(
            gen=gen,
            new_games=games_per_gen,
            total_games=(gen + 1) * games_per_gen,
            gen_rows=gen_buf["n"],
            gen_pi_ent=gen_pi_ent,
            lr=round(cur_lr, 6),
            losses={k: round(v / max(1, steps_per_gen), 4) for k, v in loss_acc.items()},
            arms=arm_reports,
            gate=gate_res,
            probe_summary=None if probe_res is None else dict(
                esc_d4=probe_res["long_range_hunter_escape"]["4"]["mass"],
                esc_d5=probe_res["long_range_hunter_escape"]["5"]["mass"],
                shoot_d4=probe_res["long_range_hunter_capture"]["4"]["mass"],
                shoot_d5=probe_res["long_range_hunter_capture"]["5"]["mass"],
                flip_risk=probe_res["open_ray_flip_risk"]["risk_share_of_flips"],
            ),
            seconds=round(time.monotonic() - gen_t0, 1),
        )
        history.append(row)
        print(
            f"[gen {gen:02d}/{n_gens-1}] rows={gen_buf['n']} pi_ent={gen_pi_ent:.3f} "
            f"pol={row['losses']['pol']:.3f} wdl={row['losses']['wdl']:.3f} kl={row['losses']['kl']:.4f} ({row['seconds']:.1f}s)",
            flush=True,
        )

        report = dict(
            run_name=args.run_name,
            arch=arch,
            init_ckpt=str(init_path),
            gens_completed=gen + 1,
            total_games=(gen + 1) * games_per_gen,
            ckpt_sha256=digest(ckpt_out),
            best_ckpt_sha256=digest(best_ckpt_out) if best_ckpt_out.is_file() else None,
            history=history,
            total_seconds=round(time.monotonic() - t_all, 1),
        )
        atomic(report_out, lambda f: f.write(json.dumps(report, indent=2).encode()))

    print(f"Stage 2 completed {n_gens} gens ({n_gens * games_per_gen} games) in {time.monotonic()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
