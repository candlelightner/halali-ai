"""Track 19 Stage 1: Diverse Gumbel+Classical Data Collection, Fresh HalaliFormer Training, and Eval.

Pipeline stages (--stage collect|train|eval|all):
  1. collect: 2,048 fresh diverse games (512 vs d4, 512 vs d4-V2, 512 self P192, 512 vs PFSP-5A)
              using Gumbel AlphaZero completedQ targets + d4/d4-V2 tactical advisor candidate
              injection, recording 6/16-ply short-horizon targets, next-ply opponent replies,
              TD(lambda=0.85), tile fates, and zero-sum outcomes.
  2. train:   Train HalaliFormer (0 BatchNorm, 8x224 2D-RelPos Transformer, Lc0 src×dst policy
              head, 56-plane public+tactical input, KataGo multi-horizon/soft/opp/fate heads)
              from scratch with exact D4 augmentation and EMA shadow weights.
  3. eval:    Run Tactical Probe Suite + fresh equal-P128 paired arena vs track15_extended,
              PFSP-5A, and ExpectiAB-d4 (checking both win rate and blowout elimination).
"""
from __future__ import annotations

import argparse
import copy
import ctypes
from hashlib import sha256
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
from halali.constants import (
    ACTION_SPACE_SIZE,
    BOARD_SIZE,
    NUM_SQUARES,
    OBS_SHAPE,
    PLAYER_BLUE,
    PLAYER_BROWN,
    SYM_DIR_PERM,
    decode_action,
)
from halali.engine import (
    _spatial_transform_2d,
    create_random_hidden_board,
    transform_action,
    transform_obs_policy,
)
from halali.fast_engine import CHalaliState, FastHalaliEngine
from models.networks import build_model, count_parameters
from models.track17 import augment, features
from scripts.collect_track15 import BucketedReplay
from scripts.eval_track8_matched import BOOTSTRAPS, BOOTSTRAP_SEED, SAFETY_LIMIT, board_values, bootstrap, load_model, record_match
from scripts.eval_track13 import Player
from scripts.eval_track16 import Classical
from scripts.online_track18_v2 import (
    build_fate_grid,
    init_tile_tracker,
    td_returns,
    transform_fate_batch,
    update_tile_tracker,
)
from scripts.probe_track19 import run_probes
from scripts.run_track9_distill import atomic, digest, restore_state

PARENT = ROOT / "checkpoints/track15_extended.pt"
PFSP5A = ROOT / "checkpoints/pfsp_league_s5a.pt"


def pack_state(env: FastHalaliEngine) -> np.ndarray:
    belief = env.to_belief_state()
    buf = ctypes.string_at(belief._ptr, ctypes.sizeof(CHalaliState))
    return np.frombuffer(buf, dtype=np.uint8).copy()


def _short_horizon_targets(
    root_vals: List[float],
    score_diffs_mover: List[float],
    terminal_blue: float,
    final_margin_blue: float,
    start_player: int,
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exponentially discounted short-horizon future value & score-diff delta from mover view."""
    n = len(root_vals)
    lam = math.exp(-1.0 / float(horizon))
    v_blue = np.empty(n, dtype=np.float64)
    s_blue = np.empty(n, dtype=np.float64)
    for t in range(n):
        sign = 1.0 if ((start_player + t) % 2 == PLAYER_BLUE) else -1.0
        v_blue[t] = sign * root_vals[t]
        s_blue[t] = sign * score_diffs_mover[t]

    # Backward exponential average toward terminal
    ema_v = np.empty(n, dtype=np.float64)
    ema_s = np.empty(n, dtype=np.float64)
    cur_v = float(terminal_blue)
    cur_s = float(final_margin_blue)
    for t in range(n - 1, -1, -1):
        cur_v = (1.0 - lam) * v_blue[t] + lam * cur_v
        cur_s = (1.0 - lam) * s_blue[t] + lam * cur_s
        ema_v[t] = cur_v
        ema_s[t] = cur_s

    out_v = np.empty(n, dtype=np.float32)
    out_ds = np.empty(n, dtype=np.float32)
    for t in range(n):
        sign = 1.0 if ((start_player + t) % 2 == PLAYER_BLUE) else -1.0
        out_v[t] = float(sign * ema_v[t])
        out_ds[t] = float((sign * ema_s[t] - score_diffs_mover[t]) / 30.0)
    return out_v, out_ds


def _finalize_game_rows(
    traj: List[dict],
    env: FastHalaliEngine,
    tf_blue: np.ndarray,
    game_id: int,
    arm_id: int,
    max_rows_per_game: int,
    rng: np.random.Generator,
) -> List[dict]:
    if not traj:
        return []
    n = len(traj)
    # Natural termination or >max_plies adjudication
    if env.done:
        winner = int(env.winner)
    else:
        b_s, r_s = int(env.scores[PLAYER_BLUE]), int(env.scores[PLAYER_BROWN])
        winner = 1 if b_s > r_s else (-1 if r_s > b_s else 0)
    term_blue = float(winner)
    final_margin_blue = float(int(env.scores[PLAYER_BLUE]) - int(env.scores[PLAYER_BROWN]))

    roots = [r["root_v"] for r in traj]
    sdiffs = [r["cur_diff"] for r in traj]
    start_p = traj[0]["player"]
    td85 = td_returns(roots, term_blue, lam=0.85, start_player=start_p)
    st_v6, st_s6 = _short_horizon_targets(roots, sdiffs, term_blue, final_margin_blue, start_p, horizon=6)
    st_v16, st_s16 = _short_horizon_targets(roots, sdiffs, term_blue, final_margin_blue, start_p, horizon=16)

    keep_indices = [t for t, r in enumerate(traj) if r["record"]]
    if len(keep_indices) > max_rows_per_game:
        crit = [t for t in keep_indices if traj[t].get("critical", False)]
        rest = [t for t in keep_indices if not traj[t].get("critical", False)]
        if len(crit) >= max_rows_per_game:
            keep_indices = sorted(crit[-max_rows_per_game:])
        else:
            need = max_rows_per_game - len(crit)
            picked_rest = rng.choice(rest, size=min(need, len(rest)), replace=False).tolist()
            keep_indices = sorted(crit + picked_rest)

    rows = []
    for t in keep_indices:
        r = traj[t]
        p = r["player"]
        sign = 1.0 if p == PLAYER_BLUE else -1.0
        tv = sign * term_blue
        wdl_cls = 2 if tv > 0.5 else (0 if tv < -0.5 else 1)
        opp_act = int(traj[t + 1]["played_action"]) if (t + 1 < n) else -1
        rows.append(dict(
            state=r["state"],
            pol_actions=r["pol_actions"],
            pol_probs=r["pol_probs"],
            root_v=np.float32(r["root_v"]),
            td_v=np.float32(td85[t]),
            term_v=np.float32(tv),
            wdl_cls=np.int8(wdl_cls),
            final_margin=np.int16(round(sign * final_margin_blue)),
            st_val=np.array([st_v6[t], st_v16[t]], dtype=np.float32),
            st_score=np.array([st_s6[t], st_s16[t]], dtype=np.float32),
            opp_action=np.int16(opp_act),
            fate=build_fate_grid(r["tb_snap"], tf_blue, p),
            game_id=np.int32(game_id),
            arm_id=np.int8(arm_id),
        ))
    return rows


def collect_arm(
    arm_name: str,
    arm_id: int,
    num_games: int,
    seed_base: int,
    teacher_search: FastBatchedChanceMCTS,
    opp_kind: str,
    opp_obj,
    sims_teacher: int,
    sims_opp: int,
    advisor_d4: Optional[ExpectiAlphaBetaAgent],
    batch_games: int,
    max_plies: int,
    max_rows_per_game: int,
    rand_open_prob: float,
    game_id_offset: int,
) -> Tuple[List[dict], dict]:
    """Play `num_games` in rolling parallel queue and return labeled rows + arm stats."""
    t0 = time.monotonic()
    rng = np.random.default_rng(seed_base * 7 + 19)
    next_g = 0
    active: List[dict] = []
    all_rows: List[dict] = []
    wins, draws, losses, plies_list = 0, 0, 0, []
    advisor_used = 0
    advisor_top1 = 0

    def spawn():
        nonlocal next_g
        while len(active) < batch_games and next_g < num_games:
            g_idx = next_g
            next_g += 1
            b_seed = seed_base + (g_idx // 2)
            hb = create_random_hidden_board(np.random.default_rng(b_seed))
            env = FastHalaliEngine(hidden_board=hb)
            tb, tf = init_tile_tracker()
            teacher_side = PLAYER_BLUE if (g_idx % 2 == 0) else PLAYER_BROWN
            # Optional random opening moves for diversity (2..6 plies)
            if rand_open_prob > 0 and rng.random() < rand_open_prob:
                n_rand = int(rng.integers(2, 7))
                for _ in range(n_rand):
                    if env.done:
                        break
                    a = int(rng.choice(env.get_legal_actions()))
                    update_tile_tracker(tb, tf, a, int(env.current_player))
                    env.step(a)
            active.append(dict(
                g_id=game_id_offset + g_idx,
                b_seed=b_seed,
                env=env,
                tb=tb,
                tf=tf,
                teacher_side=teacher_side,
                traj=[],
            ))

    spawn()
    while active:
        t_items, opp_items = [], []
        for item in active:
            env = item["env"]
            if opp_kind == "self" or env.current_player == item["teacher_side"]:
                t_items.append(item)
            else:
                opp_items.append(item)

        actions: Dict[int, Tuple[int, Optional[np.ndarray], float, bool]] = {}

        if t_items:
            beliefs = [it["env"].to_belief_state() for it in t_items]
            extra_cands = None
            if advisor_d4 is not None:
                extra_cands = advisor_d4.select_batch(beliefs, rng)
            chosen, pols, rvals = teacher_search.search_gumbel_batch(
                beliefs, num_sims=sims_teacher, rng=rng, add_gumbel=True, extra_candidates=extra_cands
            )
            for idx, it in enumerate(t_items):
                a = int(chosen[idx])
                pol = pols[idx]
                if extra_cands is not None:
                    advisor_used += 1
                    if int(np.argmax(pol)) == int(extra_cands[idx]):
                        advisor_top1 += 1
                actions[id(it)] = (a, pol, float(rvals[idx]), True)

        if opp_items:
            beliefs = [it["env"].to_belief_state() for it in opp_items]
            if opp_kind == "classical":
                acts = opp_obj.select_batch(beliefs, rng)
                # Cheap raw teacher val for TD continuity on opponent plies
                obs_o = np.stack([b.encode_obs() for b in beliefs], axis=0)
                _, rvals_o = teacher_search._eval_array(obs_o)
                for it, a, rv in zip(opp_items, acts, rvals_o):
                    actions[id(it)] = (int(a), None, float(rv), False)
            elif opp_kind == "pfsp":
                pols_o, rvals_o = opp_obj.search_puct_batch(beliefs, num_sims=sims_opp, rng=rng, add_noise=False)
                for it, b, pol, rv in zip(opp_items, beliefs, pols_o, rvals_o):
                    leg = b.get_legal_actions()
                    a = int(leg[int(np.argmax(pol[leg]))])
                    actions[id(it)] = (a, None, float(rv), False)

        still_active = []
        for it in active:
            env = it["env"]
            act, pol, rv, rec = actions[id(it)]
            p = int(env.current_player)
            cur_diff = float(int(env.scores[p]) - int(env.scores[1 - p]))
            entry = dict(
                player=p,
                played_action=act,
                root_v=rv,
                cur_diff=cur_diff,
                record=rec,
                critical=(env.face_down_count <= 3 or env.blue_own_count <= 1 or env.brown_own_count <= 1),
            )
            if rec and pol is not None:
                nz = np.flatnonzero(pol > 1e-4)
                if len(nz) == 0:
                    nz = np.array([act], dtype=np.int32)
                    pr = np.array([1.0], dtype=np.float32)
                else:
                    pr = pol[nz].astype(np.float32)
                    pr /= pr.sum()
                entry["state"] = pack_state(env)
                entry["pol_actions"] = nz.astype(np.uint16)
                entry["pol_probs"] = pr.astype(np.float16)
                entry["tb_snap"] = it["tb"].copy()
            it["traj"].append(entry)

            update_tile_tracker(it["tb"], it["tf"], act, p)
            env.step(act)

            if env.done or env.ply_count >= max_plies:
                if env.done:
                    w = int(env.winner)
                else:
                    b_s, r_s = int(env.scores[PLAYER_BLUE]), int(env.scores[PLAYER_BROWN])
                    w = 1 if b_s > r_s else (-1 if r_s > b_s else 0)
                t_sign = 1 if it["teacher_side"] == PLAYER_BLUE else -1
                res = w * t_sign
                if res > 0:
                    wins += 1
                elif res < 0:
                    losses += 1
                else:
                    draws += 1
                plies_list.append(int(env.ply_count))
                all_rows.extend(_finalize_game_rows(
                    it["traj"], env, it["tf"], it["g_id"], arm_id, max_rows_per_game, rng
                ))
                done_g = wins + draws + losses
                if done_g % 64 == 0 or done_g == num_games:
                    print(
                        f"  [collect:{arm_name}] {done_g}/{num_games} games "
                        f"WR={(wins + 0.5 * draws) / done_g * 100:.1f}% rows={len(all_rows)} ({time.monotonic() - t0:.1f}s)",
                        flush=True,
                    )
            else:
                still_active.append(it)
        active = still_active
        spawn()

    secs = time.monotonic() - t0
    stats = dict(
        arm=arm_name,
        games=num_games,
        rows=len(all_rows),
        teacher_wr=round((wins + 0.5 * draws) / max(1, num_games), 4),
        wins=wins,
        draws=draws,
        losses=losses,
        mean_plies=round(float(np.mean(plies_list)), 1) if plies_list else 0.0,
        max_plies=int(max(plies_list)) if plies_list else 0,
        advisor_top1_rate=round(advisor_top1 / max(1, advisor_used), 4) if advisor_used else None,
        seconds=round(secs, 1),
    )
    print(
        f"[collect:{arm_name}] games={num_games} rows={len(all_rows)} "
        f"WR={stats['teacher_wr']*100:.1f}% (W={wins} D={draws} L={losses}) "
        f"mean_plies={stats['mean_plies']:.1f} adv_top1={stats['advisor_top1_rate']} ({secs:.1f}s)",
        flush=True,
    )
    return all_rows, stats


def run_collect(smoke: bool, data_path: Path, report_path: Path) -> dict:
    assert load_fast_mcts_lib().mcts_chance_mode() == 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher_model = load_model(PARENT, device)
    pfsp_model = load_model(PFSP5A, device)

    teacher_search = FastBatchedChanceMCTS(
        teacher_model, device, fpu_reduction=0.15, score_weight=0.12, gumbel_m=16, gumbel_c_visit=50.0, gumbel_c_scale=1.0
    )
    pfsp_search = FastBatchedChanceMCTS(pfsp_model, device, fpu_reduction=0.15, score_weight=0.08)
    if device.type == "cuda":
        teacher_search.puct_evaluator = BucketedReplay(teacher_model, device, teacher_search.score_weight)
        pfsp_search.puct_evaluator = BucketedReplay(pfsp_model, device, pfsp_search.score_weight)

    d4_v0 = ExpectiAlphaBetaAgent(depth=2 if smoke else 4, eval_mode=0)
    d4_v1 = ExpectiAlphaBetaAgent(depth=2 if smoke else 4, eval_mode=1)

    n_per_arm = 8 if smoke else 512
    sims_std = 16 if smoke else 128
    sims_self = 24 if smoke else 192
    batch_g = 8 if smoke else 128
    max_plies = 120 if smoke else 450
    max_rows = 40 if smoke else 150

    arms_cfg = [
        ("d4", 0, 190_000_001, "classical", d4_v0, sims_std, 0, d4_v0),
        ("d4v2", 1, 191_000_001, "classical", d4_v1, sims_std, 0, d4_v1),
        ("self", 2, 192_000_001, "self", None, sims_self, 0, None),
        ("pfsp", 3, 193_000_001, "pfsp", pfsp_search, sims_std, sims_std, None),
    ]

    all_rows: List[dict] = []
    arm_stats: List[dict] = []
    gid_off = 0
    t_all = time.monotonic()
    for name, aid, sbase, okind, oobj, st, so, adv in arms_cfg:
        rows, st_d = collect_arm(
            name, aid, n_per_arm, sbase, teacher_search, okind, oobj, st, so, adv,
            batch_g, max_plies, max_rows, rand_open_prob=0.15, game_id_offset=gid_off,
        )
        all_rows.extend(rows)
        arm_stats.append(st_d)
        gid_off += n_per_arm

    # Pack into compact flat arrays
    n = len(all_rows)
    states = np.stack([r["state"] for r in all_rows], axis=0)
    widths = np.array([len(r["pol_actions"]) for r in all_rows], dtype=np.uint16)
    actions = np.concatenate([r["pol_actions"] for r in all_rows], axis=0)
    probs = np.concatenate([r["pol_probs"] for r in all_rows], axis=0)
    root_v = np.array([r["root_v"] for r in all_rows], dtype=np.float32)
    td_v = np.array([r["td_v"] for r in all_rows], dtype=np.float32)
    term_v = np.array([r["term_v"] for r in all_rows], dtype=np.float32)
    wdl_cls = np.array([r["wdl_cls"] for r in all_rows], dtype=np.int8)
    final_margin = np.array([r["final_margin"] for r in all_rows], dtype=np.int16)
    st_val = np.stack([r["st_val"] for r in all_rows], axis=0)
    st_score = np.stack([r["st_score"] for r in all_rows], axis=0)
    opp_action = np.array([r["opp_action"] for r in all_rows], dtype=np.int16)
    fate = np.stack([r["fate"] for r in all_rows], axis=0)
    game_id = np.array([r["game_id"] for r in all_rows], dtype=np.int32)
    arm_id = np.array([r["arm_id"] for r in all_rows], dtype=np.int8)

    meta = dict(
        version=1,
        smoke=smoke,
        total_games=gid_off,
        total_rows=n,
        arms=arm_stats,
        seconds=round(time.monotonic() - t_all, 1),
    )
    data_path.parent.mkdir(parents=True, exist_ok=True)
    atomic(data_path, lambda f: np.savez_compressed(
        f,
        meta=json.dumps(meta),
        states=states,
        widths=widths,
        actions=actions,
        probs=probs,
        root_v=root_v,
        td_v=td_v,
        term_v=term_v,
        wdl_cls=wdl_cls,
        final_margin=final_margin,
        st_val=st_val,
        st_score=st_score,
        opp_action=opp_action,
        fate=fate,
        game_id=game_id,
        arm_id=arm_id,
    ))
    meta["data_sha256"] = digest(data_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    atomic(report_path, lambda f: f.write(json.dumps(meta, indent=2).encode()))
    print(f"Saved {n} diverse rows ({gid_off} games) to {data_path} sha256={meta['data_sha256'][:12]}", flush=True)
    return meta


def _apply_d4_batch_gpu(
    obs46: np.ndarray,
    pi: np.ndarray,
    opp_act: np.ndarray,
    fate: np.ndarray,
    syms: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact joint D4 symmetry augmentation for (obs36+tact10, policy, opp_action, fate)."""
    b = len(syms)
    out_obs = np.empty_like(obs46)
    out_pi = np.empty_like(pi)
    out_opp = np.full(b, -1, dtype=np.int64)
    for sym in range(8):
        idx = np.flatnonzero(syms == sym)
        if len(idx) == 0:
            continue
        if sym == 0:
            out_obs[idx] = obs46[idx]
            out_pi[idx] = pi[idx]
            out_opp[idx] = opp_act[idx]
            continue
        # Spatial transform all 46 planes at once (raw 36 + tact 10)
        tr = _spatial_transform_2d(obs46[idx], sym)
        perm = SYM_DIR_PERM[sym]
        hunters = tr[:, 5:9].copy()
        for old_d in range(4):
            tr[:, 5 + perm[old_d]] = hunters[:, old_d]
        out_obs[idx] = tr

        # Transform policy (N, 29, 7, 7)
        p3 = pi[idx].reshape(-1, 29, 7, 7)
        p_sp = _spatial_transform_2d(p3, sym)
        p_new = np.empty_like(p_sp)
        p_new[:, 0] = p_sp[:, 0]
        for old_d in range(4):
            ns = 1 + perm[old_d] * 7
            os_ = 1 + old_d * 7
            p_new[:, ns : ns + 7] = p_sp[:, os_ : os_ + 7]
        out_pi[idx] = p_new.reshape(-1, ACTION_SPACE_SIZE)

        for j in idx:
            oa = int(opp_act[j])
            out_opp[j] = transform_action(oa, sym) if oa >= 0 else -1

    out_fate = transform_fate_batch(fate, syms)
    return out_obs, out_pi, out_opp, out_fate


def run_train(
    smoke: bool,
    arch: str,
    data_path: Path,
    ckpt_path: Path,
    report_path: Path,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
) -> dict:
    t0 = time.monotonic()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading dataset {data_path}...", flush=True)
    with np.load(data_path, allow_pickle=False) as d:
        states_raw = d["states"]
        widths = d["widths"]
        actions_flat = d["actions"]
        probs_flat = d["probs"]
        root_v = d["root_v"].astype(np.float32)
        td_v = d["td_v"].astype(np.float32)
        term_v = d["term_v"].astype(np.float32)
        wdl_cls = d["wdl_cls"].astype(np.int64)
        final_margin = d["final_margin"].astype(np.float32) / 30.0
        st_val = d["st_val"].astype(np.float32)
        st_score = d["st_score"].astype(np.float32)
        opp_action = d["opp_action"].astype(np.int64)
        fate = d["fate"].astype(np.uint8)
        game_id = d["game_id"].astype(np.int32)

    n = len(states_raw)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(widths, out=offsets[1:])

    # Decode obs36 + compute exact C++ tactical 10 planes once into RAM
    print(f"Decoding {n} states + C++ OpenMP tactical features...", flush=True)
    obs36 = np.empty((n, *OBS_SHAPE), dtype=np.float32)
    for i in range(n):
        obs36[i] = restore_state(states_raw[i]).encode_obs()
    tact10 = features(obs36, mode=3)  # (N, 10, 7, 7)
    obs46 = np.concatenate((obs36, tact10), axis=1).astype(np.float16)
    del obs36, tact10, states_raw
    print(f"Decoded {n} rows into float16 RAM ({obs46.nbytes / 1e6:.1f} MB) in {time.monotonic()-t0:.1f}s", flush=True)

    # Game-level 95% train / 5% val split (never split positions from the same game!)
    val_mask = (game_id % 20 == 0)
    if not val_mask.any():
        val_mask[0] = True
    train_idx = np.flatnonzero(~val_mask)
    val_idx = np.flatnonzero(val_mask)
    print(f"Split: train={len(train_idx)} rows, val={len(val_idx)} rows", flush=True)

    model = build_model(arch).to(device)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    params = count_parameters(model)
    print(f"Built {arch} ({params:,} params, 0 BatchNorm) on {device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.95))
    n_epochs = 2 if smoke else epochs
    steps_per_epoch = max(1, len(train_idx) // batch_size)
    total_steps = n_epochs * steps_per_epoch
    warmup_steps = min(500, max(10, total_steps // 15))
    min_lr = lr * 0.04
    ema_decay = 0.995
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    def set_lr(step: int) -> float:
        if step < warmup_steps:
            cur = lr * (step + 1) / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            cur = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur
        return cur

    def build_dense_pi(idxs: np.ndarray) -> np.ndarray:
        pi = np.zeros((len(idxs), ACTION_SPACE_SIZE), dtype=np.float32)
        for j, i in enumerate(idxs):
            s, e = offsets[i], offsets[i + 1]
            pi[j, actions_flat[s:e]] = probs_flat[s:e].astype(np.float32)
        return pi

    def compute_loss(out, pi_t, wdl_soft_t, margin_t, st_v_t, st_s_t, opp_t, fate_t):
        # 1. Policy KL (Gumbel completedQ)
        logp = F.log_softmax(out["policy_logits"], dim=-1)
        l_pol = -(pi_t * logp).sum(dim=-1).mean()
        # 2. KataGo Soft Policy (T=4)
        pi_soft = torch.where(pi_t > 0, pi_t.clamp_min(1e-8).pow(0.25), torch.zeros_like(pi_t))
        pi_soft = pi_soft / pi_soft.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        l_soft = -(pi_soft * F.log_softmax(out["soft_policy_logits"], dim=-1)).sum(dim=-1).mean()
        # 3. Opponent Reply Policy CE (masked where opp_t >= 0)
        valid_opp = opp_t >= 0
        if valid_opp.any():
            l_opp = F.cross_entropy(out["opp_policy_logits"][valid_opp], opp_t[valid_opp])
        else:
            l_opp = out["policy_logits"].new_zeros(())
        # 4. Zero-sum WDL CE (50% terminal + 50% TD(0.85) soft WDL)
        l_wdl = -(wdl_soft_t * F.log_softmax(out["wdl_logits"], dim=-1)).sum(dim=-1).mean()
        # 5. Final score margin Huber
        l_score = F.smooth_l1_loss(out["score_diff"], margin_t, beta=0.5)
        # 6. KataGo short-horizon 6-ply & 16-ply value + score delta
        l_stv = F.mse_loss(out["st_val"].tanh(), st_v_t)
        l_sts = F.smooth_l1_loss(out["st_score"], st_s_t, beta=0.3)
        # 7. 49x4 Tile Fate CE
        l_fate = F.cross_entropy(out["fate_logits"], fate_t)

        total = (
            1.0 * l_pol
            + 0.4 * l_soft
            + 0.25 * l_opp
            + 1.0 * l_wdl
            + 0.35 * l_score
            + 0.30 * l_stv
            + 0.20 * l_sts
            + 0.25 * l_fate
        )
        return total, dict(
            pol=float(l_pol), soft=float(l_soft), opp=float(l_opp),
            wdl=float(l_wdl), score=float(l_score), stv=float(l_stv), fate=float(l_fate),
        )

    def make_wdl_soft(idxs: np.ndarray) -> np.ndarray:
        # 50% true zero-sum terminal WDL + 50% TD(0.85) continuous win/loss target
        b = len(idxs)
        w_term = np.zeros((b, 3), dtype=np.float32)
        w_term[np.arange(b), wdl_cls[idxs]] = 1.0
        tv = np.clip(td_v[idxs], -1.0, 1.0)
        w_td = np.zeros((b, 3), dtype=np.float32)
        w_td[:, 2] = 0.5 * (1.0 + tv)
        w_td[:, 0] = 0.5 * (1.0 - tv)
        return 0.5 * w_term + 0.5 * w_td

    @torch.no_grad()
    def eval_val(net) -> dict:
        net.eval()
        pol_ce, brier, mae, top1_ag, n_tot = 0.0, 0.0, 0.0, 0.0, 0
        for s in range(0, len(val_idx), batch_size):
            bi = val_idx[s : s + batch_size]
            x = torch.from_numpy(obs46[bi].astype(np.float32)).to(device)
            pi_np = build_dense_pi(bi)
            pi_t = torch.from_numpy(pi_np).to(device)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                out = net(x)
            lp = F.log_softmax(out["policy_logits"].float(), dim=-1)
            pol_ce += float(-(pi_t * lp).sum(dim=-1).sum())
            val_p = out["value"].float().cpu().numpy()
            brier += float(0.25 * np.sum((val_p - term_v[bi]) ** 2))
            mae += float(np.sum(np.abs(out["score_diff"].float().cpu().numpy() - final_margin[bi]) * 30.0))
            # Masked top1 agreement over nonzero target actions
            pred_log = out["policy_logits"].float().cpu().numpy()
            for j in range(len(bi)):
                nz = np.flatnonzero(pi_np[j] > 0)
                if len(nz) > 0:
                    top1_ag += float(nz[int(np.argmax(pred_log[j, nz]))] == int(np.argmax(pi_np[j])))
            n_tot += len(bi)
        return dict(
            val_pol_ce=round(pol_ce / n_tot, 4),
            val_brier=round(brier / n_tot, 4),
            val_mae=round(mae / n_tot, 2),
            val_top1=round(top1_ag / n_tot, 4),
        )

    rng = np.random.default_rng(seed + 1)
    history = []
    best_ce = 999.0
    best_state = None
    gstep = 0

    for ep in range(1, n_epochs + 1):
        ep_t0 = time.monotonic()
        model.train()
        perm = rng.permutation(train_idx)
        acc = {k: 0.0 for k in ("pol", "soft", "opp", "wdl", "score", "stv", "fate")}
        nb = 0
        for s in range(0, len(perm) - batch_size + 1, batch_size):
            bi = perm[s : s + batch_size]
            cur_lr = set_lr(gstep)
            syms = rng.integers(0, 8, size=len(bi))
            pi_np = build_dense_pi(bi)
            x_np, pi_np, opp_np, fate_np = _apply_d4_batch_gpu(
                obs46[bi].astype(np.float32), pi_np, opp_action[bi], fate[bi], syms
            )
            wdl_np = make_wdl_soft(bi)

            x_t = torch.from_numpy(x_np).to(device, non_blocking=True)
            pi_t = torch.from_numpy(pi_np).to(device, non_blocking=True)
            wdl_t = torch.from_numpy(wdl_np).to(device, non_blocking=True)
            m_t = torch.from_numpy(final_margin[bi]).to(device, non_blocking=True)
            stv_t = torch.from_numpy(st_val[bi]).to(device, non_blocking=True)
            sts_t = torch.from_numpy(st_score[bi]).to(device, non_blocking=True)
            opp_t = torch.from_numpy(opp_np).to(device, non_blocking=True)
            fate_t = torch.from_numpy(fate_np).long().to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                out = model(x_t, return_aux=True)
                loss, parts = compute_loss(out, pi_t, wdl_t, m_t, stv_t, sts_t, opp_t, fate_t)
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

            # EMA update
            with torch.no_grad():
                d_ema = min(ema_decay, (1.0 + gstep) / (10.0 + gstep))
                for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                    p_ema.lerp_(p_cur, 1.0 - d_ema)

            for k, v in parts.items():
                acc[k] += v
            nb += 1
            gstep += 1

        val_m = eval_val(ema_model)
        row = dict(
            epoch=ep,
            steps=gstep,
            lr=round(cur_lr, 6),
            train={k: round(v / max(1, nb), 4) for k, v in acc.items()},
            val=val_m,
            seconds=round(time.monotonic() - ep_t0, 1),
        )
        history.append(row)
        print(
            f"[train ep {ep:02d}/{n_epochs}] lr={cur_lr:.2e} "
            f"tr_pol={row['train']['pol']:.4f} tr_wdl={row['train']['wdl']:.4f} tr_opp={row['train']['opp']:.4f} "
            f"| val_ce={val_m['val_pol_ce']:.4f} val_top1={val_m['val_top1']*100:.1f}% "
            f"val_brier={val_m['val_brier']:.4f} val_mae={val_m['val_mae']:.2f} ({row['seconds']:.1f}s)",
            flush=True,
        )
        if val_m["val_pol_ce"] < best_ce:
            best_ce = val_m["val_pol_ce"]
            best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        arch=arch,
        params=params,
        model_state_dict=best_state,
        best_val_pol_ce=best_ce,
        seed=seed,
        data_sha256=digest(data_path),
    )
    atomic(ckpt_path, lambda f: torch.save(payload, f))
    summary = dict(
        arch=arch,
        params=params,
        epochs=n_epochs,
        steps=gstep,
        train_rows=len(train_idx),
        val_rows=len(val_idx),
        best_val_pol_ce=best_ce,
        ckpt_sha256=digest(ckpt_path),
        history=history,
        total_seconds=round(time.monotonic() - t0, 1),
    )
    atomic(report_path, lambda f: f.write(json.dumps(summary, indent=2).encode()))
    print(f"Saved EMA checkpoint {ckpt_path} sha256={summary['ckpt_sha256'][:12]} best_val_ce={best_ce:.4f}", flush=True)
    return summary


def run_eval(smoke: bool, ckpt_path: Path, report_path: Path) -> dict:
    assert load_fast_mcts_lib().mcts_chance_mode() == 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Tactical Probe Suite side-by-side
    probes = dict(
        candidate=run_probes(str(ckpt_path), device.type),
        incumbent=run_probes(str(PARENT), device.type),
    )
    for label in ("incumbent", "candidate"):
        pr = probes[label]
        esc = pr["long_range_hunter_escape"]
        fl = pr["open_ray_flip_risk"]
        print(
            f"[probe:{label}] esc(d4/d5/d6)="
            f"{esc['4']['mass']*100:.1f}%/{esc['5']['mass']*100:.1f}%/{esc.get('6', {'mass': 0})['mass']*100:.1f}% "
            f"| flip_risk={fl['risk_share_of_flips']*100:.1f}%",
            flush=True,
        )

    # 2. Equal-P128 Paired Fresh Arena vs Track 15, PFSP-5A, and depth-4
    cand_model = load_model(ckpt_path, device)
    t15_model = load_model(PARENT, device)
    pfsp_model = load_model(PFSP5A, device)

    sims = 8 if smoke else 128
    pairs = 4 if smoke else 128
    depth = 2 if smoke else 4

    cand_puct = FastBatchedChanceMCTS(cand_model, device, fpu_reduction=0.15, score_weight=0.08)
    t15_puct = FastBatchedChanceMCTS(t15_model, device, fpu_reduction=0.15, score_weight=0.08)
    pfsp_puct = FastBatchedChanceMCTS(pfsp_model, device, fpu_reduction=0.15, score_weight=0.08)
    if device.type == "cuda":
        if getattr(cand_model, "tactical_mode", 0):
            class TacticalBucketedReplay(BucketedReplay):
                def __call__(self, obs):
                    return super().__call__(augment(obs, self.reference.tactical_mode))
            cand_puct.puct_evaluator = TacticalBucketedReplay(cand_model, device, cand_puct.score_weight)
        else:
            cand_puct.puct_evaluator = BucketedReplay(cand_model, device, cand_puct.score_weight)
        t15_puct.puct_evaluator = BucketedReplay(t15_model, device, t15_puct.score_weight)
        pfsp_puct.puct_evaluator = BucketedReplay(pfsp_model, device, pfsp_puct.score_weight)

    class EvalPlayer(Player):
        def __init__(self, name, search, cfg):
            super().__init__(name, search, cfg)
            self.adaptive = False

    matchups = [
        ("hf_vs_track15_p128", "hf", "track15", cand_puct, t15_puct, 199_100_001),
        ("hf_vs_pfsp5a_p128", "hf", "pfsp5a", cand_puct, pfsp_puct, 199_200_001),
        ("hf_vs_d4_p128", "hf", "d4", cand_puct, None, 199_300_001),
    ]

    results = {}
    for mname, aname, bname, sa, sb, seed in matchups:
        cfg = dict(seed=seed, pairs=pairs, classical_depth=depth, schedule=dict(base=sims))
        pa = EvalPlayer(aname, sa, cfg)
        pb = Classical(cfg) if bname == "d4" else EvalPlayer(bname, sb, cfg)
        if bname == "d4":
            pb.name = "d4"
        t0 = time.monotonic()
        snaps = {}
        try:
            summary, games = play_batched_duplicate_match(
                pa, pb, paired_boards=pairs, seed_offset=seed, max_plies_safety=SAFETY_LIMIT, scores_at_350=snaps
            )
        finally:
            if isinstance(pb, Classical):
                pb.pool.shutdown()
        full = record_match(summary, games, snaps)
        vals = board_values(full, aname, bname, seed, pairs)
        est = bootstrap(vals)["natural"]

        # Blowout & win/loss margin split
        margins = [((g.blue_score - g.brown_score) if g.blue_name == aname else (g.brown_score - g.blue_score)) for g in games]
        outcomes = [((1.0 + g.winner) / 2.0 if g.blue_name == aname else (1.0 - g.winner) / 2.0) for g in games]
        w_m = [m for m, o in zip(margins, outcomes) if o == 1.0]
        l_m = [m for m, o in zip(margins, outcomes) if o == 0.0]
        blow30 = sum(1 for m in l_m if m <= -30)
        blow50 = sum(1 for m in l_m if m <= -50)

        results[mname] = dict(
            seed=seed,
            pairs=pairs,
            sims=sims,
            seconds=round(time.monotonic() - t0, 1),
            estimates=est,
            mean_plies=round(float(np.mean([g.plies for g in games])), 1),
            win_margin_mean=round(float(np.mean(w_m)), 2) if w_m else 0.0,
            loss_margin_mean=round(float(np.mean(l_m)), 2) if l_m else 0.0,
            losses_le_30=blow30,
            losses_le_50=blow50,
            total_losses=len(l_m),
        )
        ov = est["overall"]
        print(
            f"[eval:{mname}] {ov['score']*100:.2f}% [{ov['score_ci95'][0]*100:.2f}, {ov['score_ci95'][1]*100:.2f}] "
            f"m={ov['margin']:+.2f} | W_m={results[mname]['win_margin_mean']:+.1f} L_m={results[mname]['loss_margin_mean']:+.1f} "
            f"blow50={blow50}/{len(l_m)} plies={results[mname]['mean_plies']:.1f} ({results[mname]['seconds']:.1f}s)",
            flush=True,
        )

    out = dict(
        checkpoint=str(ckpt_path),
        ckpt_sha256=digest(ckpt_path),
        smoke=smoke,
        probes=probes,
        matches=results,
    )
    atomic(report_path, lambda f: f.write(json.dumps(out, indent=2).encode()))
    print(f"Saved Stage 1 eval report to {report_path}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("collect", "train", "eval", "all"), default="all")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--arch", default="halaliformer_med")
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=19_000_001)
    args = p.parse_args()

    tag = "smoke" if args.smoke else "s1"
    data_path = ROOT / ("logs" if args.smoke else "data") / f"track19_{tag}_data.npz"
    col_rep = ROOT / ("logs" if args.smoke else "experiments") / f"track19_{tag}_collect.json"
    ckpt_path = ROOT / ("logs" if args.smoke else "checkpoints") / f"track19_{tag}_med.pt"
    trn_rep = ROOT / ("logs" if args.smoke else "experiments") / f"track19_{tag}_train.json"
    evl_rep = ROOT / ("logs" if args.smoke else "experiments") / f"track19_{tag}_eval.json"

    if args.stage in ("collect", "all"):
        run_collect(args.smoke, data_path, col_rep)
    if args.stage in ("train", "all"):
        run_train(args.smoke, args.arch, data_path, ckpt_path, trn_rep, args.epochs, args.lr, args.batch_size, args.seed)
    if args.stage in ("eval", "all"):
        run_eval(args.smoke, ckpt_path, evl_rep)


if __name__ == "__main__":
    main()
