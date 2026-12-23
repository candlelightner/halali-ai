"""Deterministic tactical & calibration probe suite for Track 19 (runs in ~2s)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from halali.constants import BOARD_SIZE, DC, DR, PLAYER_BLUE, PLAYER_BROWN, TileType, decode_action
from halali.engine import create_random_hidden_board
from halali.fast_engine import FastHalaliEngine
from models.track17 import augment
from scripts.eval_track8_matched import load_model


def _eval_batch(model: torch.nn.Module, states: List[FastHalaliEngine], device: torch.device) -> Dict[str, np.ndarray]:
    obs = np.stack([s.encode_obs() for s in states], axis=0)
    if getattr(model, "tactical_mode", 0):
        obs = augment(obs, model.tactical_mode)
    x = torch.from_numpy(obs).to(device)
    with torch.no_grad():
        out = model(x)
    return {
        "policy_logits": out["policy_logits"].float().cpu().numpy(),
        "value": out["value"].float().cpu().numpy(),
        "score_diff": out["score_diff"].float().cpu().numpy() * 30.0,
    }


def _legal_probs(logits_row: np.ndarray, legal: np.ndarray):
    ll = logits_row[legal].astype(np.float64)
    ll -= np.max(ll)
    p = np.exp(ll)
    p /= np.sum(p)
    return {int(a): float(pr) for a, pr in zip(legal, p)}, int(legal[int(np.argmax(p))])


def probe_long_range_hunter(model, device) -> dict:
    """Visible Brown Hunter aimed at Blue Bear along unobstructed ray, dist=1..6."""
    rng = np.random.default_rng(19888)
    states, meta = [], []
    for _ in range(320):
        env = FastHalaliEngine()
        st = env._state
        for sq in range(49):
            st.board[sq] = int(TileType.EMPTY)
        dist = int(rng.integers(1, 7))
        d = int(rng.integers(0, 4))
        br, bc = int(rng.integers(0, 7)), int(rng.integers(0, 7))
        hr, hc = br - DR[d] * dist, bc - DC[d] * dist
        if not (0 <= hr < 7 and 0 <= hc < 7):
            continue
        st.board[br * 7 + bc] = int(TileType.BEAR)
        st.board[hr * 7 + hc] = int(TileType.HUNTER_N) + d
        ray_set = {(hr + DR[d] * k) * 7 + (hc + DC[d] * k) for k in range(dist + 1)}
        esc = []
        for dd in range(4):
            if dd == d or dd == (d ^ 2):
                continue
            er, ec = br + DR[dd], bc + DC[dd]
            if 0 <= er < 7 and 0 <= ec < 7:
                esc.append(er * 7 + ec)
        if not esc:
            continue
        placed = 0
        for sq in rng.permutation(49):
            if sq in ray_set or sq == esc[0]:
                continue
            st.board[sq] = int(TileType.FACE_DOWN)
            placed += 1
            if placed == 8:
                break
        st.current_player = PLAYER_BLUE
        st.done = 0
        st.face_down_count = 8
        st.unrevealed_counts[:] = [0, 1, 1, 2, 1, 1, 2]
        st.blue_own_count = 1
        st.brown_own_count = 1
        st.scores[0] = 20
        st.scores[1] = 20
        st.frozen_bird_sq = -1
        st.pingpong_src[:] = [-1, -1]
        st.pingpong_dst[:] = [-1, -1]
        save_acts = []
        for a in env.get_legal_actions():
            is_f, r, c, dd, ddist = decode_action(int(a))
            if not is_f and r == br and c == bc:
                nr, nc = r + DR[dd] * ddist, c + DC[dd] * ddist
                if (nr * 7 + nc) not in ray_set or (nr == hr and nc == hc):
                    save_acts.append(int(a))
        if save_acts:
            states.append(env)
            meta.append((dist, save_acts))

    out = _eval_batch(model, states, device)
    by_dist = {}
    for dist in range(1, 7):
        idxs = [i for i, (dd, _) in enumerate(meta) if dd == dist]
        if not idxs:
            continue
        t1, mass = [], []
        for i in idxs:
            pmap, top_a = _legal_probs(out["policy_logits"][i], states[i].get_legal_actions())
            sa = meta[i][1]
            t1.append(int(top_a in sa))
            mass.append(sum(pmap.get(a, 0.0) for a in sa))
        by_dist[str(dist)] = dict(n=len(idxs), top1=round(float(np.mean(t1)), 4), mass=round(float(np.mean(mass)), 4))
    return by_dist


def probe_open_ray_flip_risk(model, device) -> dict:
    """Bear trapped by trees so Blue MUST flip: pure-downside ray flips (dist=2) vs safe diagonals."""
    rng = np.random.default_rng(19777)
    states, risk_lists, safe_lists = [], [], []
    for _ in range(60):
        env = FastHalaliEngine()
        st = env._state
        for sq in range(49):
            st.board[sq] = int(TileType.EMPTY)
        br, bc = 3, 3
        st.board[br * 7 + bc] = int(TileType.BEAR)
        # Put 4 risky face-down squares at dist=2 along open rays (0 Bear upside, pure Hunter risk!)
        # and 4 safe face-down squares at diagonals (1,1),(1,5),(5,1),(5,5)
        r_list = [1 * 7 + 3, 5 * 7 + 3, 3 * 7 + 1, 3 * 7 + 5]
        s_list = [1 * 7 + 1, 1 * 7 + 5, 5 * 7 + 1, 5 * 7 + 5]
        for sq in r_list + s_list:
            st.board[sq] = int(TileType.FACE_DOWN)
        # Put 1 distant Brown LJ at random corner so board varies slightly
        corner = int(rng.choice([0, 6, 42, 48]))
        st.board[corner] = int(TileType.LUMBERJACK)
        st.current_player = PLAYER_BLUE
        st.done = 0
        st.face_down_count = 8
        st.unrevealed_counts[:] = [0, 1, 0, 4, 1, 1, 1]
        st.blue_own_count = 1
        st.brown_own_count = 1
        st.scores[0] = int(rng.integers(15, 30))
        st.scores[1] = int(rng.integers(15, 30))
        st.frozen_bird_sq = -1
        st.pingpong_src[:] = [-1, -1]
        st.pingpong_dst[:] = [-1, -1]
        states.append(env)
        risk_lists.append(r_list)
        safe_lists.append(s_list)

    out = _eval_batch(model, states, device)
    risk_share, top_flip_risk = [], []
    for i, s in enumerate(states):
        pmap, _ = _legal_probs(out["policy_logits"][i], s.get_legal_actions())
        rp = sum(pmap.get(sq, 0.0) for sq in risk_lists[i])
        sp = sum(pmap.get(sq, 0.0) for sq in safe_lists[i])
        if rp + sp > 1e-9:
            risk_share.append(rp / (rp + sp))
        best_flip = max(risk_lists[i] + safe_lists[i], key=lambda sq: pmap.get(sq, 0.0))
        top_flip_risk.append(int(best_flip in risk_lists[i]))
    return dict(
        n=len(states),
        risk_share_of_flips=round(float(np.mean(risk_share)), 4),
        top_flip_is_risky=round(float(np.mean(top_flip_risk)), 4),
    )


def probe_free_capture(model, device) -> dict:
    """1-ply unobstructed Hunter shooting Bear (dist 1..5): does P1 take the free 10-pt Bear?"""
    rng = np.random.default_rng(19666)
    states, cap_acts, dists = [], [], []
    for _ in range(250):
        env = FastHalaliEngine()
        st = env._state
        for sq in range(49):
            st.board[sq] = int(TileType.EMPTY)
        dist = int(rng.integers(1, 6))
        d = int(rng.integers(0, 4))
        hr, hc = int(rng.integers(0, 7)), int(rng.integers(0, 7))
        br, bc = hr + DR[d] * dist, hc + DC[d] * dist
        if not (0 <= br < 7 and 0 <= bc < 7):
            continue
        st.board[hr * 7 + hc] = int(TileType.HUNTER_N) + d
        st.board[br * 7 + bc] = int(TileType.BEAR)
        ray_set = {(hr + DR[d] * k) * 7 + (hc + DC[d] * k) for k in range(dist + 1)}
        placed = 0
        for sq in rng.permutation(49):
            if sq in ray_set:
                continue
            st.board[sq] = int(TileType.FACE_DOWN)
            placed += 1
            if placed == 8:
                break
        st.current_player = PLAYER_BROWN
        st.done = 0
        st.face_down_count = 8
        st.unrevealed_counts[:] = [0, 1, 1, 2, 1, 1, 2]
        st.blue_own_count = 1
        st.brown_own_count = 1
        st.scores[0] = 20
        st.scores[1] = 20
        st.frozen_bird_sq = -1
        st.pingpong_src[:] = [-1, -1]
        st.pingpong_dst[:] = [-1, -1]
        cap = None
        for a in env.get_legal_actions():
            is_f, r, c, dd, ddist = decode_action(int(a))
            if not is_f and r == hr and c == hc and dd == d and ddist == dist:
                cap = int(a)
                break
        if cap is not None:
            states.append(env)
            cap_acts.append(cap)
            dists.append(dist)

    out = _eval_batch(model, states, device)
    by_dist = {}
    for dist in range(1, 6):
        idxs = [i for i, dd in enumerate(dists) if dd == dist]
        if not idxs:
            continue
        t1, mass = [], []
        for i in idxs:
            pmap, top_a = _legal_probs(out["policy_logits"][i], states[i].get_legal_actions())
            t1.append(int(top_a == cap_acts[i]))
            mass.append(pmap.get(cap_acts[i], 0.0))
        by_dist[str(dist)] = dict(n=len(idxs), top1=round(float(np.mean(t1)), 4), mass=round(float(np.mean(mass)), 4))
    return by_dist


def run_probes(ckpt_path: str, device_str: str = "auto") -> dict:
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else (device_str if device_str != "auto" else "cpu"))
    model = load_model(ckpt_path, device)
    model.eval()
    return dict(
        checkpoint=str(ckpt_path),
        arch=getattr(model, "arch_name", "unknown"),
        long_range_hunter_escape=probe_long_range_hunter(model, device),
        open_ray_flip_risk=probe_open_ray_flip_risk(model, device),
        long_range_hunter_capture=probe_free_capture(model, device),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", nargs="+", help="Checkpoint paths to probe")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    results = []
    for ckpt in args.checkpoints:
        res = run_probes(ckpt, args.device)
        results.append(res)
        print(f"\n=== {Path(ckpt).name} ({res['arch']}) ===")
        esc = res["long_range_hunter_escape"]
        print("  Hunter-Escape (top1/mass): " + " | ".join(f"d{k}:{v['top1']*100:4.0f}%/{v['mass']*100:4.0f}%" for k, v in esc.items()))
        cap = res["long_range_hunter_capture"]
        print("  Hunter-Shoot  (top1/mass): " + " | ".join(f"d{k}:{v['top1']*100:4.0f}%/{v['mass']*100:4.0f}%" for k, v in cap.items()))
        fl = res["open_ray_flip_risk"]
        print(f"  Open-Ray Flip Risk: risk_share={fl['risk_share_of_flips']*100:.1f}% | top_flip_risky={fl['top_flip_is_risky']*100:.1f}%")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
