"""Collect public Track 6 P64 positions and their natural final results.

Run on Colab with python scripts/score_holdout.py. The independent board seeds
are SEED + game ID. Each row describes a live position after `ply` moves.
Margin and result use the side to move at that position, including engine
draws with a nonzero margin. A final flip coinciding with a scheduled sample
produces both stage labels. --smoke uses four separate P4 games in logs/.
"""

import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from agents.fast_neural_mcts import FastBatchedChanceMCTS, load_fast_mcts_lib
from halali.fast_engine import FastHalaliEngine
from models.networks import build_model
from scripts.search_replay import SearchReplay


SEED = 9_750_001
STAGES = (12, 13, 60, 61, 120, 121, 200, 201)


def collect(search, games, sims, seed):
    rng = np.random.default_rng(seed)
    envs = [FastHalaliEngine(seed=seed + i) for i in range(games)]
    samples = [[] for _ in envs]
    active = list(range(games))
    start = time.monotonic()
    while active:
        public = [envs[i].to_belief_state() for i in active]
        policies, _ = search.search_puct_batch(public, sims, rng, add_noise=False)
        remaining = []
        for i, policy in zip(active, policies):
            env = envs[i]
            legal = env.get_legal_actions()
            action = int(legal[np.argmax(policy[legal])])
            before = env.face_down_count
            if env.step(action):
                continue
            remaining.append(i)
            ply = env.ply_count
            if ply in STAGES:
                samples[i].append((ply, ply, env.current_player, env.encode_obs()))
            if before == 1 and env.face_down_count == 0:
                samples[i].append((ply, -1, env.current_player, env.encode_obs()))
        active = remaining
        if active and envs[active[0]].ply_count % 100 == 0:
            print(f"Ply {envs[active[0]].ply_count}, {len(active)} games still live, "
                  f"{time.monotonic() - start:.1f}s", flush=True)

    rows = []
    for i, env in enumerate(envs):
        if not env.done or not samples[i]:
            raise RuntimeError(f"Missing natural finish or positions for game {i}")
        scores = env.scores
        for ply, stage, side, obs in samples[i]:
            margin = scores[side] - scores[1 - side]
            rows.append((obs, margin, i, ply, stage, int(env.outcome(side))))
    obs, margin, game, ply, stage, result = zip(*rows)
    print(f"{games} games finished in {time.monotonic() - start:.1f}s, "
          f"longest {max(e.ply_count for e in envs)} plies", flush=True)
    return dict(obs=np.stack(obs), margin=np.asarray(margin, dtype=np.int16),
                game=np.asarray(game, dtype=np.int16), ply=np.asarray(ply, dtype=np.int16),
                stage=np.asarray(stage, dtype=np.int16), result=np.asarray(result, dtype=np.int8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--confirm", action="store_true", help="Independent calibration test boards")
    args = parser.parse_args()
    os.environ["HALALI_CHANCE_MODE"] = "baseline"
    if not torch.cuda.is_available() or load_fast_mcts_lib().mcts_chance_mode() != 0:
        raise RuntimeError("Expected the Colab GPU and baseline chance search")
    device = torch.device("cuda")
    checkpoint = torch.load(ROOT / "checkpoints/hybrid_large_a100_best.pt",
                            map_location="cpu", weights_only=False)
    model = build_model(checkpoint["arch"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval().requires_grad_(False)
    search = FastBatchedChanceMCTS(model, device)
    search.puct_evaluator = SearchReplay(model, device, search.score_weight)
    if args.confirm:
        # Keep the graph cache small enough to run alongside the arena on L4.
        parts = [collect(search, 128, 64, SEED + 10000 + offset) for offset in (0, 128)]
        parts[1]["game"] += 128
        data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        path = ROOT / "data/score_confirm.npz"
    else:
        data = collect(search, 4, 4, SEED + 1000) if args.smoke else collect(search, 256, 64, SEED)
        path = ROOT / ("logs/score_holdout_smoke.npz" if args.smoke else "data/score_holdout.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **data)
    tmp.replace(path)
    counts = {stage: int((data["stage"] == stage).sum()) for stage in (*STAGES, -1)}
    print(f"Saved {len(data['obs'])} positions to {path}, counts by stage {counts}", flush=True)


if __name__ == "__main__":
    main()
