#!/usr/bin/env python3
"""Track 11 matched score-head study. Rerun to resume completed matchups.

Distribution and scalar use the very same trained network. Only distribution
replaces its scalar margin during search. Control uses an independently trained
scalar network. Direct matches share boards, as do the separate verifier matches.
"""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from agents.fast_neural_mcts import FastBatchedChanceMCTS, load_fast_mcts_lib
from agents.neural_mcts import NeuralMCTSAgent
from agents.search_agents import ExpectiAlphaBetaAgent
from eval.batched_arena import play_batched_duplicate_match
from models.networks import DistributionSearch, build_model
from scripts.eval_track8_matched import (
    BOOTSTRAPS, BOOTSTRAP_SEED, SAFETY_LIMIT, board_values, bootstrap, load_model, record_match,
)
from scripts.search_replay import SearchReplay


PLAYERS = ("distribution", "scalar", "control", "track6")
SCORE_WEIGHT = 0.08
ARCH = {"distribution": "hybrid_attn_se_large_distribution", "control": "hybrid_attn_se_large",
        "track6": "hybrid_attn_se_large"}


def checkpoint_inputs(smoke):
    paths = {k: ROOT / "checkpoints" / f"track11_{k}.pt" for k in ARCH}
    paths["track6"] = ROOT / "checkpoints/hybrid_large_a100_best.pt"
    if smoke and not paths["control"].exists():
        paths["control"] = ROOT / "checkpoints/hybrid_large_a100_best.pt"
    manifest = {}
    for key, path in paths.items():
        if smoke and key == "distribution" and not path.exists():
            manifest[key] = dict(arch=ARCH[key], initialization_seed=11011)
            continue
        if torch.load(path, map_location="meta", weights_only=False)["arch"] != ARCH[key]:
            raise ValueError(f"{path} must use {ARCH[key]}")
        manifest[key] = dict(file=path.name, arch=ARCH[key], sha256=sha256(path.read_bytes()).hexdigest())
    return paths, manifest


def make_models(paths, manifest, device):
    source = manifest["distribution"]
    if "initialization_seed" in source:
        torch.manual_seed(source["initialization_seed"])
        scalar = build_model(source["arch"]).to(device).eval().requires_grad_(False)
    else:
        scalar = load_model(paths["distribution"], device)
    return {
        "distribution": DistributionSearch(scalar).to(device).eval().requires_grad_(False),
        "scalar": scalar,
        "control": load_model(paths["control"], device),
        "track6": load_model(paths["track6"], device),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Two boards per matchup and tiny searches")
    args = parser.parse_args()
    target = ROOT / ("logs/track11_eval_smoke.json" if args.smoke else "experiments/track11_eval.json")
    target.parent.mkdir(exist_ok=True)
    seed = 8_699_001 if args.smoke else 8_600_001
    direct = dict(seed=seed, pairs=2 if args.smoke else 100, sims=2 if args.smoke else 64)
    verifier = dict(seed=seed + 1000, pairs=2 if args.smoke else 50, sims=4 if args.smoke else 128)
    depth = 1 if args.smoke else 4
    paths, manifest = checkpoint_inputs(args.smoke)
    config = dict(
        version=1, smoke=args.smoke, checkpoints=manifest, direct=direct, verifier=verifier, depth=depth,
        players={name: dict(checkpoint="distribution" if name == "scalar" else name,
                            search="distribution" if name == "distribution" else "scalar")
                 for name in PLAYERS},
        chance_mode="baseline", score_weight=SCORE_WEIGHT, max_plies_safety=SAFETY_LIMIT,
        bootstrap=dict(unit="board", draws=BOOTSTRAPS, seed=BOOTSTRAP_SEED, method="percentile"),
        score="win=1, draw=0.5, loss=0", margin="own points minus opposing points",
    )
    data = dict(config=config, matches={}, comparisons={}, complete=False)
    if target.exists() and not args.smoke:
        data = json.loads(target.read_text())
        if data["config"] != config:
            raise ValueError(f"Cannot resume {target} with different checkpoints or settings")
        if data["complete"]:
            print(f"Already complete: {target}", flush=True)
            return

    def save():
        tmp = target.with_suffix(".partial")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
        tmp.replace(target)

    if load_fast_mcts_lib().mcts_chance_mode() != 0:
        raise RuntimeError("Track 11 requires baseline chance sampling")
    device = torch.device("cuda")
    models = make_models(paths, manifest, device)
    # Share captures across search budgets, but never across the two score heads.
    replays = {name: SearchReplay(model, device, SCORE_WEIGHT) for name, model in models.items()}
    classical = ExpectiAlphaBetaAgent(depth=depth)

    def player(name, sims):
        agent = NeuralMCTSAgent(f"{name}-P{sims}", models[name], device,
                                mode="puct", num_sims=sims, score_weight=SCORE_WEIGHT)
        if not isinstance(agent.searcher, FastBatchedChanceMCTS):
            raise RuntimeError("Compiled PUCT search required")
        agent.searcher.puct_evaluator = replays[name]
        return agent

    plan = [(a, b, direct) for a, b in combinations(PLAYERS, 2)]
    plan.extend((a, f"d{depth}", verifier) for a in PLAYERS if a != "track6")
    values = {}
    for left, right, spec in plan:
        key = f"{left}_vs_{right}"
        a = player(left, spec["sims"])
        b = player(right, spec["sims"]) if right in models else classical
        if key not in data["matches"]:
            print(f"Starting {key} {spec}", flush=True)
            start = time.monotonic()
            snapshots = {}
            summary, games = play_batched_duplicate_match(
                a, b, paired_boards=spec["pairs"], seed_offset=spec["seed"],
                max_plies_safety=SAFETY_LIMIT, scores_at_350=snapshots,
            )
            result = record_match(summary, games, snapshots)
            result["seconds"] = round(time.monotonic() - start, 1)
            data["matches"][key] = result
        match = data["matches"][key]
        scores = board_values(match, a.name, b.name, spec["seed"], spec["pairs"])
        if not np.isclose(scores[:, :, 0, 0].mean(), match["summary"]["a_win_rate"]):
            raise ValueError(f"Score disagrees with arena for {key}")
        values[left, right] = scores
        match["estimates"] = bootstrap(scores)
        # Score deficits can occur on draws. Count decisive losses separately.
        score, margin = scores[:, :, 0, 0], scores[:, :, 0, 1]
        match["large_deficits"] = dict(
            a_at_least_20_behind=int((margin <= -20).sum()),
            b_at_least_20_behind=int((margin >= 20).sum()),
            a_lost_by_20_plus=int(((score == 0) & (margin <= -20)).sum()),
            b_lost_by_20_plus=int(((score == 1) & (margin >= 20)).sum()),
        )
        save()
        print(key, match["estimates"]["natural"]["overall"], "seconds", match["seconds"], flush=True)

    # Difference first, then resample whole boards to preserve color and model pairing.
    for opponent in ("control", "track6", f"d{depth}"):
        players = [name for name in PLAYERS if (name, opponent) in values]
        for x, y in combinations(players, 2):
            key = f"{x}_minus_{y}_vs_{opponent}"
            estimates = bootstrap(values[x, opponent] - values[y, opponent])
            data["comparisons"][key] = estimates
            print(key, estimates["natural"]["overall"], flush=True)
    data["complete"] = True
    save()
    print(f"Saved {target}", flush=True)


if __name__ == "__main__":
    main()
