#!/usr/bin/env python3
"""Track 8 matched evaluation. Resume by rerunning with the same checkpoints.

The three head-to-head matches share one board set. All three depth-4 matches
share another. Every board is played in both colors to natural termination.
The 350-ply result is a counterfactual adjudication of the same trajectory.
"""

import argparse
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from agents.fast_neural_mcts import load_fast_mcts_lib
from agents.neural_mcts import NeuralMCTSAgent
from agents.search_agents import ExpectiAlphaBetaAgent
from eval.arena import summarize_games
from eval.batched_arena import play_batched_duplicate_match
from models.networks import build_model
from scripts.benchmark_graphs import wrap_models


CHECKPOINTS = {
    "full": "track8_full.pt",
    "capped": "track8_capped.pt",
    "track6": "hybrid_large_a100_best.pt",
}
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 83852
SAFETY_LIMIT = 10_000


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(checkpoint["arch"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval().requires_grad_(False)


def record_match(summary, games, snapshots):
    records = []
    capped_wdl = [0, 0, 0]
    changes = 0
    for i, game in enumerate(games):
        if game.end_reason == "ply_cap":
            raise RuntimeError(f"Game {i} on board {game.board_seed} reached the safety limit")
        if (game.plies > 350) != (i in snapshots):
            raise RuntimeError(f"Inconsistent cutoff snapshot for game {i}")
        # A game already over at 350 retains its actual result, even if a
        # no-progress draw has unequal final material scores.
        winner = game.winner
        if i in snapshots:
            blue, brown = snapshots[i]
            winner = (blue > brown) - (blue < brown)
        changes += int(winner != game.winner)
        capped_wdl[1 - (winner if game.blue_name == summary.agent_a else -winner)] += 1
        records.append(dict(game=asdict(game), scores_at_350=snapshots.get(i), capped_winner=winner))

    return dict(
        summary=asdict(summary), capped_wdl=capped_wdl, capped=len(snapshots), changed=changes,
        records=records,
        # Keep tactical counts conditioned on which agent played each color.
        tactics_by_a_side={
            "blue": summarize_games([g for g in games if g.blue_name == summary.agent_a]),
            "brown": summarize_games([g for g in games if g.brown_name == summary.agent_a]),
        },
    )


def board_values(match, agent_a, agent_b, seed, pairs):
    """Align A's score and material margin by board, A's color, and scoring rule."""
    values = np.empty((pairs, 2, 2, 2), dtype=np.float64)
    if len(match["records"]) != 2 * pairs:
        raise ValueError("Incomplete paired records")
    for i, row in enumerate(match["records"]):
        game = row["game"]
        board, side = divmod(i, 2)
        names = (agent_a, agent_b) if side == 0 else (agent_b, agent_a)
        if game["board_seed"] != seed + board or (game["blue_name"], game["brown_name"]) != names:
            raise ValueError(f"Unmatched board or colors in game {i}")
        sign = 1 if side == 0 else -1
        blue, brown = game["blue_score"], game["brown_score"]
        values[board, side, 0] = ((1 + sign * game["winner"]) / 2, sign * (blue - brown))
        if row["scores_at_350"] is not None:
            blue, brown = row["scores_at_350"]
        values[board, side, 1] = ((1 + sign * row["capped_winner"]) / 2, sign * (blue - brown))
    return values


def bootstrap(values):
    """Resample whole boards. Inputs can also be matched between-model differences."""
    n = len(values)
    # Derive contrasts before resampling to retain all within-board correlations.
    sides = np.concatenate((values.mean(axis=1, keepdims=True), values), axis=1)
    metrics = np.concatenate((sides, sides[:, :, :1] - sides[:, :, 1:]), axis=2)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS)
    means = (counts @ metrics.reshape(n, -1) / n).reshape(BOOTSTRAPS, *metrics.shape[1:])
    bounds = np.quantile(means, [0.025, 0.975], axis=0)
    estimates = metrics.mean(axis=0)
    result = {}
    for j, rule in enumerate(("natural", "adjudicated_350", "natural_minus_350")):
        result[rule] = {
            side: dict(score=float(estimates[i, j, 0]), score_ci95=bounds[:, i, j, 0].tolist(),
                       margin=float(estimates[i, j, 1]), margin_ci95=bounds[:, i, j, 1].tolist())
            for i, side in enumerate(("overall", "blue", "brown"))
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true",
                        help="Use Track 6 for all slots, two boards, PUCT-4 and depth 1")
    parser.add_argument("--extended", action="store_true", help="Compare iterations 12 and 6 on new boards")
    args = parser.parse_args()
    roster = CHECKPOINTS
    target = ROOT / ("logs/track8_eval_smoke.json" if args.smoke else "experiments/track8_eval.json")
    target.parent.mkdir(exist_ok=True)
    seed = 8_399_001 if args.smoke else 8_300_001
    if args.extended:
        roster = {"extended": "track8_extended.pt", "full": CHECKPOINTS["full"],
                  "track6": CHECKPOINTS["track6"]}
        seed += 200_000
        target = target.with_name(target.name.replace("track8", "track10"))
    direct = dict(seed=seed, pairs=2 if args.smoke else 100, sims=4 if args.smoke else 128)
    verifier = dict(seed=seed + 1000, pairs=2 if args.smoke else 40, sims=4 if args.smoke else 256)
    depth = 1 if args.smoke else 4
    paths = {name: ROOT / "checkpoints" / (CHECKPOINTS["track6"] if args.smoke else filename)
             for name, filename in roster.items()}
    config = dict(
        version=1, smoke=args.smoke, direct=direct, verifier=verifier, depth=depth,
        max_plies_safety=SAFETY_LIMIT, chance_mode=os.getenv("HALALI_CHANCE_MODE", "baseline"),
        checkpoints={k: dict(file=p.name, sha256=sha256(p.read_bytes()).hexdigest()) for k, p in paths.items()},
        bootstrap=dict(unit="board", draws=BOOTSTRAPS, seed=BOOTSTRAP_SEED, method="percentile"),
        score="win=1, draw=0.5, loss=0", margin="own points minus opposing points",
    )
    data = dict(config=config, matches={}, comparisons={}, complete=False)
    if target.exists() and not args.smoke:
        data = json.loads(target.read_text())
        if data["config"] != config:
            raise ValueError(f"Cannot resume {target} with different checkpoints or settings")

    def save():
        tmp = target.with_suffix(".partial")
        tmp.write_text(json.dumps(data, allow_nan=False, indent=2))
        tmp.replace(target)

    load_fast_mcts_lib()
    device = torch.device("cuda")
    models = wrap_models({k: load_model(p, device) for k, p in paths.items()},
                         max_graphs=len(paths) * direct["pairs"])
    classical = ExpectiAlphaBetaAgent(depth=depth)

    def player(name, sims):
        return NeuralMCTSAgent(f"{name}-P{sims}", models[name], device, mode="puct", num_sims=sims)

    plan = [(a, b, direct) for a, b in combinations(paths, 2)]
    plan.extend((a, f"d{depth}", verifier) for a in paths)
    values = {}
    for name, opponent, spec in plan:
        key = f"{name}_vs_{opponent}"
        a = player(name, spec["sims"])
        b = player(opponent, spec["sims"]) if opponent in models else classical
        if key not in data["matches"]:
            print(f"Starting {key} {spec}", flush=True)
            start = time.monotonic()
            snapshots = {}
            summary, games = play_batched_duplicate_match(
                a, b, paired_boards=spec["pairs"], seed_offset=spec["seed"],
                max_plies_safety=SAFETY_LIMIT, scores_at_350=snapshots,
            )
            match = record_match(summary, games, snapshots)
            match["seconds"] = round(time.monotonic() - start, 1)
            data["matches"][key] = match
        match = data["matches"][key]
        scores = board_values(match, a.name, b.name, spec["seed"], spec["pairs"])
        if not np.isclose(scores[:, :, 0, 0].mean(), match["summary"]["a_win_rate"]):
            raise ValueError(f"Score disagrees with arena for {key}")
        values[name, opponent] = scores
        match["estimates"] = bootstrap(scores)
        save()
        print(key, match["estimates"]["natural"]["overall"], "live at 350", match["capped"],
              "outcome changes", match["changed"], "seconds", match["seconds"], flush=True)

    # Compare trials against the same opponent on identical seeds and colors.
    for opponent in ("track6", f"d{depth}"):
        labels = [a for a in paths if (a, opponent) in values]
        for a, b in combinations(labels, 2):
            key = f"{a}_minus_{b}_vs_{opponent}"
            delta = values[a, opponent] - values[b, opponent]
            data["comparisons"][key] = bootstrap(delta)
            print(key, data["comparisons"][key]["natural"]["overall"], flush=True)
    data["complete"] = True
    save()
    print(f"Saved {target}", flush=True)


if __name__ == "__main__":
    main()
