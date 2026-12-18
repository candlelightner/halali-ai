"""Measure the 64 vs 512 search gap before and after distillation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from agents.fast_neural_mcts import FastBatchedChanceMCTS, load_fast_mcts_lib
from agents.neural_mcts import NeuralMCTSAgent
from agents.search_agents import ExpectiAlphaBetaAgent
from eval.batched_arena import play_batched_duplicate_match
from scripts.eval_track8_matched import board_values, bootstrap, load_model, record_match
from scripts.search_replay import SearchReplay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    parent = ROOT / "checkpoints/hybrid_large_a100_best.pt"
    child = parent if args.smoke else ROOT / "checkpoints/track9_distill.pt"
    target = ROOT / ("logs/track9_eval_smoke.tmp" if args.smoke else "experiments/track9_eval.json")
    target.parent.mkdir(exist_ok=True)
    seed, pairs, verifier_pairs, small, deep, depth = (
        (8499001, 2, 2, 2, 4, 1) if args.smoke else (8400001, 80, 40, 64, 512, 4)
    )
    config = dict(seed=seed, pairs=pairs, verifier_pairs=verifier_pairs, small=small, deep=deep,
                  depth=depth, parent=sha256(parent.read_bytes()).hexdigest(),
                  student=sha256(child.read_bytes()).hexdigest())
    data = dict(config=config, matches={}, comparisons={}, complete=False)
    if target.exists() and not args.smoke:
        data = json.loads(target.read_text())
        if data["config"] != config:
            raise ValueError("Mismatched inputs on resume")

    def save():
        tmp = target.with_suffix(".partial")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
        tmp.replace(target)

    if load_fast_mcts_lib().mcts_chance_mode() != 0:
        raise ValueError("Baseline search required")
    device = torch.device("cuda")
    agents = {"verifier": ExpectiAlphaBetaAgent(depth=depth)}
    for path, labels in [(parent, [("parent", small), ("teacher", deep)]), (child, [("student", small)])]:
        model = load_model(path, device)
        replay = SearchReplay(model, device, 0.08)
        for label, budget in labels:
            a = NeuralMCTSAgent(f"{label}-P{budget}", model, device, num_sims=budget, score_weight=0.08)
            if not isinstance(a.searcher, FastBatchedChanceMCTS):
                raise RuntimeError("Fast search required")
            a.searcher.puct_evaluator = replay
            agents[label] = a

    values = {}
    plan = [("parent", "teacher"), ("student", "teacher"), ("student", "parent")]
    plan.extend((x, "verifier") for x in ("parent", "teacher", "student"))
    for left, right in plan:
        key = f"{left}_vs_{right}"
        a, b = agents[left], agents[right]
        first, count = (seed + 1000, verifier_pairs) if right == "verifier" else (seed, pairs)
        if key not in data["matches"]:
            t = time.monotonic()
            snapshots = {}
            print("Starting", key, flush=True)
            summary, games = play_batched_duplicate_match(
                a, b, paired_boards=count, seed_offset=first,
                max_plies_safety=10000, scores_at_350=snapshots)
            match = record_match(summary, games, snapshots)
            match["seconds"] = round(time.monotonic() - t, 1)
            data["matches"][key] = match
        match = data["matches"][key]
        values[key] = board_values(match, a.name, b.name, first, count)
        match["estimates"] = bootstrap(values[key])
        save()
        print(key, match["estimates"]["natural"]["overall"], flush=True)

    for x, y, opponent in [("student", "parent", "teacher"), ("student", "parent", "verifier"),
                           ("teacher", "parent", "verifier"), ("student", "teacher", "verifier")]:
        data["comparisons"][f"{x}_minus_{y}_vs_{opponent}"] = bootstrap(
            values[f"{x}_vs_{opponent}"] - values[f"{y}_vs_{opponent}"])
    data["complete"] = True
    save()


if __name__ == "__main__":
    main()
