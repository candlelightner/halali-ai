"""Replay Track 6 vs depth-4, recording the 350-ply decision and actual finish."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from agents.neural_mcts import NeuralMCTSAgent
from agents.search_agents import ExpectiAlphaBetaAgent
from eval.batched_arena import play_batched_duplicate_match
from scripts.benchmark_graphs import wrap_models
from scripts.run_track6_a100_large import load_frozen


def main():
    device = torch.device("cuda")
    model = wrap_models({"Track6": load_frozen("checkpoints/hybrid_large_a100_best.pt", device)[0]})["Track6"]
    path = Path("experiments/track6_cap_audit.json")
    data = json.loads(path.read_text()) if path.exists() else {}
    for sims, pairs, seed in [(256, 25, 68501), (512, 20, 68601)]:
        key = f"P{sims}"
        if key in data:
            continue
        agent = NeuralMCTSAgent("Large6M-" + key, model, device, num_sims=sims)
        snapshots = {}
        # 48 flips and at most 48 removals can reset the 100-ply no-progress clock.
        summary, games = play_batched_duplicate_match(
            agent, ExpectiAlphaBetaAgent(depth=4), paired_boards=pairs, seed_offset=seed,
            max_plies_safety=10000, scores_at_350=snapshots)
        records, capped_wdl, changes = [], [0, 0, 0], 0
        for i, g in enumerate(games):
            assert g.end_reason != "ply_cap"
            before = g.winner
            if i in snapshots:
                blue, brown = snapshots[i]
                before = (blue > brown) - (blue < brown)
                changes += int(before != g.winner)
            capped_wdl[1 - (before if g.blue_name == agent.name else -before)] += 1
            records.append(dict(game=asdict(g), scores_at_350=snapshots.get(i), capped_winner=before))
        data[key] = dict(summary=asdict(summary), capped_wdl=capped_wdl, changed=changes,
                         capped=len(snapshots), records=records)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
        tmp.replace(path)
        print(key, "at 350", capped_wdl, "capped", len(snapshots), "changed", changes,
              "final", summary.a_wins, summary.a_draws, summary.a_losses, flush=True)


if __name__ == "__main__":
    main()
