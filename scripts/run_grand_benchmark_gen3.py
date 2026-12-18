#!/usr/bin/env python3
"""Duplicate-board Gen-3 benchmark across Tracks 1–6.

A. Bradley-Terry Elo for six classical agents and fourteen neural variants.
B. Independent verification of the top neural entrant and an equal-weight
   Gen-2 SE + Track 6 Large ensemble.
C. Batched self-play telemetry for two classical and eight neural agents.

Use --resume to reuse completed matchups and self-play batches from --output.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

if "/content/halali-ai" not in sys.path:
    sys.path.insert(0, "/content/halali-ai")
os.chdir("/content/halali-ai")

import torch

from agents.baselines import GreedyCaptureAgent, StrategicHeuristicAgent
from agents.neural_mcts import NeuralMCTSAgent
from agents.fast_neural_mcts import load_fast_mcts_lib
from agents.search_agents import ExpectiAlphaBetaAgent
from eval.arena import MatchupSummary, fit_bradley_terry_elo
from eval.batched_arena import play_batched_duplicate_match
from models.networks import EnsembleModel, build_model
from scripts.notify import send_ntfy
from scripts.run_phase6_grand_eval import _analyze_detailed_selfplay


CHECKPOINTS = {
    "Gen1-Champ": "halali_champion.pt",
    "Gen2-Champ": "champion_gen2_best.pt",
    "Hybrid-AttnSE": "hybrid_attn_se_best.pt",
    "Tabula-Rasa": "tabula_rasa_best.pt",
    "Gen3-Champ": "champion_gen3_best.pt",
    "PFSP-5A": "pfsp_league_s5a_best.pt",
    "PFSP-5B": "pfsp_league_s5b_best.pt",
    "Large-6M": "hybrid_large_a100_best.pt",
}
ENSEMBLE = ["Gen2-Champ", "Large-6M"]


def load_models(device):
    models = {}
    manifest = {}
    for label, filename in CHECKPOINTS.items():
        path = Path("checkpoints") / filename
        # A partial roster would change the Elo ladder and the ensemble.
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        arch = checkpoint["arch"]
        model = build_model(arch)
        model.load_state_dict(checkpoint["model_state_dict"])
        models[label] = model.to(device).eval().requires_grad_(False)
        manifest[label] = {
            "path": str(path),
            "arch": arch,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        print(f"[Loaded] {label:16s} <- {path} (arch={arch})", flush=True)
    return models, manifest


def make_leaderboard(names, matchups):
    elos = fit_bradley_terry_elo(names, matchups, anchor=names[0], anchor_elo=1500.0)
    agg = {n: {"wins": 0, "draws": 0, "losses": 0, "games": 0, "score_diff_sum": 0.0} for n in names}
    for m in matchups:
        agg[m.agent_a]["wins"] += m.a_wins
        agg[m.agent_a]["draws"] += m.a_draws
        agg[m.agent_a]["losses"] += m.a_losses
        agg[m.agent_a]["games"] += m.games_played
        agg[m.agent_a]["score_diff_sum"] += m.a_mean_score_diff * m.games_played

        agg[m.agent_b]["wins"] += m.a_losses
        agg[m.agent_b]["draws"] += m.a_draws
        agg[m.agent_b]["losses"] += m.a_wins
        agg[m.agent_b]["games"] += m.games_played
        agg[m.agent_b]["score_diff_sum"] -= m.a_mean_score_diff * m.games_played

    leaderboard = []
    for n in sorted(names, key=lambda x: elos[x], reverse=True):
        st = agg[n]
        g = max(1, st["games"])
        leaderboard.append(
            {
                "agent": n,
                "elo": round(elos[n], 1),
                "overall_wr": round((st["wins"] + 0.5 * st["draws"]) / g, 4),
                "wdl": [st["wins"], st["draws"], st["losses"]],
                "mean_score_diff": round(st["score_diff_sum"] / g, 2),
            }
        )

    return leaderboard


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rr-pairs", type=int, default=10, help="Paired boards per round-robin matchup")
    p.add_argument("--headline-pairs", type=int, default=25, help="Paired boards per headline or ensemble match")
    p.add_argument("--emergent-games", type=int, default=40, help="Self-play games per agent")
    p.add_argument("--seed-base", type=int, default=7_000_001)
    p.add_argument("--output", type=Path, default=Path("experiments/grand_benchmark_gen3.json"))
    p.add_argument("--resume", action="store_true", help="Continue a matching output file if present")
    p.add_argument("--cuda-graphs", action="store_true", help="Cache verified CUDA graphs for neural inference")
    args = p.parse_args()
    if min(args.rr_pairs, args.headline_pairs, args.emergent_games) < 1 or args.seed_base < 0:
        p.error("Game and pair counts must be positive and the seed base must be nonnegative")

    start = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Avoid a silent fallback to millions of Python MCTS traversals.
    load_fast_mcts_lib()
    models, manifest = load_models(device)
    if args.cuda_graphs and device.type == "cuda":
        from scripts.benchmark_graphs import wrap_models
        models = wrap_models(models)

    def puct(label, sims):
        return NeuralMCTSAgent(f"{label}-P{sims}", models[label], device, mode="puct", num_sims=sims)

    eab3 = ExpectiAlphaBetaAgent(depth=3)
    eab3_v2 = ExpectiAlphaBetaAgent(depth=3, eval_mode=1)
    eab4 = ExpectiAlphaBetaAgent(depth=4)
    contenders = [
        GreedyCaptureAgent(), StrategicHeuristicAgent(), ExpectiAlphaBetaAgent(depth=2),
        eab3, eab3_v2, eab4,
    ]
    em_agents = [eab3, eab4]
    neural_labels = {}
    for label in models:
        p64 = puct(label, 64)
        contenders.append(p64)
        em_agents.append(p64)
        neural_labels[p64.name] = label
        if label not in ("Gen1-Champ", "Tabula-Rasa"):
            p128 = puct(label, 128)
            contenders.append(p128)
            neural_labels[p128.name] = label

    names = [a.name for a in contenders]
    rr_matches = list(combinations(contenders, 2))
    config = {
        "version": 1,
        "cuda_graphs": args.cuda_graphs,
        "rr_pairs": args.rr_pairs,
        "headline_pairs": args.headline_pairs,
        "emergent_games": args.emergent_games,
        "seed_base": args.seed_base,
        "contenders": names,
        "checkpoints": manifest,
        "ensemble": ENSEMBLE,
    }
    out = {
        "config": config,
        "complete": False,
        "elapsed_s": 0.0,
        "seed_offsets": {},
        "matchups": {},
        "leaderboard": [],
        "best_neural_label": None,
        "best_neural_agent": None,
        "headline": {},
        "emergent": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and args.output.exists():
        out = json.loads(args.output.read_text())
        if out.get("config") != config:
            p.error(f"Cannot resume {args.output} with different options, agents or checkpoints")
        if out["complete"]:
            print(f"Already complete: {args.output}", flush=True)
            return
        print(f"Resuming {args.output}", flush=True)
    elapsed_before = out["elapsed_s"]

    def save():
        out["elapsed_s"] = round(elapsed_before + time.monotonic() - start, 1)
        tmp = args.output.with_name(args.output.name + ".tmp")
        with tmp.open("w") as f:
            json.dump(out, f, indent=2, allow_nan=False)
        tmp.replace(args.output)

    def run_match(section, key, a, b, pairs, seed, progress):
        results = out[section]
        if key in results:
            summary = MatchupSummary(**results[key])
            if (summary.agent_a, summary.agent_b, summary.paired_boards, out["seed_offsets"][key]) != (
                a.name, b.name, pairs, seed
            ):
                raise ValueError(f"Incompatible saved matchup: {key}")
            return summary
        t0 = time.monotonic()
        summary, _ = play_batched_duplicate_match(a, b, paired_boards=pairs, seed_offset=seed)
        results[key] = asdict(summary)
        out["seed_offsets"][key] = seed
        save()
        print(
            f"[{progress}] {a.name:20s} vs {b.name:20s}: "
            f"{summary.a_wins:2d}W-{summary.a_draws:2d}D-{summary.a_losses:2d}L "
            f"WR={summary.a_win_rate:.3f} diff={summary.a_mean_score_diff:+6.2f} "
            f"({time.monotonic() - t0:.1f}s)",
            flush=True,
        )
        return summary

    # Each duplicate match consumes [seed, seed + pairs), even on resume.
    seed = args.seed_base
    print("\n=== PART A: Grand Gen-3 Round-Robin Elo Tournament ===", flush=True)
    matchups = []
    for i, (a, b) in enumerate(rr_matches, 1):
        key = f"{a.name}__vs__{b.name}"
        matchups.append(run_match("matchups", key, a, b, args.rr_pairs, seed, f"{i}/{len(rr_matches)}"))
        seed += args.rr_pairs

    leaderboard = make_leaderboard(names, matchups)
    # Select by the highest unrounded Elo across *all* tested search budgets.
    winning_agent = next(row["agent"] for row in leaderboard if row["agent"] in neural_labels)
    best = neural_labels[winning_agent]
    out.update(leaderboard=leaderboard, best_neural_label=best, best_neural_agent=winning_agent)
    save()
    print("\n=== GRAND GEN-3 LEADERBOARD (Anchor: GreedyCapture = 1500) ===", flush=True)
    for rank, row in enumerate(leaderboard, 1):
        print(
            f"  #{rank:2d} {row['agent']:22s} | Elo={row['elo']:6.1f} | "
            f"WR={row['overall_wr']:.3f} ({row['wdl'][0]:3d}W-{row['wdl'][1]:2d}D-{row['wdl'][2]:3d}L) | "
            f"diff={row['mean_score_diff']:+6.2f}",
            flush=True,
        )

    print(f"\n=== PART B: Headline Verification ({best}) and Ensemble ===", flush=True)
    p64, p128, p256 = (puct(best, sims) for sims in (64, 128, 256))
    models["Ensemble"] = EnsembleModel([models[label] for label in ENSEMBLE]).eval()
    ens_p128, ens_p256 = puct("Ensemble", 128), puct("Ensemble", 256)
    hl_matches = [
        ("best_p64_vs_gen1_p64", p64, puct("Gen1-Champ", 64)),
        ("best_p64_vs_eab3", p64, eab3),
        ("best_p128_vs_eab3", p128, eab3),
        ("best_p128_vs_eab3_v2", p128, eab3_v2),
        ("best_p256_vs_eab3", p256, eab3),
        ("best_p256_vs_eab4", p256, eab4),
        ("ensemble_p128_vs_eab3", ens_p128, eab3),
        ("ensemble_p128_vs_eab3_v2", ens_p128, eab3_v2),
        ("ensemble_p256_vs_eab4", ens_p256, eab4),
    ]
    for key, a, b in hl_matches:
        run_match("headline", key, a, b, args.headline_pairs, seed, key)
        seed += args.headline_pairs

    print("\n=== PART C: Cross-Generation Emergent Strategy Study ===", flush=True)
    for agent in em_agents:
        # The analyzer uses this seed for a generator of independent hidden boards.
        name = agent.name
        if name not in out["emergent"]:
            t0 = time.monotonic()
            stats = _analyze_detailed_selfplay(agent, num_games=args.emergent_games, seed_offset=seed)
            out["emergent"][name] = stats
            out["seed_offsets"][name] = seed
            save()
            distance = stats["bear_exit_dist_at_endphase"]
            bear_dist = "n/a" if distance is None else f"{distance:.2f}"
            print(
                f"[Emergent {name:18s}] blue_wr={stats['blue_wr']:.2f} plies={stats['avg_plies']:.1f} "
                f"bear_dist={bear_dist} bear_exits={stats['bears_exited_by_blue']:.2f} "
                f"trees={stats['trees_chopped_early_lt60']:.2f}/{stats['trees_chopped_late_ge60']:.2f} "
                f"flip(ah/bh)={stats['flip_rate_when_ahead']:.2f}/{stats['flip_rate_when_behind']:.2f} "
                f"birds(B/Br)={stats['bird_moves_blue']:.2f}/{stats['bird_moves_brown']:.2f} "
                f"({time.monotonic() - t0:.1f}s)",
                flush=True,
            )
        seed += args.emergent_games

    out["complete"] = True
    save()
    print(f"Saved {args.output}", flush=True)
    top5 = "\n".join(
        f"#{i+1} {r['agent']}: Elo {r['elo']:.0f} (WR {r['overall_wr']*100:.1f}%)"
        for i, r in enumerate(leaderboard[:5])
    )
    send_ntfy(
        f"Grand Gen-3 Benchmark COMPLETE!\nTop 5 Elo (Greedy=1500):\n{top5}\n"
        f"Best Neural ({best}) P256 vs EAB-d4: "
        f"{out['headline']['best_p256_vs_eab4']['a_win_rate']*100:.1f}%",
        title="Halali Grand Gen-3 Benchmark Done!",
        tags="medal_sports",
    )


if __name__ == "__main__":
    main()
