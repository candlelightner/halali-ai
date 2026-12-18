#!/usr/bin/env python3
"""Grand Gen-2/Gen-3 Verification Benchmark & Cross-Generation Emergent Strategy Study.

Runs:
  Part A: Unified Cross-Generation + Multi-Verifier Duplicate Round-Robin Elo Tournament
          (GreedyCapture=1500 anchor) across:
          - Classical verifiers: GreedyCapture, StrategicHeuristic, ExpectiAB-d2,
            ExpectiAB-d3, ExpectiAB-d3-V2, ExpectiAB-d4
          - Neural generations (PUCT-64 & PUCT-128): Gen-1 Champion, Gen-2 Champion,
            Hybrid-Attn-SE, Pure Tabula-Rasa, and Gen-3 Champion (whichever exist).
  Part B: High-Precision 50-Game Headline Verification of Best Overall Champion
          (PUCT-64, PUCT-128, PUCT-256) vs ExpectiAB-d3, ExpectiAB-d3-V2, ExpectiAB-d4,
          and Gen-1 Champion.
  Part C: Emergent Strategy Comparison across classical, warm-started, Hybrid-Attn-SE,
          and 100% zero-teacher Tabula-Rasa agents (40 self-play games each).
"""

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from typing import Any, Dict, List

if "/content/halali-ai" not in sys.path:
    sys.path.insert(0, "/content/halali-ai")
os.chdir("/content/halali-ai")

import torch

from agents.baselines import GreedyCaptureAgent, StrategicHeuristicAgent
from agents.neural_mcts import NeuralMCTSAgent
from agents.search_agents import ExpectiAlphaBetaAgent
from eval.arena import fit_bradley_terry_elo
from eval.batched_arena import play_batched_duplicate_match
from models.networks import EnsembleModel, build_model
from scripts.notify import send_ntfy
from scripts.run_phase6_grand_eval import _analyze_detailed_selfplay


def load_ckpt(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"]).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rr-pairs", type=int, default=10, help="Paired boards per round-robin matchup (20 games)")
    p.add_argument("--headline-pairs", type=int, default=25, help="Paired boards per headline match (50 games)")
    p.add_argument("--emergent-games", type=int, default=40)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()

    # Load all available neural checkpoints
    ckpt_specs = [
        ("Gen1-Champ", "checkpoints/halali_champion.pt"),
        ("Gen2-Champ", "checkpoints/champion_gen2_best.pt"),
        ("Hybrid-AttnSE", "checkpoints/hybrid_attn_se_best.pt"),
        ("Tabula-Rasa", "checkpoints/tabula_rasa_best.pt"),
        ("Gen3-Champ", "checkpoints/champion_gen3_best.pt"),
        ("PFSP-5A", "checkpoints/pfsp_league_s5a_best.pt"),
        ("PFSP-5B", "checkpoints/pfsp_league_s5b_best.pt"),
        ("Large-6M", "checkpoints/hybrid_large_a100_best.pt"),
    ]
    loaded_models: Dict[str, Any] = {}
    for label, path in ckpt_specs:
        if os.path.exists(path):
            m, meta = load_ckpt(path, device)
            loaded_models[label] = (m, meta, path)
            print(f"[Loaded] {label:16s} <- {path} (arch={meta['arch']})", flush=True)
        else:
            print(f"[Skip]   {label:16s} (missing {path})", flush=True)

    # =========================================================================
    # Part A: Unified Round-Robin Bradley-Terry Elo Tournament
    # =========================================================================
    print("\n================ PART A: Grand Gen-3 Round-Robin Elo Tournament ================", flush=True)
    contenders = [
        GreedyCaptureAgent(),
        StrategicHeuristicAgent(),
        ExpectiAlphaBetaAgent(depth=2),
        ExpectiAlphaBetaAgent(depth=3),
        ExpectiAlphaBetaAgent(depth=3, eval_mode=1),
        ExpectiAlphaBetaAgent(depth=4),
    ]
    for label in ["Gen1-Champ", "Gen2-Champ", "Hybrid-AttnSE", "Tabula-Rasa", "Gen3-Champ", "PFSP-5A", "PFSP-5B", "Large-6M"]:
        if label in loaded_models:
            m, _, _ = loaded_models[label]
            contenders.append(NeuralMCTSAgent(f"{label}-P64", m, device, mode="puct", num_sims=64))
            if label in ("Gen2-Champ", "Hybrid-AttnSE", "Gen3-Champ", "PFSP-5A", "PFSP-5B", "Large-6M"):
                contenders.append(NeuralMCTSAgent(f"{label}-P128", m, device, mode="puct", num_sims=128))

    names = [a.name for a in contenders]
    matchups = []
    matchups_dict = {}
    total_pairs = len(contenders) * (len(contenders) - 1) // 2
    pair_idx = 0

    for i in range(len(contenders)):
        for j in range(i + 1, len(contenders)):
            a, b = contenders[i], contenders[j]
            t0 = time.time()
            summary, _ = play_batched_duplicate_match(
                a, b, paired_boards=args.rr_pairs, seed_offset=97001 + pair_idx * 50
            )
            dt = time.time() - t0
            matchups.append(summary)
            matchups_dict[f"{a.name}__vs__{b.name}"] = asdict(summary)
            print(
                f"[{pair_idx+1:02d}/{total_pairs}] {a.name:20s} vs {b.name:20s}: "
                f"{summary.a_wins:2d}W-{summary.a_draws:2d}D-{summary.a_losses:2d}L "
                f"WR={summary.a_win_rate:.3f} diff={summary.a_mean_score_diff:+6.2f} ({dt:.1f}s)",
                flush=True,
            )
            pair_idx += 1

    elos = fit_bradley_terry_elo(names, matchups, anchor=contenders[0].name, anchor_elo=1500.0)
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

    print("\n=== GRAND GEN-3 LEADERBOARD (Anchor: GreedyCapture = 1500) ===", flush=True)
    for rank, row in enumerate(leaderboard, 1):
        print(
            f"  #{rank:2d} {row['agent']:22s} | Elo={row['elo']:6.1f} | "
            f"WR={row['overall_wr']:.3f} ({row['wdl'][0]:3d}W-{row['wdl'][1]:2d}D-{row['wdl'][2]:3d}L) | "
            f"diff={row['mean_score_diff']:+6.2f}",
            flush=True,
        )

    # =========================================================================
    # Part B: High-Precision 50-Game Headline Verification of #1 Neural Model
    # =========================================================================
    best_neural_label = None
    best_neural_elo = -1e9
    for label in loaded_models:
        key_p128 = f"{label}-P128"
        key_p64 = f"{label}-P64"
        e = elos.get(key_p128, elos.get(key_p64, -1e9))
        if e > best_neural_elo:
            best_neural_elo = e
            best_neural_label = label

    headline = {}
    if best_neural_label is not None:
        print(f"\n================ PART B: 50-Game Headline Verification ({best_neural_label}) ================", flush=True)
        bm, _, _ = loaded_models[best_neural_label]
        p64 = NeuralMCTSAgent(f"{best_neural_label}-P64", bm, device, mode="puct", num_sims=64)
        p128 = NeuralMCTSAgent(f"{best_neural_label}-P128", bm, device, mode="puct", num_sims=128)
        p256 = NeuralMCTSAgent(f"{best_neural_label}-P256", bm, device, mode="puct", num_sims=256)
        eab3 = ExpectiAlphaBetaAgent(depth=3)
        eab3_v2 = ExpectiAlphaBetaAgent(depth=3, eval_mode=1)
        eab4 = ExpectiAlphaBetaAgent(depth=4)
        g1_m, _, _ = loaded_models["Gen1-Champ"]
        g1_p64 = NeuralMCTSAgent("Gen1-Champ-P64", g1_m, device, mode="puct", num_sims=64)

        hl_matches = [
            ("best_p64_vs_gen1_p64", p64, g1_p64, args.headline_pairs, 98001),
            ("best_p64_vs_eab3", p64, eab3, args.headline_pairs, 98101),
            ("best_p128_vs_eab3", p128, eab3, args.headline_pairs, 98201),
            ("best_p128_vs_eab3_v2", p128, eab3_v2, args.headline_pairs, 98301),
            ("best_p256_vs_eab3", p256, eab3, args.headline_pairs, 98401),
            ("best_p256_vs_eab4", p256, eab4, args.headline_pairs, 98501),
        ]
        for k, a, b, pairs, seed in hl_matches:
            t0 = time.time()
            s, _ = play_batched_duplicate_match(a, b, paired_boards=pairs, seed_offset=seed)
            headline[k] = asdict(s)
            print(
                f"[{k:24s}] {s.a_wins:2d}W-{s.a_draws:2d}D-{s.a_losses:2d}L "
                f"WR={s.a_win_rate:.3f} (B={s.a_blue_wins}/{s.a_blue_draws}/{s.a_blue_losses} "
                f"Br={s.a_brown_wins}/{s.a_brown_draws}/{s.a_brown_losses}) "
                f"diff={s.a_mean_score_diff:+6.2f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

        # Architectural Ensemble Test: combine best SE-ResNet + best Hybrid-Attn-SE inside Chance-Node MCTS!
        if "Gen2-Champ" in loaded_models and "Hybrid-AttnSE" in loaded_models:
            se_m, _, _ = loaded_models["Gen2-Champ"]
            hy_m, _, _ = loaded_models["Hybrid-AttnSE"]
            if "Large-6M" in loaded_models:
                hy_m, _, _ = loaded_models["Large-6M"]
            elif "PFSP-5A" in loaded_models:
                hy_m, _, _ = loaded_models["PFSP-5A"]
            elif "Gen3-Champ" in loaded_models:
                g3_m, g3_meta, _ = loaded_models["Gen3-Champ"]
                if "hybrid" in g3_meta.get("arch", ""):
                    hy_m = g3_m
                else:
                    se_m = g3_m
            ens_m = EnsembleModel([se_m, hy_m]).to(device).eval()
            ens_p128 = NeuralMCTSAgent("Ensemble-P128", ens_m, device, mode="puct", num_sims=128)
            ens_p256 = NeuralMCTSAgent("Ensemble-P256", ens_m, device, mode="puct", num_sims=256)
            for k, a, b, pairs, seed in [
                ("ensemble_p128_vs_eab3", ens_p128, eab3, 20, 98601),
                ("ensemble_p128_vs_eab3_v2", ens_p128, eab3_v2, 20, 98651),
                ("ensemble_p256_vs_eab4", ens_p256, eab4, 20, 98701),
            ]:
                t0 = time.time()
                s, _ = play_batched_duplicate_match(a, b, paired_boards=pairs, seed_offset=seed)
                headline[k] = asdict(s)
                print(
                    f"[{k:24s}] {s.a_wins:2d}W-{s.a_draws:2d}D-{s.a_losses:2d}L "
                    f"WR={s.a_win_rate:.3f} (B={s.a_blue_wins}/{s.a_blue_draws}/{s.a_blue_losses} "
                    f"Br={s.a_brown_wins}/{s.a_brown_draws}/{s.a_brown_losses}) "
                    f"diff={s.a_mean_score_diff:+6.2f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    # =========================================================================
    # Part C: Cross-Paradigm Emergent Behavior Study (incl. Pure Tabula-Rasa!)
    # =========================================================================
    print("\n================ PART C: Cross-Generation Emergent Strategy Study ================", flush=True)
    emergent = {}
    em_agents = [
        ("ExpectiAB-d3", ExpectiAlphaBetaAgent(depth=3)),
        ("ExpectiAB-d4", ExpectiAlphaBetaAgent(depth=4)),
    ]
    for label in ["Gen1-Champ", "Gen2-Champ", "Hybrid-AttnSE", "Tabula-Rasa", "Gen3-Champ", "PFSP-5A", "PFSP-5B", "Large-6M"]:
        if label in loaded_models:
            m, _, _ = loaded_models[label]
            em_agents.append((f"{label}-P64", NeuralMCTSAgent(f"{label}-P64", m, device, mode="puct", num_sims=64)))

    for idx, (name, ag) in enumerate(em_agents):
        t0 = time.time()
        stats = _analyze_detailed_selfplay(ag, num_games=args.emergent_games, seed_offset=99001 + idx * 100)
        emergent[name] = stats
        print(
            f"[Emergent {name:18s}] blue_wr={stats['blue_win_rate']:.2f} plies={stats['mean_plies']:.1f} "
            f"bear_dist={stats['mean_bear_gate_dist_at_last_flip']:.2f} bear_exits={stats['bears_exited_per_game']:.2f} "
            f"trees={stats['early_trees_per_game']:.2f}/{stats['late_trees_per_game']:.2f} "
            f"flip(ah/bh)={stats['flip_rate_when_ahead']:.2f}/{stats['flip_rate_when_behind']:.2f} "
            f"birds={stats['bird_moves_per_game']:.1f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    out_json = {
        "elapsed_s": round(time.time() - t_start, 1),
        "best_neural_label": best_neural_label,
        "leaderboard": leaderboard,
        "matchups": matchups_dict,
        "headline": headline,
        "emergent": emergent,
    }
    os.makedirs("experiments", exist_ok=True)
    with open("experiments/grand_benchmark_gen3.json", "w") as f:
        json.dump(out_json, f, indent=2)

    top3 = "\n".join(
        f"#{i+1} {r['agent']}: Elo {r['elo']:.0f} (WR {r['overall_wr']*100:.1f}%)"
        for i, r in enumerate(leaderboard[:5])
    )
    send_ntfy(
        f"Grand Gen-3 Benchmark COMPLETE!\nTop 5 Elo (Greedy=1500):\n{top3}\n"
        f"Best Neural ({best_neural_label}) P256 vs EAB-d4: "
        f"{headline.get('best_p256_vs_eab4', {}).get('a_win_rate', 0)*100:.1f}%",
        title="Halali Grand Gen-3 Benchmark Done!",
        tags="medal_sports",
    )
    print("Saved experiments/grand_benchmark_gen3.json", flush=True)


if __name__ == "__main__":
    main()
