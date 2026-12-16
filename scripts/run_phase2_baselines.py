#!/usr/bin/env python3
"""Run Phase 2 round-robin duplicate tournament & self-play balance benchmark."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents import (
    DeterminizedMCTSAgent,
    ExpectiAlphaBetaAgent,
    GreedyCaptureAgent,
    PureChanceMCTSAgent,
    RandomAgent,
    StrategicHeuristicAgent,
)
from eval.arena import run_round_robin, run_self_play_balance


def build_agents(mcts_sims: int = 400, det_k: int = 10, ab_depth: int = 2):
    return [
        RandomAgent(name="Random"),
        GreedyCaptureAgent(name="GreedyCapture"),
        StrategicHeuristicAgent(name="StrategicHeuristic"),
        ExpectiAlphaBetaAgent(depth=ab_depth, name=f"ExpectiAB-d{ab_depth}"),
        PureChanceMCTSAgent(num_sims=mcts_sims, name=f"ChanceMCTS-{mcts_sims}"),
        DeterminizedMCTSAgent(
            num_sims=mcts_sims,
            num_determinizations=det_k,
            name=f"DetMCTS-{mcts_sims}",
        ),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired-boards", type=int, default=40)
    parser.add_argument("--balance-games", type=int, default=100)
    parser.add_argument("--mcts-sims", type=int, default=400)
    parser.add_argument("--det-k", type=int, default=10)
    parser.add_argument("--ab-depth", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--skip-balance", action="store_true")
    parser.add_argument(
        "--out",
        type=str,
        default="/content/halali-ai/experiments/phase2_baselines.json",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    agents = build_agents(
        mcts_sims=args.mcts_sims, det_k=args.det_k, ab_depth=args.ab_depth
    )

    print(
        f"=== Phase 2 Round-Robin Tournament ({args.paired_boards} paired boards = "
        f"{2 * args.paired_boards} games/matchup) ===",
        flush=True,
    )
    rr_results = run_round_robin(
        agents,
        num_paired_boards=args.paired_boards,
        base_seed=0,
        workers=args.workers,
        verbose=True,
    )

    balance_results = []
    if not args.skip_balance and args.balance_games > 0:
        print(
            f"\n=== Self-Play Balance Measurement ({args.balance_games} games each) ===",
            flush=True,
        )
        balance_configs = [
            ("Random vs Random", lambda: RandomAgent(), lambda: RandomAgent()),
            (
                "StrategicHeuristic vs StrategicHeuristic",
                lambda: StrategicHeuristicAgent(),
                lambda: StrategicHeuristicAgent(),
            ),
            (
                f"ExpectiAB-d{args.ab_depth} vs ExpectiAB-d{args.ab_depth}",
                lambda: ExpectiAlphaBetaAgent(depth=args.ab_depth),
                lambda: ExpectiAlphaBetaAgent(depth=args.ab_depth),
            ),
        ]
        for idx, (label, fa, fb) in enumerate(balance_configs):
            bstat = run_self_play_balance(
                fa,
                fb,
                label=label,
                num_games=args.balance_games,
                base_seed=10000 + idx * 1000,
                workers=args.workers,
                verbose=True,
            )
            balance_results.append(bstat)

    total_elapsed = time.perf_counter() - t_start
    payload = {
        "config": vars(args),
        "total_elapsed_sec": total_elapsed,
        "round_robin": rr_results,
        "self_play_balance": balance_results,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved report to {args.out} (total time: {total_elapsed:.1f}s)")
    print("\n--- Elo Leaderboard ---")
    for row in rr_results["leaderboard"]:
        print(
            f"{row['name']:20s}  Elo={row['elo']:6.1f}  "
            f"WR={row['win_rate']:.3f}  Diff={row['mean_score_diff']:+6.2f}  "
            f"MoveMs={row['avg_move_time_ms']:5.2f}ms"
        )


if __name__ == "__main__":
    main()
