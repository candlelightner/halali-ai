#!/usr/bin/env python3
"""Track 3: Pure Zero-Teacher Tabula-Rasa Scaling (`hybrid_attn_se_small`, 1.22M).

Starts from 100% RANDOM WEIGHTS (zero classical teachers, zero supervised data,
zero human heuristics) to test whether:
  1. 2D Relative-Position Spatial Attention + KataGo SE-ResNet
  2. Dense 49-square Auxiliary Tile-Fate Supervision (49 tactical targets per ply!)
  3. Two-Stage Gumbel AlphaZero Bootstrap -> Chance-Node PUCT Refinement
can break the AlphaZero cold-start bottleneck on Halali and reach or surpass
ExpectiAB-d2 / ExpectiAB-d3 completely from scratch!

Stage 3A (Fast Cold-Start Gumbel Bootstrap, ~45 min):
  30 iters x 128 games = 3,840 pure tabula-rasa games (Gumbel m=8, sims=24, fate=0.35).

Stage 3B (Chance-Node PUCT Tactical Scaling, ~2.2 hours):
  50 iters x 128 games = 6,400 games (10,240 TOTAL zero-teacher games!) at 80/24 sims,
  root-value blending 0.25, Tile-Fate 0.25, policy pruning 0.015.
"""

import argparse
import json
import os
import sys
import time
from dataclasses import asdict

if "/content/halali-ai" not in sys.path:
    sys.path.insert(0, "/content/halali-ai")
os.chdir("/content/halali-ai")

import torch

from agents.baselines import GreedyCaptureAgent, StrategicHeuristicAgent
from agents.neural_mcts import NeuralMCTSAgent
from agents.search_agents import ExpectiAlphaBetaAgent
from eval.batched_arena import play_batched_duplicate_match
from models.networks import build_model
from scripts.notify import send_ntfy
from training.az_trainer import AlphaZeroTrainer


def load_frozen(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    m = build_model(ckpt["arch"]).to(device).eval()
    m.load_state_dict(ckpt["model_state_dict"])
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="hybrid_attn_se_small")
    p.add_argument("--stage3a-iters", type=int, default=30)
    p.add_argument("--stage3b-iters", type=int, default=50)
    p.add_argument("--games-per-iter", type=int, default=128)
    p.add_argument("--parallel-games", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--run-name", default="tabula_rasa")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    greedy = GreedyCaptureAgent()
    strat = StrategicHeuristicAgent()
    eab2 = ExpectiAlphaBetaAgent(depth=2)
    eab3 = ExpectiAlphaBetaAgent(depth=3)
    eab3_v2 = ExpectiAlphaBetaAgent(depth=3, eval_mode=1)
    eab4 = ExpectiAlphaBetaAgent(depth=4)

    t_global = time.time()

    # =========================================================================
    # Stage 3A: Pure Tabula-Rasa Gumbel AlphaZero Cold-Start Bootstrap
    # =========================================================================
    print("\n=== Track 3 Stage 3A: Pure Tabula-Rasa Gumbel Bootstrap (from 100% random weights) ===", flush=True)
    tr_a = AlphaZeroTrainer(
        arch=args.arch,
        algorithm="gumbel",
        device=str(device),
        num_parallel_games=args.parallel_games,
        gumbel_sims=24,
        gumbel_m=8,
        c_puct=1.5,
        lr=1.5e-3,
        eta_min=3.0e-4,
        weight_decay=1e-4,
        batch_size=args.batch_size,
        replay_size=300_000,
        seed=30301,
        init_checkpoint=None,
        temp_drop_ply=16,
        temp_early=0.85,
        temp_late=0.20,
        dirichlet_eps=0.25,
        value_blend=0.20,
        fate_loss_weight=0.35,
        policy_prune_eps=0.0,
    )

    def eval_a(model, it):
        model.eval()
        p64 = NeuralMCTSAgent(f"Tabula3A-i{it}-P64", model, device, mode="puct", num_sims=64)
        sg, _ = play_batched_duplicate_match(p64, greedy, paired_boards=20, seed_offset=91001)
        ss, _ = play_batched_duplicate_match(p64, strat, paired_boards=15, seed_offset=91101)
        s2, _ = play_batched_duplicate_match(p64, eab2, paired_boards=15, seed_offset=91201)
        out = {
            "p64_vs_greedy_wr": round(sg.a_win_rate, 4),
            "p64_vs_strat_wr": round(ss.a_win_rate, 4),
            "p64_vs_eab2_wr": round(s2.a_win_rate, 4),
            "p64_vs_eab2_diff": round(s2.a_mean_score_diff, 2),
        }
        hrs = (time.time() - t_global) / 3600.0
        send_ntfy(
            f"Track 3A Tabula-Rasa (Gumbel) iter {it}/{args.stage3a_iters} ({tr_a.total_games} games, {hrs:.1f}h):\n"
            f"- P64 vs Greedy: {sg.a_win_rate*100:.1f}%\n"
            f"- P64 vs Strategic: {ss.a_win_rate*100:.1f}%\n"
            f"- P64 vs EAB-d2: {s2.a_win_rate*100:.1f}% ({s2.a_mean_score_diff:+.1f})",
            title=f"Halali Tabula-Rasa 3A (iter {it}/{args.stage3a_iters})",
            tags="seedling",
        )
        return out

    res_a = tr_a.train(
        num_iters=args.stage3a_iters,
        games_per_iter=args.games_per_iter,
        train_steps_per_iter=120,
        save_dir="/content/halali-ai/checkpoints",
        run_name=f"{args.run_name}_stage3a",
        eval_callback=eval_a,
        eval_every=10,
        save_every=10,
    )

    # =========================================================================
    # Stage 3B: Chance-Node PUCT Tactical Scaling (Zero-Teacher Continuation)
    # =========================================================================
    print("\n=== Track 3 Stage 3B: Pure Tabula-Rasa Chance-Node PUCT Scaling ===", flush=True)
    tr_b = AlphaZeroTrainer(
        arch=args.arch,
        algorithm="puct",
        device=str(device),
        num_parallel_games=args.parallel_games,
        full_sims=80,
        fast_sims=24,
        full_search_prob=0.40,
        c_puct=1.5,
        lr=5.0e-4,
        eta_min=4.0e-5,
        weight_decay=1e-4,
        batch_size=args.batch_size,
        replay_size=400_000,
        seed=30302,
        init_checkpoint=res_a["checkpoint"],
        temp_drop_ply=14,
        temp_early=0.75,
        temp_late=0.18,
        dirichlet_eps=0.20,
        value_blend=0.25,
        fate_loss_weight=0.25,
        policy_prune_eps=0.015,
    )

    best_score = -1.0

    def eval_b(model, it):
        nonlocal best_score
        model.eval()
        p64 = NeuralMCTSAgent(f"Tabula3B-i{it}-P64", model, device, mode="puct", num_sims=64)
        ss, _ = play_batched_duplicate_match(p64, strat, paired_boards=15, seed_offset=92001)
        s2, _ = play_batched_duplicate_match(p64, eab2, paired_boards=20, seed_offset=92101)
        s3, _ = play_batched_duplicate_match(p64, eab3, paired_boards=15, seed_offset=92201)
        out = {
            "p64_vs_strat_wr": round(ss.a_win_rate, 4),
            "p64_vs_eab2_wr": round(s2.a_win_rate, 4),
            "p64_vs_eab2_diff": round(s2.a_mean_score_diff, 2),
            "p64_vs_eab3_wr": round(s3.a_win_rate, 4),
            "p64_vs_eab3_diff": round(s3.a_mean_score_diff, 2),
        }
        composite = 0.4 * s2.a_win_rate + 0.6 * s3.a_win_rate
        if composite > best_score:
            best_score = composite
            torch.save(
                {
                    "arch": args.arch,
                    "algorithm": "puct",
                    "run_name": f"{args.run_name}_best",
                    "iter": it,
                    "model_state_dict": model.state_dict(),
                    "total_games": tr_a.total_games + tr_b.total_games,
                    "eval": out,
                },
                f"/content/halali-ai/checkpoints/{args.run_name}_best.pt",
            )
            out["new_best"] = True

        hrs = (time.time() - t_global) / 3600.0
        total_g = tr_a.total_games + tr_b.total_games
        send_ntfy(
            f"Track 3B Tabula-Rasa (PUCT) iter {it}/{args.stage3b_iters} ({total_g} total zero-teacher games, {hrs:.1f}h):\n"
            f"- P64 vs Strategic: {ss.a_win_rate*100:.1f}%\n"
            f"- P64 vs EAB-d2: {s2.a_win_rate*100:.1f}% ({s2.a_mean_score_diff:+.1f})\n"
            f"- P64 vs EAB-d3: {s3.a_win_rate*100:.1f}% ({s3.a_mean_score_diff:+.1f})",
            title=f"Halali Tabula-Rasa 3B (iter {it}/{args.stage3b_iters})",
            tags="zap",
        )
        return out

    res_b = tr_b.train(
        num_iters=args.stage3b_iters,
        games_per_iter=args.games_per_iter,
        train_steps_per_iter=140,
        save_dir="/content/halali-ai/checkpoints",
        run_name=f"{args.run_name}_stage3b",
        eval_callback=eval_b,
        eval_every=10,
        save_every=10,
    )

    best_path = f"/content/halali-ai/checkpoints/{args.run_name}_best.pt"
    eval_model = load_frozen(best_path if os.path.exists(best_path) else res_b["checkpoint"], device)

    p64 = NeuralMCTSAgent("Tabula-PUCT64", eval_model, device, mode="puct", num_sims=64)
    p128 = NeuralMCTSAgent("Tabula-PUCT128", eval_model, device, mode="puct", num_sims=128)
    p256 = NeuralMCTSAgent("Tabula-PUCT256", eval_model, device, mode="puct", num_sims=256)

    gauntlet = [
        ("tabula_p64_vs_greedy", p64, greedy, 20, 93001),
        ("tabula_p64_vs_strat", p64, strat, 20, 93101),
        ("tabula_p64_vs_eab2", p64, eab2, 25, 93201),
        ("tabula_p64_vs_eab3", p64, eab3, 25, 93301),
        ("tabula_p128_vs_eab3", p128, eab3, 25, 93401),
        ("tabula_p128_vs_eab3_v2", p128, eab3_v2, 20, 93501),
        ("tabula_p256_vs_eab3", p256, eab3, 20, 93601),
        ("tabula_p256_vs_eab4", p256, eab4, 15, 93701),
    ]
    gen2_path = "/content/halali-ai/checkpoints/champion_gen2_best.pt"
    if os.path.exists(gen2_path):
        g2_model = load_frozen(gen2_path, device)
        g2_p64 = NeuralMCTSAgent("Gen2-Champ-P64", g2_model, device, mode="puct", num_sims=64)
        gauntlet.append(("tabula_p64_vs_gen2_p64", p64, g2_p64, 20, 93801))

    headline = {}
    print("\n=== Track 3 Pure Tabula-Rasa Final Gauntlet ===", flush=True)
    for k, a, b, pairs, seed in gauntlet:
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

    total_games = tr_a.total_games + tr_b.total_games
    out_json = {
        "args": vars(args),
        "total_games": total_games,
        "stage3a_checkpoint": res_a["checkpoint"],
        "stage3b_checkpoint": res_b["checkpoint"],
        "best_checkpoint": best_path,
        "stage3a_history": res_a["history"],
        "stage3b_history": res_b["history"],
        "headline": headline,
    }
    os.makedirs("experiments", exist_ok=True)
    with open("experiments/track3_tabula_rasa.json", "w") as f:
        json.dump(out_json, f, indent=2)

    send_ntfy(
        f"Track 3 Pure Tabula-Rasa COMPLETE ({total_games} ZERO-TEACHER games)!\n"
        f"- P64 vs Strategic: {headline['tabula_p64_vs_strat']['a_win_rate']*100:.1f}%\n"
        f"- P64 vs EAB-d2: {headline['tabula_p64_vs_eab2']['a_win_rate']*100:.1f}%\n"
        f"- P64 vs EAB-d3: {headline['tabula_p64_vs_eab3']['a_win_rate']*100:.1f}%\n"
        f"- P128 vs EAB-d3: {headline['tabula_p128_vs_eab3']['a_win_rate']*100:.1f}%\n"
        f"- P256 vs EAB-d4: {headline['tabula_p256_vs_eab4']['a_win_rate']*100:.1f}%",
        title="Halali Track 3 Tabula-Rasa Complete!",
        tags="trophy",
    )
    print("Saved experiments/track3_tabula_rasa.json", flush=True)


if __name__ == "__main__":
    main()
