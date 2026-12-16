#!/usr/bin/env python3
"""Track 1: Gen-2 Champion Deep Self-Play Scaling (`se_resnet_med`, 2.65M).

Continues pure Chance-Node AlphaZero self-play from `checkpoints/halali_champion.pt`
with upgraded OpenMP C++ MCTS (B=128), deeper search (128/32 sims), KataGo root-value
target blending (0.25), policy noise pruning (0.015), and 400k replay buffer.

Evaluates periodically against:
  - ExpectiAB-d2 (raw policy)
  - ExpectiAB-d3 (PUCT-64 & PUCT-128)
  - ExpectiAB-d3-V2 (independent heuristic verifier)
  - ExpectiAB-d4 (depth-4 C++ boss)
  - Gen-1 Halali Champion (direct self-improvement verification)

Exports a 200k self-play replay dataset (with Tile-Fate labels) to bootstrap Track 2.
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
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--games-per-iter", type=int, default=128)
    p.add_argument("--full-sims", type=int, default=128)
    p.add_argument("--fast-sims", type=int, default=32)
    p.add_argument("--steps-per-iter", type=int, default=140)
    p.add_argument("--lr", type=float, default=1.8e-4)
    p.add_argument("--eval-every", type=int, default=8)
    p.add_argument("--init-ckpt", default="/content/halali-ai/checkpoints/halali_champion.pt")
    p.add_argument("--run-name", default="champion_gen2")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen1_model = load_frozen("/content/halali-ai/checkpoints/halali_champion.pt", device)
    gen1_p64 = NeuralMCTSAgent("Gen1-Champ-P64", gen1_model, device, mode="puct", num_sims=64)

    eab2 = ExpectiAlphaBetaAgent(depth=2)
    eab3 = ExpectiAlphaBetaAgent(depth=3)
    eab3_v2 = ExpectiAlphaBetaAgent(depth=3, eval_mode=1)
    eab4 = ExpectiAlphaBetaAgent(depth=4)

    trainer = AlphaZeroTrainer(
        arch="se_resnet_med",
        algorithm="puct",
        device=str(device),
        num_parallel_games=128,
        full_sims=args.full_sims,
        fast_sims=args.fast_sims,
        full_search_prob=0.40,
        c_puct=1.5,
        lr=args.lr,
        eta_min=2.5e-5,
        weight_decay=1e-4,
        batch_size=256,
        replay_size=400_000,
        seed=20261,
        init_checkpoint=args.init_ckpt,
        temp_drop_ply=12,
        temp_early=0.65,
        temp_late=0.15,
        dirichlet_eps=0.15,
        value_blend=0.25,
        fate_loss_weight=0.0,
        policy_prune_eps=0.015,
    )

    best_score = -1.0
    t_start = time.time()

    def eval_cb(model, it):
        nonlocal best_score
        model.eval()
        out = {}

        # 1. Raw policy vs ExpectiAB-d2 (fast ~4s)
        pol = NeuralMCTSAgent(f"Gen2-i{it}-Pol", model, device, mode="policy")
        s_pol, _ = play_batched_duplicate_match(pol, eab2, paired_boards=20, seed_offset=71001)
        out["pol_vs_eab2_wr"] = round(s_pol.a_win_rate, 4)
        out["pol_vs_eab2_diff"] = round(s_pol.a_mean_score_diff, 2)

        # 2. PUCT-64 vs ExpectiAB-d3 (primary strength benchmark!)
        p64 = NeuralMCTSAgent(f"Gen2-i{it}-P64", model, device, mode="puct", num_sims=64)
        s_d3, _ = play_batched_duplicate_match(p64, eab3, paired_boards=15, seed_offset=71101)
        out["p64_vs_eab3_wr"] = round(s_d3.a_win_rate, 4)
        out["p64_vs_eab3_diff"] = round(s_d3.a_mean_score_diff, 2)
        out["p64_vs_eab3_wdl"] = [s_d3.a_wins, s_d3.a_draws, s_d3.a_losses]

        # 3. PUCT-64 vs Gen-1 Champion (direct RL self-improvement!)
        s_g1, _ = play_batched_duplicate_match(p64, gen1_p64, paired_boards=15, seed_offset=71201)
        out["p64_vs_gen1_wr"] = round(s_g1.a_win_rate, 4)
        out["p64_vs_gen1_diff"] = round(s_g1.a_mean_score_diff, 2)
        out["p64_vs_gen1_wdl"] = [s_g1.a_wins, s_g1.a_draws, s_g1.a_losses]

        # Save best checkpoint
        composite = 0.6 * s_d3.a_win_rate + 0.4 * s_g1.a_win_rate
        if composite > best_score:
            best_score = composite
            torch.save(
                {
                    "arch": "se_resnet_med",
                    "algorithm": "puct",
                    "run_name": f"{args.run_name}_best",
                    "iter": it,
                    "model_state_dict": model.state_dict(),
                    "total_games": trainer.total_games,
                    "eval": out,
                },
                f"/content/halali-ai/checkpoints/{args.run_name}_best.pt",
            )
            out["new_best"] = True

        # Export replay dataset at midpoint and end to bootstrap Track 2 Hybrid Attn-SE-ResNet
        if it in (args.iters // 2, args.iters):
            trainer.replay.export_npz(
                "/content/halali-ai/data/gen2_selfplay_200k.npz", max_samples=200_000, seed=it
            )

        hrs = (time.time() - t_start) / 3600.0
        send_ntfy(
            f"Track 1 Gen-2 Champion iter {it}/{args.iters} ({trainer.total_games} games, {hrs:.1f}h):\n"
            f"- Raw Policy vs EAB-d2: {out['pol_vs_eab2_wr']*100:.1f}% ({out['pol_vs_eab2_diff']:+.1f})\n"
            f"- PUCT-64 vs EAB-d3: {out['p64_vs_eab3_wr']*100:.1f}% ({out['p64_vs_eab3_diff']:+.1f})\n"
            f"- PUCT-64 vs Gen-1 Champ: {out['p64_vs_gen1_wr']*100:.1f}% ({out['p64_vs_gen1_diff']:+.1f})",
            title=f"Halali Gen-2 (iter {it}/{args.iters})",
            tags="chart_with_upwards_trend",
        )
        return out

    res = trainer.train(
        num_iters=args.iters,
        games_per_iter=args.games_per_iter,
        train_steps_per_iter=args.steps_per_iter,
        save_dir="/content/halali-ai/checkpoints",
        run_name=args.run_name,
        eval_callback=eval_cb,
        eval_every=args.eval_every,
        save_every=4,
    )

    # Final multi-verifier headline gauntlet on best checkpoint
    best_path = f"/content/halali-ai/checkpoints/{args.run_name}_best.pt"
    eval_model = load_frozen(best_path if os.path.exists(best_path) else res["checkpoint"], device)

    p64 = NeuralMCTSAgent("Gen2-PUCT64", eval_model, device, mode="puct", num_sims=64)
    p128 = NeuralMCTSAgent("Gen2-PUCT128", eval_model, device, mode="puct", num_sims=128)
    p256 = NeuralMCTSAgent("Gen2-PUCT256", eval_model, device, mode="puct", num_sims=256)

    headline = {}
    gauntlet = [
        ("gen2_p64_vs_gen1_p64", p64, gen1_p64, 25, 72001),
        ("gen2_p64_vs_eab2", p64, eab2, 25, 72101),
        ("gen2_p64_vs_eab3", p64, eab3, 25, 72201),
        ("gen2_p128_vs_eab3", p128, eab3, 25, 72301),
        ("gen2_p128_vs_eab3_v2", p128, eab3_v2, 20, 72401),
        ("gen2_p256_vs_eab3", p256, eab3, 20, 72501),
        ("gen2_p256_vs_eab4", p256, eab4, 15, 72601),
    ]
    print("\n=== Track 1 Gen-2 Champion Final Gauntlet ===", flush=True)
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

    out_json = {
        "args": vars(args),
        "checkpoint": res["checkpoint"],
        "best_checkpoint": best_path,
        "history": res["history"],
        "headline": headline,
    }
    os.makedirs("experiments", exist_ok=True)
    with open("experiments/track1_gen2_champion.json", "w") as f:
        json.dump(out_json, f, indent=2)

    send_ntfy(
        f"Track 1 Gen-2 Champion COMPLETE ({trainer.total_games} new games)!\n"
        f"- P64 vs Gen-1: {headline['gen2_p64_vs_gen1_p64']['a_win_rate']*100:.1f}%\n"
        f"- P64 vs EAB-d3: {headline['gen2_p64_vs_eab3']['a_win_rate']*100:.1f}%\n"
        f"- P128 vs EAB-d3: {headline['gen2_p128_vs_eab3']['a_win_rate']*100:.1f}%\n"
        f"- P128 vs EAB-d3-V2: {headline['gen2_p128_vs_eab3_v2']['a_win_rate']*100:.1f}%\n"
        f"- P256 vs EAB-d3: {headline['gen2_p256_vs_eab3']['a_win_rate']*100:.1f}%\n"
        f"- P256 vs EAB-d4: {headline['gen2_p256_vs_eab4']['a_win_rate']*100:.1f}%",
        title="Halali Track 1 Gen-2 Complete!",
        tags="trophy",
    )
    print("Saved experiments/track1_gen2_champion.json", flush=True)


if __name__ == "__main__":
    main()
