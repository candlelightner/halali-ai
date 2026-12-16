#!/usr/bin/env python3
"""Track 4: Gen-3 Ultra-Deep Final Polish on the Strongest Model from Tracks 1 & 2.

Runs 30 iters x 128 games = 3,840 ultra-deep self-play games (`full_sims=160, fast_sims=40`,
`full_search_prob=0.45`, lower `lr=8e-5 -> 1e-5`, lower `dirichlet_eps=0.10`,
`temp_drop_ply=10, temp_early=0.55, temp_late=0.10`) to push tactical precision and
endgame Bear/tree valuation to peak strength against `ExpectiAB-d3`, `ExpectiAB-d3-V2`,
and `ExpectiAB-d4`.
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
    return m, ckpt["arch"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init-ckpt", required=True)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--games-per-iter", type=int, default=128)
    p.add_argument("--parallel-games", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--full-sims", type=int, default=160)
    p.add_argument("--fast-sims", type=int, default=40)
    p.add_argument("--steps-per-iter", type=int, default=180)
    p.add_argument("--lr", type=float, default=8.0e-5)
    p.add_argument("--draw-contempt", type=float, default=0.35)
    p.add_argument("--temp-late", type=float, default=0.12)
    p.add_argument("--eval-every", type=int, default=6)
    p.add_argument("--run-name", default="champion_gen3")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parent_model, arch = load_frozen(args.init_ckpt, device)
    parent_p64 = NeuralMCTSAgent("Parent-P64", parent_model, device, mode="puct", num_sims=64)
    parent_p128 = NeuralMCTSAgent("Parent-P128", parent_model, device, mode="puct", num_sims=128)

    eab3 = ExpectiAlphaBetaAgent(depth=3)
    eab3_v2 = ExpectiAlphaBetaAgent(depth=3, eval_mode=1)
    eab4 = ExpectiAlphaBetaAgent(depth=4)

    has_fate = "hybrid" in arch
    trainer = AlphaZeroTrainer(
        arch=arch,
        algorithm="puct",
        device=str(device),
        num_parallel_games=args.parallel_games,
        full_sims=args.full_sims,
        fast_sims=args.fast_sims,
        full_search_prob=0.45,
        c_puct=1.5,
        lr=args.lr,
        eta_min=1.0e-5,
        weight_decay=1e-4,
        batch_size=args.batch_size,
        replay_size=450_000,
        seed=40401,
        init_checkpoint=args.init_ckpt,
        temp_drop_ply=10,
        temp_early=0.55,
        temp_late=args.temp_late,
        dirichlet_eps=0.12,
        value_blend=0.30,
        fate_loss_weight=0.25 if has_fate else 0.0,
        policy_prune_eps=0.015,
        draw_contempt=args.draw_contempt,
    )

    best_score = -1.0
    t_start = time.time()

    def eval_cb(model, it):
        nonlocal best_score
        model.eval()
        out = {}

        p64 = NeuralMCTSAgent(f"Gen3-i{it}-P64", model, device, mode="puct", num_sims=64)
        p128 = NeuralMCTSAgent(f"Gen3-i{it}-P128", model, device, mode="puct", num_sims=128)

        s_d3, _ = play_batched_duplicate_match(p64, eab3, paired_boards=20, seed_offset=95001)
        out["p64_vs_eab3_wr"] = round(s_d3.a_win_rate, 4)
        out["p64_vs_eab3_diff"] = round(s_d3.a_mean_score_diff, 2)

        s_par, _ = play_batched_duplicate_match(p64, parent_p64, paired_boards=20, seed_offset=95101)
        out["p64_vs_parent_wr"] = round(s_par.a_win_rate, 4)
        out["p64_vs_parent_diff"] = round(s_par.a_mean_score_diff, 2)

        s_d4, _ = play_batched_duplicate_match(p128, eab4, paired_boards=12, seed_offset=95201)
        out["p128_vs_eab4_wr"] = round(s_d4.a_win_rate, 4)
        out["p128_vs_eab4_diff"] = round(s_d4.a_mean_score_diff, 2)

        composite = 0.4 * s_d3.a_win_rate + 0.3 * s_par.a_win_rate + 0.3 * s_d4.a_win_rate
        if composite > best_score:
            best_score = composite
            torch.save(
                {
                    "arch": arch,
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

        hrs = (time.time() - t_start) / 3600.0
        send_ntfy(
            f"Track 4 Gen-3 Polish ({arch}) iter {it}/{args.iters} ({trainer.total_games} games, {hrs:.1f}h):\n"
            f"- P64 vs EAB-d3: {out['p64_vs_eab3_wr']*100:.1f}% ({out['p64_vs_eab3_diff']:+.1f})\n"
            f"- P64 vs Parent: {out['p64_vs_parent_wr']*100:.1f}% ({out['p64_vs_parent_diff']:+.1f})\n"
            f"- P128 vs EAB-d4: {out['p128_vs_eab4_wr']*100:.1f}% ({out['p128_vs_eab4_diff']:+.1f})",
            title=f"Halali Gen-3 Polish (iter {it}/{args.iters})",
            tags="crown",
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
        save_every=6,
    )

    best_path = f"/content/halali-ai/checkpoints/{args.run_name}_best.pt"
    eval_model, _ = load_frozen(best_path if os.path.exists(best_path) else res["checkpoint"], device)

    p64 = NeuralMCTSAgent("Gen3-PUCT64", eval_model, device, mode="puct", num_sims=64)
    p128 = NeuralMCTSAgent("Gen3-PUCT128", eval_model, device, mode="puct", num_sims=128)
    p256 = NeuralMCTSAgent("Gen3-PUCT256", eval_model, device, mode="puct", num_sims=256)

    gauntlet = [
        ("gen3_p64_vs_parent_p64", p64, parent_p64, 25, 96001),
        ("gen3_p128_vs_parent_p128", p128, parent_p128, 25, 96051),
        ("gen3_p64_vs_eab3", p64, eab3, 25, 96101),
        ("gen3_p128_vs_eab3", p128, eab3, 25, 96201),
        ("gen3_p128_vs_eab3_v2", p128, eab3_v2, 20, 96301),
        ("gen3_p256_vs_eab3", p256, eab3, 20, 96401),
        ("gen3_p256_vs_eab4", p256, eab4, 20, 96501),
    ]
    headline = {}
    print("\n=== Track 4 Gen-3 Champion Final Gauntlet ===", flush=True)
    for k, a, b, pairs, seed in gauntlet:
        t0 = time.time()
        s, _ = play_batched_duplicate_match(a, b, paired_boards=pairs, seed_offset=seed)
        headline[k] = asdict(s)
        print(
            f"[{k:26s}] {s.a_wins:2d}W-{s.a_draws:2d}D-{s.a_losses:2d}L "
            f"WR={s.a_win_rate:.3f} (B={s.a_blue_wins}/{s.a_blue_draws}/{s.a_blue_losses} "
            f"Br={s.a_brown_wins}/{s.a_brown_draws}/{s.a_brown_losses}) "
            f"diff={s.a_mean_score_diff:+6.2f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    out_json = {
        "args": vars(args),
        "arch": arch,
        "checkpoint": res["checkpoint"],
        "best_checkpoint": best_path,
        "history": res["history"],
        "headline": headline,
    }
    os.makedirs("experiments", exist_ok=True)
    with open("experiments/track4_gen3_polish.json", "w") as f:
        json.dump(out_json, f, indent=2)

    send_ntfy(
        f"Track 4 Gen-3 Champion COMPLETE ({arch}, {trainer.total_games} ultra-deep games)!\n"
        f"- P64 vs Parent: {headline['gen3_p64_vs_parent_p64']['a_win_rate']*100:.1f}%\n"
        f"- P64 vs EAB-d3: {headline['gen3_p64_vs_eab3']['a_win_rate']*100:.1f}%\n"
        f"- P128 vs EAB-d3: {headline['gen3_p128_vs_eab3']['a_win_rate']*100:.1f}%\n"
        f"- P128 vs EAB-d3-V2: {headline['gen3_p128_vs_eab3_v2']['a_win_rate']*100:.1f}%\n"
        f"- P256 vs EAB-d3: {headline['gen3_p256_vs_eab3']['a_win_rate']*100:.1f}%\n"
        f"- P256 vs EAB-d4: {headline['gen3_p256_vs_eab4']['a_win_rate']*100:.1f}%",
        title="Halali Track 4 Gen-3 Complete!",
        tags="trophy",
    )
    print("Saved experiments/track4_gen3_polish.json", flush=True)


if __name__ == "__main__":
    main()
