#!/usr/bin/env python3
"""Track 6 (NVIDIA A100): Breaking the 2.73M Plateau — `hybrid_attn_se_large` (~6.5M) + B=384 PFSP League.

Stage 6A (~12 min on A100):
  1. Generate 1,024 ultra-deep (200/48 sims, B=256) self-play games (~220k positions with
     exact 49x4 Tile-Fate labels) from our #1 Champion `pfsp_league_s5a_best.pt` (73.8% vs EAB-d4).
  2. Distill `hybrid_attn_se_large` (~6.5M params: 176ch, 4 pre-SE + 3 2D-RelPos Attn + 5 post-SE)
     on those 200k pure self-play positions (10 epochs, 8x D4 symmetry, Tile-Fate 0.25, batch 512).

Stage 6B (~2 hours on A100):
  Run 18 iters x 384 games = 6,912 ultra-deep (200/48 sims) AlphaStar PFSP League games at
  B=384 / batch_size=512 against ALL 6 frozen champions + live snapshots, with explicit
  Blue/Brown split telemetry vs held-out EAB-d3, EAB-d3-V2, EAB-d4, and PFSP-5A Parent!

Final Gauntlet:
  Includes PUCT-64, PUCT-128, PUCT-256, AND PUCT-512 vs Depth-4 EAB-d4!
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
from models.networks import build_model, count_parameters
from scripts.notify import send_ntfy
from scripts.run_track2_hybrid_arch import distill_from_selfplay_npz
from training.az_trainer import AlphaZeroTrainer
from training.pfsp_az_trainer import PFSPAlphaZeroTrainer


def load_frozen(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    m = build_model(ckpt["arch"]).to(device).eval()
    m.load_state_dict(ckpt["model_state_dict"])
    for p in m.parameters():
        p.requires_grad_(False)
    return m, ckpt["arch"]


def color_wr(wins: int, draws: int, losses: int) -> float:
    return (wins + 0.5 * draws) / max(1, wins + draws + losses)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher-ckpt", default="/content/halali-ai/checkpoints/pfsp_league_s5a_best.pt")
    p.add_argument("--npz-path", default="/content/halali-ai/data/pfsp5a_selfplay_200k.npz")
    p.add_argument("--collect-games", type=int, default=1024)
    p.add_argument("--distill-epochs", type=int, default=10)
    p.add_argument("--iters", type=int, default=18)
    p.add_argument("--games-per-iter", type=int, default=384)
    p.add_argument("--parallel-games", type=int, default=384)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--full-sims", type=int, default=200)
    p.add_argument("--fast-sims", type=int, default=48)
    p.add_argument("--steps-per-iter", type=int, default=240)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--run-name", default="hybrid_large_a100")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_global = time.time()

    # =========================================================================
    # Stage 6A-1: Collect 200k fresh ultra-deep self-play positions from #1 PFSP-5A
    # =========================================================================
    if not os.path.exists(args.npz_path):
        print(f"\n=== Stage 6A-1: Collecting {args.collect_games} games (200/48 sims, B=256) from PFSP-5A ===", flush=True)
        t0 = time.time()
        collector = AlphaZeroTrainer(
            arch="hybrid_attn_se_med",
            algorithm="puct",
            device=str(device),
            num_parallel_games=256,
            full_sims=200,
            fast_sims=48,
            full_search_prob=0.50,
            c_puct=1.5,
            lr=1e-4,
            replay_size=300_000,
            seed=60601,
            init_checkpoint=args.teacher_ckpt,
            temp_drop_ply=12,
            temp_early=0.60,
            temp_late=0.10,
            dirichlet_eps=0.14,
            value_blend=0.25,
            fate_loss_weight=0.25,
            policy_prune_eps=0.015,
        )
        samples, sp_stats = collector.generate_self_play_games(args.collect_games)
        collector.replay.extend(samples)
        collector.replay.export_npz(args.npz_path, max_samples=220_000, seed=60601)
        print(f"[Stage 6A-1] Collected {len(samples):,} samples in {time.time()-t0:.1f}s: {sp_stats}", flush=True)
        del collector
        torch.cuda.empty_cache()

    # =========================================================================
    # Stage 6A-2: Distill `hybrid_attn_se_large` (~6.5M params) on pure PFSP-5A self-play
    # =========================================================================
    distill_ckpt = f"/content/halali-ai/checkpoints/{args.run_name}_distilled.pt"
    distill_hist = distill_from_selfplay_npz(
        npz_path=args.npz_path,
        arch="hybrid_attn_se_large",
        save_path=distill_ckpt,
        device=device,
        epochs=args.distill_epochs,
        batch_size=args.batch_size,
        lr=1.0e-3,
        value_blend=0.25,
        fate_loss_weight=0.25,
        seed=60602,
    )

    # Load held-out verifiers + PFSP-5A Parent
    parent_model, _ = load_frozen(args.teacher_ckpt, device)
    parent_p64 = NeuralMCTSAgent("PFSP5A-P64", parent_model, device, mode="puct", num_sims=64)
    parent_p128 = NeuralMCTSAgent("PFSP5A-P128", parent_model, device, mode="puct", num_sims=128)
    eab3 = ExpectiAlphaBetaAgent(depth=3)
    eab3_v2 = ExpectiAlphaBetaAgent(depth=3, eval_mode=1)
    eab4 = ExpectiAlphaBetaAgent(depth=4)

    # Quick eval of distilled 6.5M model before RL
    dist_m, _ = load_frozen(distill_ckpt, device)
    print(f"[Stage 6A-2] Large model params: {count_parameters(dist_m):,}", flush=True)
    dp64 = NeuralMCTSAgent("Large-Dist-P64", dist_m, device, mode="puct", num_sims=64)
    sd_par, _ = play_batched_duplicate_match(dp64, parent_p64, paired_boards=15, seed_offset=66001)
    sd_d3, _ = play_batched_duplicate_match(dp64, eab3, paired_boards=15, seed_offset=66051)
    distill_eval = {
        "p64_vs_pfsp5a_wr": round(sd_par.a_win_rate, 4),
        "p64_vs_eab3_wr": round(sd_d3.a_win_rate, 4),
    }
    print(f"[Stage 6A Distilled Eval] {distill_eval}", flush=True)
    send_ntfy(
        f"A100 Stage 6A Distilled hybrid_attn_se_large ({count_parameters(dist_m)/1e6:.2f}M params) in {(time.time()-t_global)/60:.1f}m!\n"
        f"- P64 vs PFSP-5A Parent: {sd_par.a_win_rate*100:.1f}%\n"
        f"- P64 vs EAB-d3: {sd_d3.a_win_rate*100:.1f}%\n"
        f"Launching Stage 6B: {args.iters}x{args.games_per_iter}={args.iters*args.games_per_iter:,} PFSP games (200/48 sims, B={args.parallel_games})!",
        title="Halali A100 Stage 6A Done!",
        tags="brain",
    )
    del dist_m
    torch.cuda.empty_cache()

    # =========================================================================
    # Stage 6B: B=384 Ultra-Deep PFSP League Scaling on `hybrid_attn_se_large` (~6.5M)
    # =========================================================================
    league_specs = [
        ("Gen1-SE", "/content/halali-ai/checkpoints/halali_champion.pt", 64),
        ("Gen2-SE", "/content/halali-ai/checkpoints/champion_gen2_best.pt", 64),
        ("Track2-Hybrid", "/content/halali-ai/checkpoints/hybrid_attn_se_best.pt", 64),
        ("Track3-Tabula", "/content/halali-ai/checkpoints/tabula_rasa_best.pt", 64),
        ("Track4-Gen3", "/content/halali-ai/checkpoints/champion_gen3_best.pt", 64),
        ("Track5A-PFSP", "/content/halali-ai/checkpoints/pfsp_league_s5a_best.pt", 80),
        ("Track5B-PFSP", "/content/halali-ai/checkpoints/pfsp_league_s5b_best.pt", 80),
    ]

    trainer = PFSPAlphaZeroTrainer(
        arch="hybrid_attn_se_large",
        algorithm="puct",
        device=str(device),
        num_parallel_games=args.parallel_games,
        full_sims=args.full_sims,
        fast_sims=args.fast_sims,
        full_search_prob=0.45,
        c_puct=1.5,
        lr=args.lr,
        eta_min=1.5e-5,
        weight_decay=1e-4,
        batch_size=args.batch_size,
        replay_size=600_000,
        seed=60603,
        init_checkpoint=distill_ckpt,
        temp_drop_ply=12,
        temp_early=0.60,
        temp_late=0.10,
        dirichlet_eps=0.14,
        value_blend=0.25,
        fate_loss_weight=0.25,
        policy_prune_eps=0.015,
        draw_contempt=0.25,
        league_specs=league_specs,
        league_fraction=0.45,
        rand_open_prob=0.15,
        snapshot_every=6,
        max_snapshots=4,
    )

    best_score = -1.0

    def eval_cb(model, it):
        nonlocal best_score
        model.eval()
        out = {}

        p64 = NeuralMCTSAgent(f"Large-i{it}-P64", model, device, mode="puct", num_sims=64)
        p128 = NeuralMCTSAgent(f"Large-i{it}-P128", model, device, mode="puct", num_sims=128)

        s_d3, _ = play_batched_duplicate_match(p64, eab3, paired_boards=20, seed_offset=67001)
        s_v2, _ = play_batched_duplicate_match(p128, eab3_v2, paired_boards=15, seed_offset=67101)
        s_par, _ = play_batched_duplicate_match(p64, parent_p64, paired_boards=20, seed_offset=67201)
        s_d4, _ = play_batched_duplicate_match(p128, eab4, paired_boards=15, seed_offset=67301)

        out["p64_vs_eab3_wr"] = round(s_d3.a_win_rate, 4)
        out["p64_vs_eab3_blue"] = round(color_wr(s_d3.a_blue_wins, s_d3.a_blue_draws, s_d3.a_blue_losses), 4)
        out["p64_vs_eab3_brown"] = round(color_wr(s_d3.a_brown_wins, s_d3.a_brown_draws, s_d3.a_brown_losses), 4)

        out["p128_vs_v2_wr"] = round(s_v2.a_win_rate, 4)
        out["p128_vs_v2_blue"] = round(color_wr(s_v2.a_blue_wins, s_v2.a_blue_draws, s_v2.a_blue_losses), 4)
        out["p128_vs_v2_brown"] = round(color_wr(s_v2.a_brown_wins, s_v2.a_brown_draws, s_v2.a_brown_losses), 4)

        out["p64_vs_parent_wr"] = round(s_par.a_win_rate, 4)
        out["p64_vs_parent_diff"] = round(s_par.a_mean_score_diff, 2)

        out["p128_vs_eab4_wr"] = round(s_d4.a_win_rate, 4)
        out["p128_vs_eab4_blue"] = round(color_wr(s_d4.a_blue_wins, s_d4.a_blue_draws, s_d4.a_blue_losses), 4)
        out["p128_vs_eab4_brown"] = round(color_wr(s_d4.a_brown_wins, s_d4.a_brown_draws, s_d4.a_brown_losses), 4)

        composite = 0.25 * s_d3.a_win_rate + 0.25 * s_v2.a_win_rate + 0.25 * s_d4.a_win_rate + 0.25 * s_par.a_win_rate
        out["composite"] = round(composite, 4)
        if composite > best_score:
            best_score = composite
            torch.save(
                {
                    "arch": "hybrid_attn_se_large",
                    "algorithm": "pfsp_puct",
                    "run_name": f"{args.run_name}_best",
                    "iter": it,
                    "model_state_dict": model.state_dict(),
                    "total_games": trainer.total_games,
                    "eval": out,
                },
                f"/content/halali-ai/checkpoints/{args.run_name}_best.pt",
            )
            out["new_best"] = True

        hrs = (time.time() - t_global) / 3600.0
        send_ntfy(
            f"A100 Track 6 Large-6.5M iter {it}/{args.iters} ({trainer.total_games} games, {hrs:.1f}h):\n"
            f"- P64 vs EAB-d3: {out['p64_vs_eab3_wr']*100:.1f}% (B={out['p64_vs_eab3_blue']*100:.0f}%/Br={out['p64_vs_eab3_brown']*100:.0f}%)\n"
            f"- P128 vs EAB-d3-V2: {out['p128_vs_v2_wr']*100:.1f}% (B={out['p128_vs_v2_blue']*100:.0f}%/Br={out['p128_vs_v2_brown']*100:.0f}%)\n"
            f"- P128 vs EAB-d4: {out['p128_vs_eab4_wr']*100:.1f}% (B={out['p128_vs_eab4_blue']*100:.0f}%/Br={out['p128_vs_eab4_brown']*100:.0f}%)\n"
            f"- P64 vs PFSP-5A: {out['p64_vs_parent_wr']*100:.1f}% ({out['p64_vs_parent_diff']:+.1f}) | Comp={composite*100:.1f}%",
            title=f"Halali A100 Large-6.5M (iter {it}/{args.iters})",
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
        eval_every=6,
        save_every=6,
    )

    best_path = f"/content/halali-ai/checkpoints/{args.run_name}_best.pt"
    eval_model, _ = load_frozen(best_path if os.path.exists(best_path) else res["checkpoint"], device)

    p64 = NeuralMCTSAgent("Large6M-P64", eval_model, device, mode="puct", num_sims=64)
    p128 = NeuralMCTSAgent("Large6M-P128", eval_model, device, mode="puct", num_sims=128)
    p256 = NeuralMCTSAgent("Large6M-P256", eval_model, device, mode="puct", num_sims=256)
    p512 = NeuralMCTSAgent("Large6M-P512", eval_model, device, mode="puct", num_sims=512)

    gauntlet = [
        ("large_p64_vs_pfsp5a_p64", p64, parent_p64, 25, 68001),
        ("large_p128_vs_pfsp5a_p128", p128, parent_p128, 25, 68051),
        ("large_p64_vs_eab3", p64, eab3, 25, 68101),
        ("large_p128_vs_eab3", p128, eab3, 25, 68201),
        ("large_p128_vs_eab3_v2", p128, eab3_v2, 20, 68301),
        ("large_p256_vs_eab3", p256, eab3, 25, 68401),
        ("large_p256_vs_eab4", p256, eab4, 25, 68501),
        ("large_p512_vs_eab4", p512, eab4, 20, 68601),
    ]
    headline = {}
    print("\n=== Track 6 A100 Large-6.5M Final Gauntlet ===", flush=True)
    for k, a, b, pairs, seed in gauntlet:
        t0 = time.time()
        s, _ = play_batched_duplicate_match(a, b, paired_boards=pairs, seed_offset=seed)
        headline[k] = asdict(s)
        print(
            f"[{k:28s}] {s.a_wins:2d}W-{s.a_draws:2d}D-{s.a_losses:2d}L "
            f"WR={s.a_win_rate:.3f} (B={s.a_blue_wins}/{s.a_blue_draws}/{s.a_blue_losses} "
            f"Br={s.a_brown_wins}/{s.a_brown_draws}/{s.a_brown_losses}) "
            f"diff={s.a_mean_score_diff:+6.2f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    out_json = {
        "args": vars(args),
        "distill_history": distill_hist,
        "distill_eval": distill_eval,
        "checkpoint": res["checkpoint"],
        "best_checkpoint": best_path,
        "history": res["history"],
        "headline": headline,
    }
    os.makedirs("experiments", exist_ok=True)
    with open("experiments/track6_hybrid_large_a100.json", "w") as f:
        json.dump(out_json, f, indent=2)

    send_ntfy(
        f"A100 Track 6 Large-6.5M COMPLETE ({trainer.total_games} PFSP games)!\n"
        f"- P128 vs PFSP-5A: {headline['large_p128_vs_pfsp5a_p128']['a_win_rate']*100:.1f}%\n"
        f"- P128 vs EAB-d3-V2: {headline['large_p128_vs_eab3_v2']['a_win_rate']*100:.1f}%\n"
        f"- P256 vs EAB-d3: {headline['large_p256_vs_eab3']['a_win_rate']*100:.1f}%\n"
        f"- P256 vs EAB-d4: {headline['large_p256_vs_eab4']['a_win_rate']*100:.1f}%\n"
        f"- P512 vs EAB-d4: {headline['large_p512_vs_eab4']['a_win_rate']*100:.1f}%",
        title="Halali A100 Track 6 Complete!",
        tags="trophy",
    )
    print("Saved experiments/track6_hybrid_large_a100.json", flush=True)


if __name__ == "__main__":
    main()
