#!/usr/bin/env python3
"""Track 5: AlphaStar-Style PFSP League + Diversified Opening AlphaZero Scaling.

Targets the #1 remaining Elo bottleneck identified across Tracks 1-4:
  - Brown already beats ExpectiAB-d4 90% (13W-1D-1L), while Blue lagged at 40-50%.
  - Pure self-play inbred slightly against unseen heuristic geometries (ExpectiAB-d3-V2).

Keeps ALL classical verifiers (`ExpectiAB-d3`, `ExpectiAB-d3-V2`, `ExpectiAB-d4`)
100% HELD OUT (unseen during training!) while training against a diverse PFSP neural
league (`Gen-1`, `Gen-2 SE-ResNet`, `Track-2 Hybrid`, `Track-3 Alien Tabula-Rasa`,
`Track-4 Gen-3 Contempt`, plus newly promoted Track-5 snapshots) + 15% randomized
openings + anti-draw contempt.

Tracks explicit Blue WR vs Brown WR on every eval so we can observe scaling until
diminishing returns!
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
from training.pfsp_az_trainer import PFSPAlphaZeroTrainer


def load_frozen(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    m = build_model(ckpt["arch"]).to(device).eval()
    m.load_state_dict(ckpt["model_state_dict"])
    for p in m.parameters():
        p.requires_grad_(False)
    return m, ckpt["arch"]


def color_wr(wins: int, draws: int, losses: int) -> float:
    tot = wins + draws + losses
    return (wins + 0.5 * draws) / max(1, tot)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init-ckpt", required=True)
    p.add_argument("--iters", type=int, default=24)
    p.add_argument("--games-per-iter", type=int, default=256)
    p.add_argument("--parallel-games", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--full-sims", type=int, default=160)
    p.add_argument("--fast-sims", type=int, default=40)
    p.add_argument("--steps-per-iter", type=int, default=200)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--eta-min", type=float, default=1.5e-5)
    p.add_argument("--league-frac", type=float, default=0.40)
    p.add_argument("--rand-open-prob", type=float, default=0.15)
    p.add_argument("--draw-contempt", type=float, default=0.25)
    p.add_argument("--temp-late", type=float, default=0.12)
    p.add_argument("--eval-every", type=int, default=6)
    p.add_argument("--run-name", default="pfsp_league_s5a")
    p.add_argument("--out-json", default="experiments/track5_pfsp_league.json")
    p.add_argument("--seed", type=int, default=50501)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parent_model, arch = load_frozen(args.init_ckpt, device)
    parent_p64 = NeuralMCTSAgent("Parent-P64", parent_model, device, mode="puct", num_sims=64)
    parent_p128 = NeuralMCTSAgent("Parent-P128", parent_model, device, mode="puct", num_sims=128)

    # Strictly held-out unseen classical verifiers!
    eab3 = ExpectiAlphaBetaAgent(depth=3)
    eab3_v2 = ExpectiAlphaBetaAgent(depth=3, eval_mode=1)
    eab4 = ExpectiAlphaBetaAgent(depth=4)

    league_specs = [
        ("Gen1-SE", "/content/halali-ai/checkpoints/halali_champion.pt", 64),
        ("Gen2-SE", "/content/halali-ai/checkpoints/champion_gen2_best.pt", 64),
        ("Track2-Hybrid", "/content/halali-ai/checkpoints/hybrid_attn_se_best.pt", 64),
        ("Track3-Tabula", "/content/halali-ai/checkpoints/tabula_rasa_best.pt", 64),
        ("Track4-Gen3", "/content/halali-ai/checkpoints/champion_gen3_best.pt", 64),
        ("Track5A-PFSP", "/content/halali-ai/checkpoints/pfsp_league_s5a_best.pt", 80),
    ]

    has_fate = "hybrid" in arch
    trainer = PFSPAlphaZeroTrainer(
        arch=arch,
        algorithm="puct",
        device=str(device),
        num_parallel_games=args.parallel_games,
        full_sims=args.full_sims,
        fast_sims=args.fast_sims,
        full_search_prob=0.45,
        c_puct=1.5,
        lr=args.lr,
        eta_min=args.eta_min,
        weight_decay=1e-4,
        batch_size=args.batch_size,
        replay_size=500_000,
        seed=args.seed,
        init_checkpoint=args.init_ckpt,
        temp_drop_ply=12,
        temp_early=0.60,
        temp_late=args.temp_late,
        dirichlet_eps=0.14,
        value_blend=0.25,
        fate_loss_weight=0.25 if has_fate else 0.0,
        policy_prune_eps=0.015,
        draw_contempt=args.draw_contempt,
        league_specs=league_specs,
        league_fraction=args.league_frac,
        rand_open_prob=args.rand_open_prob,
        snapshot_every=6,
        max_snapshots=4,
    )

    best_score = -1.0
    t_start = time.time()

    def eval_cb(model, it):
        nonlocal best_score
        model.eval()
        out = {}

        p64 = NeuralMCTSAgent(f"PFSP-i{it}-P64", model, device, mode="puct", num_sims=64)
        p128 = NeuralMCTSAgent(f"PFSP-i{it}-P128", model, device, mode="puct", num_sims=128)

        s_d3, _ = play_batched_duplicate_match(p64, eab3, paired_boards=20, seed_offset=55001)
        s_v2, _ = play_batched_duplicate_match(p128, eab3_v2, paired_boards=15, seed_offset=55101)
        s_par, _ = play_batched_duplicate_match(p64, parent_p64, paired_boards=20, seed_offset=55201)
        s_d4, _ = play_batched_duplicate_match(p128, eab4, paired_boards=12, seed_offset=55301)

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

        # Balanced multi-verifier composite (rewards beating d3, d3-V2, d4, AND parent!)
        composite = (
            0.25 * s_d3.a_win_rate
            + 0.25 * s_v2.a_win_rate
            + 0.25 * s_d4.a_win_rate
            + 0.25 * s_par.a_win_rate
        )
        out["composite"] = round(composite, 4)
        if composite > best_score:
            best_score = composite
            torch.save(
                {
                    "arch": arch,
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

        hrs = (time.time() - t_start) / 3600.0
        send_ntfy(
            f"Track 5 PFSP League ({args.run_name}) iter {it}/{args.iters} ({trainer.total_games} games, {hrs:.1f}h):\n"
            f"- P64 vs EAB-d3: {out['p64_vs_eab3_wr']*100:.1f}% (B={out['p64_vs_eab3_blue']*100:.0f}% / Br={out['p64_vs_eab3_brown']*100:.0f}%)\n"
            f"- P128 vs EAB-d3-V2: {out['p128_vs_v2_wr']*100:.1f}% (B={out['p128_vs_v2_blue']*100:.0f}% / Br={out['p128_vs_v2_brown']*100:.0f}%)\n"
            f"- P128 vs EAB-d4: {out['p128_vs_eab4_wr']*100:.1f}% (B={out['p128_vs_eab4_blue']*100:.0f}% / Br={out['p128_vs_eab4_brown']*100:.0f}%)\n"
            f"- P64 vs Parent: {out['p64_vs_parent_wr']*100:.1f}% ({out['p64_vs_parent_diff']:+.1f}) | Comp={composite*100:.1f}%",
            title=f"Halali PFSP League (iter {it}/{args.iters})",
            tags="crossed_swords",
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

    p64 = NeuralMCTSAgent(f"{args.run_name}-P64", eval_model, device, mode="puct", num_sims=64)
    p128 = NeuralMCTSAgent(f"{args.run_name}-P128", eval_model, device, mode="puct", num_sims=128)
    p256 = NeuralMCTSAgent(f"{args.run_name}-P256", eval_model, device, mode="puct", num_sims=256)

    gauntlet = [
        ("pfsp_p64_vs_parent_p64", p64, parent_p64, 25, 56001),
        ("pfsp_p128_vs_parent_p128", p128, parent_p128, 25, 56051),
        ("pfsp_p64_vs_eab3", p64, eab3, 25, 56101),
        ("pfsp_p128_vs_eab3", p128, eab3, 25, 56201),
        ("pfsp_p128_vs_eab3_v2", p128, eab3_v2, 20, 56301),
        ("pfsp_p256_vs_eab3", p256, eab3, 20, 56401),
        ("pfsp_p256_vs_eab4", p256, eab4, 20, 56501),
    ]
    headline = {}
    print(f"\n=== Track 5 PFSP League ({args.run_name}) Final Gauntlet ===", flush=True)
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

    league_summary = [
        {
            "name": m.name,
            "arch": m.arch,
            "learner_wr_as_blue": round(m.learner_wr_as_blue, 4),
            "learner_wr_as_brown": round(m.learner_wr_as_brown, 4),
            "games_as_blue": m.games_as_blue,
            "games_as_brown": m.games_as_brown,
        }
        for m in trainer.league
    ]

    out_json = {
        "args": vars(args),
        "arch": arch,
        "checkpoint": res["checkpoint"],
        "best_checkpoint": best_path,
        "league_summary": league_summary,
        "history": res["history"],
        "headline": headline,
    }
    os.makedirs(os.path.dirname(args.out_json) or "experiments", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out_json, f, indent=2)

    send_ntfy(
        f"Track 5 PFSP League ({args.run_name}) COMPLETE ({trainer.total_games} games)!\n"
        f"- P128 vs Parent: {headline['pfsp_p128_vs_parent_p128']['a_win_rate']*100:.1f}%\n"
        f"- P64 vs EAB-d3: {headline['pfsp_p64_vs_eab3']['a_win_rate']*100:.1f}%\n"
        f"- P128 vs EAB-d3: {headline['pfsp_p128_vs_eab3']['a_win_rate']*100:.1f}%\n"
        f"- P128 vs EAB-d3-V2: {headline['pfsp_p128_vs_eab3_v2']['a_win_rate']*100:.1f}%\n"
        f"- P256 vs EAB-d3: {headline['pfsp_p256_vs_eab3']['a_win_rate']*100:.1f}%\n"
        f"- P256 vs EAB-d4: {headline['pfsp_p256_vs_eab4']['a_win_rate']*100:.1f}%",
        title=f"Halali Track 5 ({args.run_name}) Done!",
        tags="trophy",
    )
    print(f"Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
