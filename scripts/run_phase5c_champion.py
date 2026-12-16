#!/usr/bin/env python3
"""Phase 5C: Grand Champion Scaling Run — se_resnet_med (2.65M) + Chance-Node AlphaZero (PUCT-80).

Builds on our winning Phase 5A architecture (`sup_se_resnet_med`, already 56% WR vs ExpectiAB-d2)
and our winning Phase 5B RL fine-tuning algorithm (Chance-Node PUCT + Playout Cap Randomization
with C++17 FastBatchedChanceMCTS and vectorized 8x D4 symmetry).
"""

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
from training.az_trainer import AlphaZeroTrainer


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eab2 = ExpectiAlphaBetaAgent(depth=2)
    eab3 = ExpectiAlphaBetaAgent(depth=3)

    trainer = AlphaZeroTrainer(
        arch="se_resnet_med",
        algorithm="puct",
        device=str(device),
        num_parallel_games=64,
        full_sims=80,
        fast_sims=24,
        full_search_prob=0.45,
        c_puct=1.5,
        lr=2.5e-4,
        weight_decay=1e-4,
        batch_size=256,
        replay_size=180_000,
        seed=555,
        init_checkpoint="/content/halali-ai/checkpoints/sup_se_resnet_med.pt",
        temp_drop_ply=12,
        temp_early=0.65,
        temp_late=0.15,
        dirichlet_eps=0.15,
    )

    def eval_cb(model, it):
        model.eval()
        out = {}
        pol_agent = NeuralMCTSAgent(f"Champ-i{it}-Pol", model, device, mode="policy")
        s_pol, _ = play_batched_duplicate_match(pol_agent, eab2, paired_boards=15, seed_offset=55001)
        out["pol_vs_eab2_wr"] = round(s_pol.a_win_rate, 4)
        out["pol_vs_eab2_diff"] = round(s_pol.a_mean_score_diff, 2)
        out["pol_vs_eab2_wdl"] = [s_pol.a_wins, s_pol.a_draws, s_pol.a_losses]

        if it in (10, 20):
            p64 = NeuralMCTSAgent(f"Champ-i{it}-PUCT64", model, device, mode="puct", num_sims=64)
            s_p64, _ = play_batched_duplicate_match(p64, eab2, paired_boards=20, seed_offset=55101)
            out["puct64_vs_eab2_wr"] = round(s_p64.a_win_rate, 4)
            out["puct64_vs_eab2_diff"] = round(s_p64.a_mean_score_diff, 2)
            out["puct64_vs_eab2_wdl"] = [s_p64.a_wins, s_p64.a_draws, s_p64.a_losses]
        return out

    res = trainer.train(
        num_iters=20,
        games_per_iter=64,
        train_steps_per_iter=90,
        save_dir="/content/halali-ai/checkpoints",
        run_name="halali_champion",
        eval_callback=eval_cb,
        eval_every=5,
    )

    # Final headline check against ExpectiAB-d2 and ExpectiAB-d3 with PUCT-128
    trainer.model.eval()
    champ_p128 = NeuralMCTSAgent("Champion-PUCT128", trainer.model, device, mode="puct", num_sims=128)
    print("\n=== Champion Final Headline Eval (PUCT-128) ===", flush=True)
    t0 = time.time()
    s_d2, _ = play_batched_duplicate_match(champ_p128, eab2, paired_boards=25, seed_offset=56001)
    print(
        f"[Champ-PUCT128 vs ExpectiAB-d2] {s_d2.a_wins}W-{s_d2.a_draws}D-{s_d2.a_losses}L "
        f"(WR={s_d2.a_win_rate:.3f}, B={s_d2.a_blue_wins}/{s_d2.a_blue_draws}/{s_d2.a_blue_losses}, "
        f"Br={s_d2.a_brown_wins}/{s_d2.a_brown_draws}/{s_d2.a_brown_losses}, "
        f"diff={s_d2.a_mean_score_diff:+.2f}) in {time.time()-t0:.1f}s",
        flush=True,
    )

    t0 = time.time()
    s_d3, _ = play_batched_duplicate_match(champ_p128, eab3, paired_boards=20, seed_offset=56101)
    print(
        f"[Champ-PUCT128 vs ExpectiAB-d3] {s_d3.a_wins}W-{s_d3.a_draws}D-{s_d3.a_losses}L "
        f"(WR={s_d3.a_win_rate:.3f}, B={s_d3.a_blue_wins}/{s_d3.a_blue_draws}/{s_d3.a_blue_losses}, "
        f"Br={s_d3.a_brown_wins}/{s_d3.a_brown_draws}/{s_d3.a_brown_losses}, "
        f"diff={s_d3.a_mean_score_diff:+.2f}) in {time.time()-t0:.1f}s",
        flush=True,
    )

    out_json = {
        "checkpoint": res["checkpoint"],
        "history": res["history"],
        "headline_eval": {
            "champ_puct128_vs_eab2": asdict(s_d2),
            "champ_puct128_vs_eab3": asdict(s_d3),
        },
    }
    os.makedirs("experiments", exist_ok=True)
    with open("experiments/phase5c_champion.json", "w") as f:
        json.dump(out_json, f, indent=2)
    print("Saved experiments/phase5c_champion.json", flush=True)


if __name__ == "__main__":
    main()
