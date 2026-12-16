#!/usr/bin/env python3
"""Fast batched GPU evaluation of Phase 3 PPO checkpoints (SE-ResNet vs Conv-Transformer)."""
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
from models.networks import build_model, count_parameters


def load_ckpt(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def main():
    os.chdir("/content/halali-ai")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    se_model, se_ckpt = load_ckpt("checkpoints/ppo_se_resnet.pt", device)
    ct_model, ct_ckpt = load_ckpt("checkpoints/ppo_conv_transformer.pt", device)

    results = {
        "models": {
            "ppo_se_resnet": {
                "arch": se_ckpt["arch"],
                "params": count_parameters(se_model),
                "total_games": se_ckpt.get("total_games"),
                "total_plies": se_ckpt.get("total_plies"),
            },
            "ppo_conv_transformer": {
                "arch": ct_ckpt["arch"],
                "params": count_parameters(ct_model),
                "total_games": ct_ckpt.get("total_games"),
                "total_plies": ct_ckpt.get("total_plies"),
            },
        },
        "matchups": {},
    }

    greedy = GreedyCaptureAgent()
    strat = StrategicHeuristicAgent()
    eab2 = ExpectiAlphaBetaAgent(depth=2)

    se_pol = NeuralMCTSAgent("PPO-SEResNet-Policy", se_model, device, mode="policy")
    ct_pol = NeuralMCTSAgent("PPO-ConvTrans-Policy", ct_model, device, mode="policy")
    ct_puct = NeuralMCTSAgent("PPO-ConvTrans-PUCT64", ct_model, device, mode="puct", num_sims=64)
    ct_gumbel = NeuralMCTSAgent("PPO-ConvTrans-Gumbel32", ct_model, device, mode="gumbel", num_sims=32)
    ct_exp1 = NeuralMCTSAgent("PPO-ConvTrans-Expectimax1", ct_model, device, mode="expectimax1")

    matchups = [
        ("se_pol_vs_greedy", se_pol, greedy, 25, 30001),
        ("se_pol_vs_strategic", se_pol, strat, 25, 30001),
        ("se_pol_vs_eab2", se_pol, eab2, 25, 30001),
        ("ct_pol_vs_greedy", ct_pol, greedy, 25, 30001),
        ("ct_pol_vs_strategic", ct_pol, strat, 25, 30001),
        ("ct_pol_vs_eab2", ct_pol, eab2, 25, 30001),
        ("ct_pol_vs_se_pol", ct_pol, se_pol, 30, 31001),
        ("ct_exp1_vs_strategic", ct_exp1, strat, 25, 30001),
        ("ct_exp1_vs_eab2", ct_exp1, eab2, 25, 30001),
        ("ct_puct64_vs_strategic", ct_puct, strat, 25, 30001),
        ("ct_puct64_vs_eab2", ct_puct, eab2, 25, 30001),
        ("ct_gumbel32_vs_strategic", ct_gumbel, strat, 25, 30001),
        ("ct_gumbel32_vs_eab2", ct_gumbel, eab2, 25, 30001),
        ("ct_pol_selfplay_balance", ct_pol, ct_pol, 30, 32001),
    ]

    for key, a, b, pairs, seed in matchups:
        t0 = time.time()
        summary, _ = play_batched_duplicate_match(a, b, paired_boards=pairs, seed_offset=seed)
        dt = time.time() - t0
        results["matchups"][key] = asdict(summary)
        print(
            f"[{key}] {a.name} vs {b.name}: {summary.a_wins}W-{summary.a_draws}D-{summary.a_losses}L "
            f"(WR={summary.a_win_rate:.3f}, Blue={summary.a_blue_wins}W/{summary.a_blue_draws}D/{summary.a_blue_losses}L, "
            f"Brown={summary.a_brown_wins}W/{summary.a_brown_draws}D/{summary.a_brown_losses}L, "
            f"diff={summary.a_mean_score_diff:+.2f}) in {dt:.1f}s",
            flush=True,
        )

    os.makedirs("experiments", exist_ok=True)
    with open("experiments/phase3_ppo.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved experiments/phase3_ppo.json", flush=True)


if __name__ == "__main__":
    main()
