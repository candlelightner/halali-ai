#!/usr/bin/env python3
"""Phase 5A: Matched-Capacity Architecture Showdown (conv_transformer_med vs se_resnet_med vs small).

1. Loads existing data/eab2_1200.npz (157,633 positions from 1,200 ExpectiAB-d2 games).
2. Trains:
   - sup_conv_transformer_med (conv_transformer_med: 6 layers x 128 dim, ~1.4M params, 16 epochs)
   - sup_se_resnet_med (se_resnet_med: 8 blocks x 128 ch, ~2.5M params, 16 epochs)
3. Evaluates ALL 4 supervised models (sup_se_resnet, sup_conv_transformer,
   sup_conv_transformer_med, sup_se_resnet_med) via batched_arena (25 paired boards = 50 games,
   seed_offset=50001):
   - Each model (policy and puct-64) vs ExpectiAB-d2
   - H2H: sup_conv_transformer_med vs sup_se_resnet (policy and puct-64)
   - H2H: sup_se_resnet_med vs sup_conv_transformer_med (policy and puct-64)
4. Saves full results to experiments/phase5a_arch.json.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from agents.neural_mcts import NeuralMCTSAgent
from agents.search_agents import ExpectiAlphaBetaAgent
from eval.arena import GameTelemetry, aggregate_agent_telemetry
from eval.batched_arena import play_batched_duplicate_match
from models.networks import build_model, count_parameters
from training.supervised_pretrain import train_supervised


def load_dataset(path: str) -> Dict[str, np.ndarray]:
    with np.load(path) as f:
        keys = list(f.files)
        ds = {k: f[k] for k in keys}
    print(
        f"[Phase5A] Loaded {path}: keys={keys}, samples={len(ds['actions']):,}",
        flush=True,
    )
    return ds


def load_ckpt(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def run_evaluation(
    save_dir: str,
    out_path: str,
    device_str: str = "cuda",
    eval_boards: int = 25,
    seed_offset: int = 50001,
    resume: bool = False,
) -> Dict[str, Any]:
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    ckpt_specs = [
        ("sup_se_resnet", os.path.join(save_dir, "sup_se_resnet.pt")),
        ("sup_conv_transformer", os.path.join(save_dir, "sup_conv_transformer.pt")),
        ("sup_conv_transformer_med", os.path.join(save_dir, "sup_conv_transformer_med.pt")),
        ("sup_se_resnet_med", os.path.join(save_dir, "sup_se_resnet_med.pt")),
    ]

    models: Dict[str, torch.nn.Module] = {}
    models_info: Dict[str, Any] = {}
    for name, path in ckpt_specs:
        m, ckpt = load_ckpt(path, device)
        models[name] = m
        hist = ckpt.get("history", [])
        models_info[name] = {
            "arch": ckpt["arch"],
            "params": count_parameters(m),
            "num_samples": ckpt.get("num_samples"),
            "final_history": hist[-1] if hist else None,
            "history": hist,
        }
        print(
            f"[Phase5A] Loaded {name}: arch={ckpt['arch']}, params={models_info[name]['params']:,}, "
            f"val_acc={models_info[name]['final_history'].get('val_acc') if models_info[name]['final_history'] else None}",
            flush=True,
        )

    eab2 = ExpectiAlphaBetaAgent(depth=2, name="ExpectiAB-d2")

    agents: Dict[str, NeuralMCTSAgent] = {}
    for name in ("sup_se_resnet", "sup_conv_transformer", "sup_conv_transformer_med", "sup_se_resnet_med"):
        agents[f"{name}_policy"] = NeuralMCTSAgent(
            f"{name}-Policy", models[name], device, mode="policy", temperature=0.0
        )
        agents[f"{name}_puct64"] = NeuralMCTSAgent(
            f"{name}-PUCT64", models[name], device, mode="puct", num_sims=64, temperature=0.0
        )

    matchup_specs: List[Tuple[str, Any, Any, int, int]] = []
    for name in ("sup_se_resnet", "sup_conv_transformer", "sup_conv_transformer_med", "sup_se_resnet_med"):
        matchup_specs.append((f"{name}_policy_vs_eab2", agents[f"{name}_policy"], eab2, eval_boards, seed_offset))
        matchup_specs.append((f"{name}_puct64_vs_eab2", agents[f"{name}_puct64"], eab2, eval_boards, seed_offset))

    # Head-to-head: matched ~1.2-1.4M params (sup_conv_transformer_med vs sup_se_resnet)
    matchup_specs.append(
        ("h2h_ct_med_vs_se_small_policy", agents["sup_conv_transformer_med_policy"], agents["sup_se_resnet_policy"], eval_boards, seed_offset)
    )
    matchup_specs.append(
        ("h2h_ct_med_vs_se_small_puct64", agents["sup_conv_transformer_med_puct64"], agents["sup_se_resnet_puct64"], eval_boards, seed_offset)
    )
    # Head-to-head: med vs med (sup_se_resnet_med vs sup_conv_transformer_med)
    matchup_specs.append(
        ("h2h_se_med_vs_ct_med_policy", agents["sup_se_resnet_med_policy"], agents["sup_conv_transformer_med_policy"], eval_boards, seed_offset)
    )
    matchup_specs.append(
        ("h2h_se_med_vs_ct_med_puct64", agents["sup_se_resnet_med_puct64"], agents["sup_conv_transformer_med_puct64"], eval_boards, seed_offset)
    )

    matchups: Dict[str, Any] = {}
    all_games: List[GameTelemetry] = []
    if resume and os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        matchups = prev.get("matchups", {})
        print(f"[Resume] Loaded {len(matchups)} existing matchups from {out_path}", flush=True)

    print(f"\n=== Phase 5A Batched Evaluation (device={device}, seed_offset={seed_offset}) ===", flush=True)
    for key, a, b, pairs, s_off in matchup_specs:
        if key in matchups:
            print(f"[{key}] skipped (already in {out_path})", flush=True)
            continue
        t0 = time.perf_counter()
        summary, games = play_batched_duplicate_match(a, b, paired_boards=pairs, seed_offset=s_off)
        dt = time.perf_counter() - t0
        d = asdict(summary)
        d["elapsed_sec"] = round(dt, 2)
        matchups[key] = d
        all_games.extend(games)
        print(
            f"[{key}] {a.name} vs {b.name}: {summary.a_wins}W-{summary.a_draws}D-{summary.a_losses}L "
            f"(WR={summary.a_win_rate:.3f}, B={summary.a_blue_wins}/{summary.a_blue_draws}/{summary.a_blue_losses}, "
            f"Br={summary.a_brown_wins}/{summary.a_brown_draws}/{summary.a_brown_losses}, "
            f"diff={summary.a_mean_score_diff:+.2f}) in {dt:.1f}s",
            flush=True,
        )
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "phase": "5A_architecture_showdown",
                    "models": models_info,
                    "matchups": matchups,
                },
                f,
                indent=2,
            )

    tracked = sorted(set([g.blue_name for g in all_games] + [g.brown_name for g in all_games]))
    telemetry = aggregate_agent_telemetry(tracked, all_games) if all_games else {}

    payload = {
        "phase": "5A_architecture_showdown",
        "eval_boards": eval_boards,
        "seed_offset": seed_offset,
        "models": models_info,
        "matchups": matchups,
        "agent_telemetry": telemetry,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] Phase 5A report -> {out_path}", flush=True)
    return payload


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["all", "ct_med", "se_med", "eval"],
    )
    p.add_argument("--data-path", type=str, default=os.path.join(ROOT_DIR, "data", "eab2_1200.npz"))
    p.add_argument("--save-dir", type=str, default=os.path.join(ROOT_DIR, "checkpoints"))
    p.add_argument("--out", type=str, default=os.path.join(ROOT_DIR, "experiments", "phase5a_arch.json"))
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--eval-boards", type=int, default=25)
    p.add_argument("--seed-offset", type=int, default=50001)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=142)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    os.chdir(ROOT_DIR)

    if args.mode in ("all", "ct_med", "se_med"):
        ds = load_dataset(args.data_path)
        if args.mode in ("all", "ct_med"):
            train_supervised(
                ds,
                arch="conv_transformer_med",
                save_dir=args.save_dir,
                run_name="sup_conv_transformer_med",
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device=args.device,
                seed=args.seed,
            )
        if args.mode in ("all", "se_med"):
            train_supervised(
                ds,
                arch="se_resnet_med",
                save_dir=args.save_dir,
                run_name="sup_se_resnet_med",
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device=args.device,
                seed=args.seed + 1,
            )

    if args.mode in ("all", "eval"):
        run_evaluation(
            save_dir=args.save_dir,
            out_path=args.out,
            device_str=args.device,
            eval_boards=args.eval_boards,
            seed_offset=args.seed_offset,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()
