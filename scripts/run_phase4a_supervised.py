#!/usr/bin/env python3
"""Phase 4A: Supervised Distillation from ExpectiAB-d2 Teacher (SE-ResNet vs Conv-Transformer).

1. Generates 1,200 teacher games (~150k-160k positions) using ExpectiAlphaBetaAgent(depth=2)
   with epsilon_random=0.05 via ProcessPoolExecutor(max_workers=2), saving to data/eab2_1200.npz.
2. Trains sup_se_resnet (se_resnet_small) and sup_conv_transformer (conv_transformer_small)
   for 14 epochs (batch_size=256, lr=1.5e-3, vectorized 8x D4 symmetry).
3. Evaluates both models (policy, gumbel-32, puct-64) vs StrategicHeuristic and ExpectiAB-d2
   (25 paired boards = 50 games each, seed_offset=40001) plus head-to-head (policy & gumbel-32,
   30 paired boards = 60 games each) using batched_arena.
4. Saves full results to experiments/phase4a_supervised.json.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import multiprocessing
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from agents.baselines import StrategicHeuristicAgent
from agents.neural_mcts import NeuralMCTSAgent
from agents.search_agents import ExpectiAlphaBetaAgent
from eval.arena import GameTelemetry, aggregate_agent_telemetry
from eval.batched_arena import play_batched_duplicate_match
from models.networks import build_model, count_parameters
from training.supervised_pretrain import generate_teacher_dataset, train_supervised


def _teacher_worker(task: Tuple[int, int, float, int]) -> Dict[str, np.ndarray]:
    """Top-level worker for spawn-safe parallel teacher game generation."""
    worker_id, num_games, eps, seed = task
    teacher = ExpectiAlphaBetaAgent(depth=2, name=f"ExpectiAB-d2-w{worker_id}")
    return generate_teacher_dataset(
        teacher,
        num_games=num_games,
        seed=seed,
        epsilon_random=eps,
    )


def generate_and_save_dataset(
    out_path: str,
    num_games: int = 1200,
    epsilon_random: float = 0.05,
    workers: int = 2,
    seed: int = 4200,
) -> Dict[str, np.ndarray]:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    t0 = time.time()
    print(
        f"[Phase4A] Generating {num_games} ExpectiAB-d2 games (eps={epsilon_random}, workers={workers})...",
        flush=True,
    )

    if workers <= 1:
        teacher = ExpectiAlphaBetaAgent(depth=2)
        ds = generate_teacher_dataset(teacher, num_games=num_games, seed=seed, epsilon_random=epsilon_random)
    else:
        per_w = [num_games // workers] * workers
        for i in range(num_games % workers):
            per_w[i] += 1
        tasks = [(i, per_w[i], epsilon_random, seed + i * 10007) for i in range(workers) if per_w[i] > 0]
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=len(tasks), mp_context=ctx) as ex:
            parts = list(ex.map(_teacher_worker, tasks))
        ds = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0].keys()}

    dt = time.time() - t0
    np.savez_compressed(out_path, **ds)
    print(
        f"[Phase4A] Generated {len(ds['actions']):,} positions from {num_games} games in {dt:.1f}s -> {out_path}",
        flush=True,
    )
    return ds


def load_dataset(path: str) -> Dict[str, np.ndarray]:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def load_ckpt(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def run_evaluation(
    se_ckpt_path: str,
    ct_ckpt_path: str,
    device_str: str = "cuda",
    eval_boards: int = 25,
    h2h_boards: int = 30,
    seed_offset: int = 40001,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    se_model, se_ckpt = load_ckpt(se_ckpt_path, device)
    ct_model, ct_ckpt = load_ckpt(ct_ckpt_path, device)

    models_info = {
        "sup_se_resnet": {
            "arch": se_ckpt["arch"],
            "params": count_parameters(se_model),
            "num_samples": se_ckpt.get("num_samples"),
            "final_history": se_ckpt.get("history", [])[-1] if se_ckpt.get("history") else None,
            "history": se_ckpt.get("history", []),
        },
        "sup_conv_transformer": {
            "arch": ct_ckpt["arch"],
            "params": count_parameters(ct_model),
            "num_samples": ct_ckpt.get("num_samples"),
            "final_history": ct_ckpt.get("history", [])[-1] if ct_ckpt.get("history") else None,
            "history": ct_ckpt.get("history", []),
        },
    }

    strat = StrategicHeuristicAgent(name="StrategicHeuristic")
    eab2 = ExpectiAlphaBetaAgent(depth=2, name="ExpectiAB-d2")

    agents = {
        "sup_se_policy": NeuralMCTSAgent("Sup-SEResNet-Policy", se_model, device, mode="policy", temperature=0.0),
        "sup_se_gumbel32": NeuralMCTSAgent("Sup-SEResNet-Gumbel32", se_model, device, mode="gumbel", num_sims=32, temperature=0.0),
        "sup_se_puct64": NeuralMCTSAgent("Sup-SEResNet-PUCT64", se_model, device, mode="puct", num_sims=64, temperature=0.0),
        "sup_ct_policy": NeuralMCTSAgent("Sup-ConvTrans-Policy", ct_model, device, mode="policy", temperature=0.0),
        "sup_ct_gumbel32": NeuralMCTSAgent("Sup-ConvTrans-Gumbel32", ct_model, device, mode="gumbel", num_sims=32, temperature=0.0),
        "sup_ct_puct64": NeuralMCTSAgent("Sup-ConvTrans-PUCT64", ct_model, device, mode="puct", num_sims=64, temperature=0.0),
    }

    matchup_specs = [
        ("sup_se_policy_vs_strategic", agents["sup_se_policy"], strat, eval_boards, seed_offset),
        ("sup_se_policy_vs_eab2", agents["sup_se_policy"], eab2, eval_boards, seed_offset),
        ("sup_se_gumbel32_vs_strategic", agents["sup_se_gumbel32"], strat, eval_boards, seed_offset),
        ("sup_se_gumbel32_vs_eab2", agents["sup_se_gumbel32"], eab2, eval_boards, seed_offset),
        ("sup_se_puct64_vs_strategic", agents["sup_se_puct64"], strat, eval_boards, seed_offset),
        ("sup_se_puct64_vs_eab2", agents["sup_se_puct64"], eab2, eval_boards, seed_offset),
        ("sup_ct_policy_vs_strategic", agents["sup_ct_policy"], strat, eval_boards, seed_offset),
        ("sup_ct_policy_vs_eab2", agents["sup_ct_policy"], eab2, eval_boards, seed_offset),
        ("sup_ct_gumbel32_vs_strategic", agents["sup_ct_gumbel32"], strat, eval_boards, seed_offset),
        ("sup_ct_gumbel32_vs_eab2", agents["sup_ct_gumbel32"], eab2, eval_boards, seed_offset),
        ("sup_ct_puct64_vs_strategic", agents["sup_ct_puct64"], strat, eval_boards, seed_offset),
        ("sup_ct_puct64_vs_eab2", agents["sup_ct_puct64"], eab2, eval_boards, seed_offset),
        ("h2h_ct_vs_se_policy", agents["sup_ct_policy"], agents["sup_se_policy"], h2h_boards, seed_offset),
        ("h2h_ct_vs_se_gumbel32", agents["sup_ct_gumbel32"], agents["sup_se_gumbel32"], h2h_boards, seed_offset),
    ]

    matchups: Dict[str, Any] = {}
    all_games: List[GameTelemetry] = []
    print(f"\n=== Phase 4A Batched Evaluation (device={device}, seed_offset={seed_offset}) ===", flush=True)

    for key, a, b, pairs, s_off in matchup_specs:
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

    tracked = sorted(set([g.blue_name for g in all_games] + [g.brown_name for g in all_games]))
    telemetry = aggregate_agent_telemetry(tracked, all_games)
    return models_info, {"matchups": matchups, "agent_telemetry": telemetry}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-path", type=str, default=os.path.join(ROOT_DIR, "data", "eab2_1200.npz"))
    p.add_argument("--save-dir", type=str, default=os.path.join(ROOT_DIR, "checkpoints"))
    p.add_argument("--out", type=str, default=os.path.join(ROOT_DIR, "experiments", "phase4a_supervised.json"))
    p.add_argument("--num-games", type=int, default=1200)
    p.add_argument("--epsilon-random", type=float, default=0.05)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--eval-boards", type=int, default=25)
    p.add_argument("--h2h-boards", type=int, default=30)
    p.add_argument("--seed-offset", type=int, default=40001)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reuse-data", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    args = p.parse_args()

    os.chdir(ROOT_DIR)
    se_ckpt_path = os.path.join(args.save_dir, "sup_se_resnet.pt")
    ct_ckpt_path = os.path.join(args.save_dir, "sup_conv_transformer.pt")

    dataset_info: Dict[str, Any] = {}
    if not args.eval_only:
        if args.reuse_data and os.path.exists(args.data_path):
            print(f"[Phase4A] Loading existing dataset from {args.data_path}", flush=True)
            ds = load_dataset(args.data_path)
        else:
            ds = generate_and_save_dataset(
                args.data_path,
                num_games=args.num_games,
                epsilon_random=args.epsilon_random,
                workers=args.workers,
                seed=args.seed * 100,
            )
        dataset_info = {
            "path": args.data_path,
            "num_games": args.num_games,
            "num_positions": int(len(ds["actions"])),
            "epsilon_random": args.epsilon_random,
        }

        train_supervised(
            ds,
            arch="se_resnet_small",
            save_dir=args.save_dir,
            run_name="sup_se_resnet",
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=args.device,
            seed=args.seed,
        )
        train_supervised(
            ds,
            arch="conv_transformer_small",
            save_dir=args.save_dir,
            run_name="sup_conv_transformer",
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=args.device,
            seed=args.seed + 1,
        )
    elif os.path.exists(args.data_path):
        ds = load_dataset(args.data_path)
        dataset_info = {
            "path": args.data_path,
            "num_games": args.num_games,
            "num_positions": int(len(ds["actions"])),
            "epsilon_random": args.epsilon_random,
        }

    models_info, eval_res = run_evaluation(
        se_ckpt_path,
        ct_ckpt_path,
        device_str=args.device,
        eval_boards=args.eval_boards,
        h2h_boards=args.h2h_boards,
        seed_offset=args.seed_offset,
    )

    payload = {
        "phase": "4A_supervised_distillation",
        "config": vars(args),
        "dataset": dataset_info,
        "models": models_info,
        **eval_res,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] Phase 4A report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
