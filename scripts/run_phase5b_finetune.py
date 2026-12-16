#!/usr/bin/env python3
"""Phase 5B: Fine-Tuning Paradigm Showdown (Supervised->PUCT, Supervised->Gumbel, PPO->Gumbel).

Supports CLI --mode:
  sup_puct   : Warm-start se_resnet_small from sup_se_resnet.pt -> Chance-PUCT (14 iters x 64 games = 896 games)
  sup_gumbel : Warm-start se_resnet_small from sup_se_resnet.pt -> Gumbel AlphaZero (16 iters x 64 games = 1024 games)
  ppo_gumbel : Warm-start conv_transformer_small from ppo_conv_transformer.pt -> Gumbel AlphaZero (14 iters x 64 games = 896 games)
  eval       : Full batched evaluation (25 paired boards = 50 games/matchup, seed_offset=51001) -> experiments/phase5b_finetune.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from agents.baselines import GreedyCaptureAgent
from agents.neural_mcts import NeuralMCTSAgent
from agents.search_agents import ExpectiAlphaBetaAgent
from eval.arena import GameTelemetry, aggregate_agent_telemetry
from eval.batched_arena import play_batched_duplicate_match
from models.networks import build_model, count_parameters
from training.az_trainer import AlphaZeroTrainer


def make_finetune_eval_callback(
    run_name: str,
    device: torch.device,
    total_iters: int,
    final_search_mode: str = "puct",
    final_search_sims: int = 64,
    include_greedy: bool = False,
    paired_boards: int = 15,
    seed_offset: int = 51501,
):
    eab2 = ExpectiAlphaBetaAgent(depth=2, name="ExpectiAB-d2")
    greedy = GreedyCaptureAgent(name="GreedyCapture") if include_greedy else None

    def _callback(model: torch.nn.Module, it: int) -> Dict[str, Any]:
        was_training = model.training
        model.eval()
        res: Dict[str, Any] = {}

        pol_agent = NeuralMCTSAgent(f"{run_name}-Policy", model, device, mode="policy", temperature=0.0)
        if greedy is not None:
            sg, _ = play_batched_duplicate_match(
                pol_agent, greedy, paired_boards=paired_boards, seed_offset=seed_offset
            )
            res["policy_vs_greedy_wr"] = round(sg.a_win_rate, 4)
            res["policy_vs_greedy_wdl"] = [sg.a_wins, sg.a_draws, sg.a_losses]
            res["policy_vs_greedy_diff"] = round(sg.a_mean_score_diff, 2)

        se, _ = play_batched_duplicate_match(
            pol_agent, eab2, paired_boards=paired_boards, seed_offset=seed_offset
        )
        res["policy_vs_eab2_wr"] = round(se.a_win_rate, 4)
        res["policy_vs_eab2_wdl"] = [se.a_wins, se.a_draws, se.a_losses]
        res["policy_vs_eab2_diff"] = round(se.a_mean_score_diff, 2)

        if it == total_iters:
            sr_agent = NeuralMCTSAgent(
                f"{run_name}-{final_search_mode}{final_search_sims}",
                model,
                device,
                mode=final_search_mode,
                num_sims=final_search_sims,
                temperature=0.0,
            )
            ss, _ = play_batched_duplicate_match(
                sr_agent, eab2, paired_boards=paired_boards, seed_offset=seed_offset
            )
            res[f"{final_search_mode}{final_search_sims}_vs_eab2_wr"] = round(ss.a_win_rate, 4)
            res[f"{final_search_mode}{final_search_sims}_vs_eab2_wdl"] = [ss.a_wins, ss.a_draws, ss.a_losses]
            res[f"{final_search_mode}{final_search_sims}_vs_eab2_diff"] = round(ss.a_mean_score_diff, 2)

        if was_training:
            model.train()
        return res

    return _callback


def run_sup_puct(args: argparse.Namespace) -> Dict[str, Any]:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    init_ckpt = os.path.join(args.save_dir, "sup_se_resnet.pt")
    num_iters = 14
    trainer = AlphaZeroTrainer(
        arch="se_resnet_small",
        algorithm="puct",
        device=args.device,
        num_parallel_games=64,
        full_sims=64,
        fast_sims=20,
        full_search_prob=0.40,
        lr=3e-4,
        batch_size=256,
        replay_size=150_000,
        seed=args.seed,
        init_checkpoint=init_ckpt,
        temp_drop_ply=12,
        temp_early=0.7,
        temp_late=0.2,
        dirichlet_eps=0.15,
    )
    cb = make_finetune_eval_callback(
        run_name="sup_to_puct_se",
        device=device,
        total_iters=num_iters,
        final_search_mode="puct",
        final_search_sims=64,
        include_greedy=False,
        paired_boards=15,
    )
    res = trainer.train(
        num_iters=num_iters,
        games_per_iter=64,
        train_steps_per_iter=80,
        save_dir=args.save_dir,
        run_name="sup_to_puct_se",
        eval_callback=cb,
        eval_every=4,
    )
    _save_history(args.out_dir, "sup_to_puct_se", trainer, res["history"])
    return res


def run_sup_gumbel(args: argparse.Namespace) -> Dict[str, Any]:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    init_ckpt = os.path.join(args.save_dir, "sup_se_resnet.pt")
    num_iters = 16
    trainer = AlphaZeroTrainer(
        arch="se_resnet_small",
        algorithm="gumbel",
        device=args.device,
        num_parallel_games=64,
        gumbel_sims=32,
        gumbel_m=8,
        lr=3e-4,
        batch_size=256,
        replay_size=150_000,
        seed=args.seed + 10,
        init_checkpoint=init_ckpt,
    )
    cb = make_finetune_eval_callback(
        run_name="sup_to_gumbel_se",
        device=device,
        total_iters=num_iters,
        final_search_mode="puct",
        final_search_sims=64,
        include_greedy=False,
        paired_boards=15,
    )
    res = trainer.train(
        num_iters=num_iters,
        games_per_iter=64,
        train_steps_per_iter=80,
        save_dir=args.save_dir,
        run_name="sup_to_gumbel_se",
        eval_callback=cb,
        eval_every=4,
    )
    _save_history(args.out_dir, "sup_to_gumbel_se", trainer, res["history"])
    return res


def run_ppo_gumbel(args: argparse.Namespace) -> Dict[str, Any]:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    init_ckpt = os.path.join(args.save_dir, "ppo_conv_transformer.pt")
    num_iters = 14
    trainer = AlphaZeroTrainer(
        arch="conv_transformer_small",
        algorithm="gumbel",
        device=args.device,
        num_parallel_games=64,
        gumbel_sims=32,
        gumbel_m=8,
        lr=5e-4,
        batch_size=256,
        replay_size=150_000,
        seed=args.seed + 20,
        init_checkpoint=init_ckpt,
    )
    cb = make_finetune_eval_callback(
        run_name="ppo_to_gumbel_ct",
        device=device,
        total_iters=num_iters,
        final_search_mode="puct",
        final_search_sims=64,
        include_greedy=True,
        paired_boards=15,
    )
    res = trainer.train(
        num_iters=num_iters,
        games_per_iter=64,
        train_steps_per_iter=80,
        save_dir=args.save_dir,
        run_name="ppo_to_gumbel_ct",
        eval_callback=cb,
        eval_every=4,
    )
    _save_history(args.out_dir, "ppo_to_gumbel_ct", trainer, res["history"])
    return res


def _save_history(out_dir: str, run_name: str, trainer: AlphaZeroTrainer, history: List[Dict]):
    os.makedirs(out_dir, exist_ok=True)
    hist_path = os.path.join(out_dir, f"{run_name}_history.json")
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "run_name": run_name,
                "arch": trainer.arch,
                "algorithm": trainer.algorithm,
                "total_games": trainer.total_games,
                "total_samples": trainer.total_samples,
                "history": history,
            },
            f,
            indent=2,
        )
    print(f"[Saved] Training history -> {hist_path}", flush=True)


def load_ckpt(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def run_evaluation(args: argparse.Namespace) -> Dict[str, Any]:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    ckpt_names = [
        "sup_se_resnet",
        "sup_to_puct_se",
        "sup_to_gumbel_se",
        "ppo_conv_transformer",
        "ppo_to_gumbel_ct",
    ]
    models: Dict[str, torch.nn.Module] = {}
    models_info: Dict[str, Any] = {}

    for name in ckpt_names:
        path = os.path.join(args.save_dir, f"{name}.pt")
        m, ckpt = load_ckpt(path, device)
        models[name] = m
        hist = ckpt.get("history", [])
        models_info[name] = {
            "arch": ckpt["arch"],
            "algorithm": ckpt.get("algorithm", "ppo" if "ppo_" in name and "gumbel" not in name else "supervised"),
            "params": count_parameters(m),
            "iter": ckpt.get("iter"),
            "total_games": ckpt.get("total_games"),
            "final_history": hist[-1] if hist else None,
            "history": hist,
        }

    greedy = GreedyCaptureAgent(name="GreedyCapture")
    eab2 = ExpectiAlphaBetaAgent(depth=2, name="ExpectiAB-d2")

    agents: Dict[str, NeuralMCTSAgent] = {
        # Baselines (initializations)
        "sup_se_policy": NeuralMCTSAgent("Sup-SEResNet-Policy", models["sup_se_resnet"], device, mode="policy", temperature=0.0),
        "sup_se_puct64": NeuralMCTSAgent("Sup-SEResNet-PUCT64", models["sup_se_resnet"], device, mode="puct", num_sims=64, temperature=0.0),
        "sup_se_gumbel32": NeuralMCTSAgent("Sup-SEResNet-Gumbel32", models["sup_se_resnet"], device, mode="gumbel", num_sims=32, temperature=0.0),
        "ppo_ct_policy": NeuralMCTSAgent("PPO-ConvTrans-Policy", models["ppo_conv_transformer"], device, mode="policy", temperature=0.0),
        "ppo_ct_puct64": NeuralMCTSAgent("PPO-ConvTrans-PUCT64", models["ppo_conv_transformer"], device, mode="puct", num_sims=64, temperature=0.0),
        # Fine-tuned models
        "sup_puct_policy": NeuralMCTSAgent("Sup->PUCT-Policy", models["sup_to_puct_se"], device, mode="policy", temperature=0.0),
        "sup_puct_puct64": NeuralMCTSAgent("Sup->PUCT-PUCT64", models["sup_to_puct_se"], device, mode="puct", num_sims=64, temperature=0.0),
        "sup_puct_gumbel32": NeuralMCTSAgent("Sup->PUCT-Gumbel32", models["sup_to_puct_se"], device, mode="gumbel", num_sims=32, temperature=0.0),
        "sup_gumbel_policy": NeuralMCTSAgent("Sup->Gumbel-Policy", models["sup_to_gumbel_se"], device, mode="policy", temperature=0.0),
        "sup_gumbel_puct64": NeuralMCTSAgent("Sup->Gumbel-PUCT64", models["sup_to_gumbel_se"], device, mode="puct", num_sims=64, temperature=0.0),
        "sup_gumbel_gumbel32": NeuralMCTSAgent("Sup->Gumbel-Gumbel32", models["sup_to_gumbel_se"], device, mode="gumbel", num_sims=32, temperature=0.0),
        "ppo_gumbel_policy": NeuralMCTSAgent("PPO->Gumbel-Policy", models["ppo_to_gumbel_ct"], device, mode="policy", temperature=0.0),
        "ppo_gumbel_puct64": NeuralMCTSAgent("PPO->Gumbel-PUCT64", models["ppo_to_gumbel_ct"], device, mode="puct", num_sims=64, temperature=0.0),
    }

    pb = args.eval_boards
    s_off = args.seed_offset
    matchup_specs: List[Tuple[str, Any, Any, int, int]] = [
        # sup_to_puct_se vs ExpectiAB-d2 AND vs sup_se_resnet
        ("sup_puct_policy_vs_eab2", agents["sup_puct_policy"], eab2, pb, s_off),
        ("sup_puct_puct64_vs_eab2", agents["sup_puct_puct64"], eab2, pb, s_off),
        ("sup_puct_gumbel32_vs_eab2", agents["sup_puct_gumbel32"], eab2, pb, s_off),
        ("sup_puct_policy_vs_sup_se", agents["sup_puct_policy"], agents["sup_se_policy"], pb, s_off),
        ("sup_puct_puct64_vs_sup_se", agents["sup_puct_puct64"], agents["sup_se_puct64"], pb, s_off),
        ("sup_puct_gumbel32_vs_sup_se", agents["sup_puct_gumbel32"], agents["sup_se_gumbel32"], pb, s_off),
        # sup_to_gumbel_se vs ExpectiAB-d2 AND vs sup_se_resnet
        ("sup_gumbel_policy_vs_eab2", agents["sup_gumbel_policy"], eab2, pb, s_off),
        ("sup_gumbel_puct64_vs_eab2", agents["sup_gumbel_puct64"], eab2, pb, s_off),
        ("sup_gumbel_gumbel32_vs_eab2", agents["sup_gumbel_gumbel32"], eab2, pb, s_off),
        ("sup_gumbel_policy_vs_sup_se", agents["sup_gumbel_policy"], agents["sup_se_policy"], pb, s_off),
        ("sup_gumbel_puct64_vs_sup_se", agents["sup_gumbel_puct64"], agents["sup_se_puct64"], pb, s_off),
        ("sup_gumbel_gumbel32_vs_sup_se", agents["sup_gumbel_gumbel32"], agents["sup_se_gumbel32"], pb, s_off),
        # H2H: sup_to_puct_se vs sup_to_gumbel_se
        ("h2h_sup_puct_vs_sup_gumbel_policy", agents["sup_puct_policy"], agents["sup_gumbel_policy"], pb, s_off),
        ("h2h_sup_puct_vs_sup_gumbel_puct64", agents["sup_puct_puct64"], agents["sup_gumbel_puct64"], pb, s_off),
        # ppo_to_gumbel_ct vs GreedyCapture, ExpectiAB-d2, AND vs ppo_conv_transformer
        ("ppo_gumbel_policy_vs_greedy", agents["ppo_gumbel_policy"], greedy, pb, s_off),
        ("ppo_gumbel_puct64_vs_greedy", agents["ppo_gumbel_puct64"], greedy, pb, s_off),
        ("ppo_gumbel_policy_vs_eab2", agents["ppo_gumbel_policy"], eab2, pb, s_off),
        ("ppo_gumbel_puct64_vs_eab2", agents["ppo_gumbel_puct64"], eab2, pb, s_off),
        ("ppo_gumbel_policy_vs_ppo_ct", agents["ppo_gumbel_policy"], agents["ppo_ct_policy"], pb, s_off),
        ("ppo_gumbel_puct64_vs_ppo_ct", agents["ppo_gumbel_puct64"], agents["ppo_ct_puct64"], pb, s_off),
    ]

    matchups: Dict[str, Any] = {}
    all_games: List[GameTelemetry] = []
    if args.resume and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            prev = json.load(f)
        matchups = prev.get("matchups", {})
        print(f"[Resume] Loaded {len(matchups)} existing matchups from {args.out}", flush=True)

    print(f"\n=== Phase 5B Batched Evaluation (device={device}, seed_offset={s_off}) ===", flush=True)
    for key, a, b, pairs, soff in matchup_specs:
        if key in matchups:
            print(f"[{key}] skipped (already in {args.out})", flush=True)
            continue
        t0 = time.perf_counter()
        summary, games = play_batched_duplicate_match(a, b, paired_boards=pairs, seed_offset=soff)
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
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "phase": "5B_finetuning_showdown",
                    "eval_boards": pb,
                    "seed_offset": s_off,
                    "models": models_info,
                    "matchups": matchups,
                },
                f,
                indent=2,
            )

    tracked = sorted(set([g.blue_name for g in all_games] + [g.brown_name for g in all_games]))
    telemetry = aggregate_agent_telemetry(tracked, all_games) if all_games else {}

    payload = {
        "phase": "5B_finetuning_showdown",
        "eval_boards": pb,
        "seed_offset": s_off,
        "models": models_info,
        "matchups": matchups,
        "agent_telemetry": telemetry,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] Phase 5B report -> {args.out}", flush=True)
    return payload


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["sup_puct", "sup_gumbel", "ppo_gumbel", "eval"],
    )
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=542)
    p.add_argument("--eval-boards", type=int, default=25)
    p.add_argument("--seed-offset", type=int, default=51001)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save-dir", type=str, default=os.path.join(ROOT_DIR, "checkpoints"))
    p.add_argument("--out-dir", type=str, default=os.path.join(ROOT_DIR, "experiments"))
    p.add_argument("--out", type=str, default=os.path.join(ROOT_DIR, "experiments", "phase5b_finetune.json"))
    args = p.parse_args()

    os.chdir(ROOT_DIR)
    if args.mode == "sup_puct":
        run_sup_puct(args)
    elif args.mode == "sup_gumbel":
        run_sup_gumbel(args)
    elif args.mode == "ppo_gumbel":
        run_ppo_gumbel(args)
    elif args.mode == "eval":
        run_evaluation(args)


if __name__ == "__main__":
    main()
