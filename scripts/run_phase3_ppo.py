#!/usr/bin/env python3
"""Phase 3: Model-Free Action-Masked PPO + Historical Snapshot Self-Play.

Compares `se_resnet_small` vs `conv_transformer_small`, evaluates raw policy
against Phase 2 baselines, runs head-to-head, tests zero-shot search boost
(Expectimax-1 & PUCT-64) on the stronger model, and measures Blue/Brown balance.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents import ExpectiAlphaBetaAgent, GreedyCaptureAgent, StrategicHeuristicAgent
from agents.neural_mcts import NeuralMCTSAgent
from eval.arena import (
    GameTelemetry,
    aggregate_agent_telemetry,
    play_duplicate_match,
    run_self_play_balance,
)
from halali.constants import ACTION_SPACE_SIZE, OBS_SHAPE
from models.networks import build_model, count_parameters
from training.ppo_trainer import PPOTrainer


ARCHS = ("se_resnet_small", "conv_transformer_small")


def run_smoke_test(device_str: str = "cuda", smoke_updates: int = 2) -> Dict[str, Any]:
    """Verify tensor shapes, parameter counts, zero NaNs, and measure sec/update."""
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 3 Smoke Test (device={device}) ===", flush=True)
    results: Dict[str, Any] = {"device": str(device), "archs": {}}

    for arch in ARCHS:
        model = build_model(arch).to(device).eval()
        n_params = count_parameters(model)
        x = torch.randn(4, *OBS_SHAPE, device=device)
        with torch.no_grad():
            out = model(x)

        assert out["policy_logits"].shape == (4, ACTION_SPACE_SIZE), out["policy_logits"].shape
        assert out["wdl_logits"].shape == (4, 3), out["wdl_logits"].shape
        assert out["score_diff"].shape == (4,), out["score_diff"].shape
        assert out["value"].shape == (4,), out["value"].shape
        for k, v in out.items():
            assert torch.isfinite(v).all(), f"Non-finite output in {arch}.{k}"

        print(
            f"[{arch}] params={n_params:,} | shapes verified | running {smoke_updates}-update PPO smoke...",
            flush=True,
        )

        trainer = PPOTrainer(arch=arch, device=device_str, seed=42)
        t0 = time.perf_counter()
        last_metrics = {}
        for upd in range(1, smoke_updates + 1):
            batch = trainer.collect_rollout()
            last_metrics = trainer.update(batch, ent_coef=0.025)
            for mk, mv in last_metrics.items():
                if not torch.isfinite(torch.tensor(mv)):
                    raise RuntimeError(f"Non-finite PPO metric {mk}={mv} in {arch} update {upd}")
        dt = time.perf_counter() - t0
        for pname, p in trainer.model.named_parameters():
            if not torch.isfinite(p).all():
                raise RuntimeError(f"Non-finite weight in {arch}.{pname}")

        sec_per_update = dt / smoke_updates
        plies_per_sec = trainer.total_plies / max(1e-6, dt)
        rec_5m = int(round(300.0 / sec_per_update))
        rec_6m = int(round(360.0 / sec_per_update))
        print(
            f"[{arch}] {smoke_updates} updates in {dt:.2f}s ({sec_per_update:.2f}s/upd, "
            f"{plies_per_sec:.0f} ply/s) | zero NaNs | recommended updates for 5-6m: {rec_5m}-{rec_6m}",
            flush=True,
        )
        results["archs"][arch] = {
            "params": n_params,
            "arch_name": getattr(model, "arch_name", arch),
            "smoke_updates": smoke_updates,
            "elapsed_sec": round(dt, 3),
            "sec_per_update": round(sec_per_update, 3),
            "plies_per_sec": round(plies_per_sec, 1),
            "recommended_updates_5_6min": [rec_5m, rec_6m],
            "last_metrics": {k: round(v, 5) for k, v in last_metrics.items()},
        }
    return results


def make_eval_callback(
    run_name: str,
    device: torch.device,
    paired_boards: int = 15,
    base_seed: int = 50000,
):
    """Evaluate raw policy (temperature=0.0) vs GreedyCapture and StrategicHeuristic."""
    greedy = GreedyCaptureAgent(name="GreedyCapture")
    strategic = StrategicHeuristicAgent(name="StrategicHeuristic")

    def _callback(model: torch.nn.Module, upd: int) -> Dict[str, Any]:
        was_training = model.training
        model.eval()
        agent = NeuralMCTSAgent(
            name=run_name,
            model=model,
            device=device,
            mode="policy",
            temperature=0.0,
        )
        s_g, _ = play_duplicate_match(
            agent, greedy, num_paired_boards=paired_boards, base_seed=base_seed, workers=1
        )
        s_s, _ = play_duplicate_match(
            agent, strategic, num_paired_boards=paired_boards, base_seed=base_seed, workers=1
        )
        if was_training:
            model.train()
        return {
            "greedy_wr": round(s_g.a_win_rate, 4),
            "greedy_diff": round(s_g.a_mean_score_diff, 2),
            "greedy_wdl": [s_g.a_wins, s_g.a_draws, s_g.a_losses],
            "strategic_wr": round(s_s.a_win_rate, 4),
            "strategic_diff": round(s_s.a_mean_score_diff, 2),
            "strategic_wdl": [s_s.a_wins, s_s.a_draws, s_s.a_losses],
        }

    return _callback


def train_one(args: argparse.Namespace) -> Dict[str, Any]:
    """Train a single PPO model and save its checkpoint + training history JSON."""
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    trainer = PPOTrainer(
        arch=args.arch,
        device=args.device,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        lr=args.lr,
        ent_coef_start=args.ent_coef_start,
        ent_coef_end=args.ent_coef_end,
        score_shaping_scale=args.score_shaping_scale,
        target_kl=args.target_kl,
        seed=args.seed,
    )
    n_params = count_parameters(trainer.model)
    eval_cb = make_eval_callback(
        run_name=args.run_name,
        device=device,
        paired_boards=args.cb_boards,
    )
    t0 = time.perf_counter()
    res = trainer.train(
        num_updates=args.num_updates,
        save_dir=args.save_dir,
        run_name=args.run_name,
        snapshot_every=args.snapshot_every,
        log_every=args.log_every,
        eval_callback=eval_cb,
        eval_every=args.eval_every,
    )
    elapsed = time.perf_counter() - t0

    meta = {
        "run_name": args.run_name,
        "arch": args.arch,
        "arch_name": getattr(trainer.model, "arch_name", args.arch),
        "params": n_params,
        "num_updates": args.num_updates,
        "num_envs": args.num_envs,
        "rollout_steps": args.rollout_steps,
        "total_env_steps": args.num_updates * args.num_envs * args.rollout_steps,
        "total_games": trainer.total_games,
        "total_plies": trainer.total_plies,
        "elapsed_sec": round(elapsed, 2),
        "sec_per_update": round(elapsed / max(1, args.num_updates), 3),
        "lr": args.lr,
        "target_kl": args.target_kl,
        "ent_coef_start": args.ent_coef_start,
        "ent_coef_end": args.ent_coef_end,
        "score_shaping_scale": args.score_shaping_scale,
        "seed": args.seed,
        "checkpoint": res["checkpoint"],
        "history": res["history"],
    }
    os.makedirs(args.out_dir, exist_ok=True)
    hist_path = os.path.join(args.out_dir, f"{args.run_name}_history.json")
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[Saved] Training history -> {hist_path}", flush=True)
    return meta


def load_ppo_model(ckpt_path: str, device: torch.device) -> tuple[torch.nn.Module, Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = ckpt["arch"]
    model = build_model(arch).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def _summary_line(s) -> str:
    return (
        f"{s.agent_a} vs {s.agent_b}: {s.a_wins}W-{s.a_draws}D-{s.a_losses}L "
        f"(WR={s.a_win_rate:.3f}, Blue={s.a_blue_wins}W/{s.a_blue_draws}D/{s.a_blue_losses}L, "
        f"Brown={s.a_brown_wins}W/{s.a_brown_draws}D/{s.a_brown_losses}L, "
        f"diff={s.a_mean_score_diff:+.2f})"
    )


def run_full_eval(args: argparse.Namespace) -> Dict[str, Any]:
    """Run complete Phase 3 evaluation suite on both trained PPO models."""
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    se_ckpt_path = os.path.join(args.save_dir, "ppo_se_resnet.pt")
    ct_ckpt_path = os.path.join(args.save_dir, "ppo_conv_transformer.pt")

    se_model, se_ckpt = load_ppo_model(se_ckpt_path, device)
    ct_model, ct_ckpt = load_ppo_model(ct_ckpt_path, device)

    models_info = {}
    for run_name, ckpt, mdl in [
        ("ppo_se_resnet", se_ckpt, se_model),
        ("ppo_conv_transformer", ct_ckpt, ct_model),
    ]:
        hist_path = os.path.join(args.out_dir, f"{run_name}_history.json")
        hist_meta = {}
        if os.path.exists(hist_path):
            with open(hist_path, "r", encoding="utf-8") as f:
                hist_meta = json.load(f)
        models_info[run_name] = {
            "arch": ckpt["arch"],
            "arch_name": getattr(mdl, "arch_name", ckpt["arch"]),
            "params": count_parameters(mdl),
            "total_games": ckpt.get("total_games"),
            "total_plies": ckpt.get("total_plies"),
            "elapsed_sec": hist_meta.get("elapsed_sec"),
            "sec_per_update": hist_meta.get("sec_per_update"),
            "history": ckpt.get("history", []),
            "checkpoint": os.path.join(args.save_dir, f"{run_name}.pt"),
        }

    print(
        f"=== Phase 3 Evaluation (device={device}, eval_boards={args.eval_boards}, "
        f"h2h_boards={args.h2h_boards}, balance_games={args.balance_games}) ===",
        flush=True,
    )
    print(
        f"Loaded ppo_se_resnet ({models_info['ppo_se_resnet']['params']:,} params) and "
        f"ppo_conv_transformer ({models_info['ppo_conv_transformer']['params']:,} params)",
        flush=True,
    )

    greedy = GreedyCaptureAgent(name="GreedyCapture")
    strategic = StrategicHeuristicAgent(name="StrategicHeuristic")
    expecti_ab = ExpectiAlphaBetaAgent(depth=2, name="ExpectiAB-d2")
    opponents = [greedy, strategic, expecti_ab]

    se_raw = NeuralMCTSAgent("ppo_se_resnet (policy)", se_model, device, mode="policy", temperature=0.0)
    ct_raw = NeuralMCTSAgent("ppo_conv_transformer (policy)", ct_model, device, mode="policy", temperature=0.0)

    all_games: List[GameTelemetry] = []
    raw_matchups: Dict[str, List[Dict[str, Any]]] = {
        "ppo_se_resnet": [],
        "ppo_conv_transformer": [],
    }
    raw_mean_wr: Dict[str, float] = {}

    for key, agent in [("ppo_se_resnet", se_raw), ("ppo_conv_transformer", ct_raw)]:
        wrs = []
        for idx, opp in enumerate(opponents):
            t0 = time.perf_counter()
            summary, games = play_duplicate_match(
                agent,
                opp,
                num_paired_boards=args.eval_boards,
                base_seed=20000 + idx * 1000,
                workers=1,
            )
            dt = time.perf_counter() - t0
            print(f"[Raw] {_summary_line(summary)} in {dt:.1f}s", flush=True)
            d = asdict(summary)
            d["elapsed_sec"] = round(dt, 2)
            raw_matchups[key].append(d)
            all_games.extend(games)
            wrs.append(summary.a_win_rate)
        raw_mean_wr[key] = sum(wrs) / len(wrs)

    # Head-to-head: ppo_se_resnet vs ppo_conv_transformer
    t0 = time.perf_counter()
    h2h_summary, h2h_games = play_duplicate_match(
        se_raw,
        ct_raw,
        num_paired_boards=args.h2h_boards,
        base_seed=30000,
        workers=1,
    )
    dt = time.perf_counter() - t0
    print(f"[H2H] {_summary_line(h2h_summary)} in {dt:.1f}s", flush=True)
    h2h_dict = asdict(h2h_summary)
    h2h_dict["elapsed_sec"] = round(dt, 2)
    all_games.extend(h2h_games)

    # Select stronger PPO model
    if args.stronger in ("ppo_se_resnet", "ppo_conv_transformer"):
        stronger_key = args.stronger
    else:
        if abs(h2h_summary.a_win_rate - 0.5) > 1e-6:
            stronger_key = "ppo_se_resnet" if h2h_summary.a_win_rate > 0.5 else "ppo_conv_transformer"
        else:
            stronger_key = (
                "ppo_se_resnet"
                if raw_mean_wr["ppo_se_resnet"] >= raw_mean_wr["ppo_conv_transformer"]
                else "ppo_conv_transformer"
            )
    stronger_model = se_model if stronger_key == "ppo_se_resnet" else ct_model
    print(
        f"\n>>> Stronger PPO model selected for zero-shot search & balance: {stronger_key} "
        f"(H2H SE WR={h2h_summary.a_win_rate:.3f}, avg_WR SE={raw_mean_wr['ppo_se_resnet']:.3f} "
        f"vs CT={raw_mean_wr['ppo_conv_transformer']:.3f})",
        flush=True,
    )

    # Zero-shot search boost on stronger model
    search_configs = [
        ("expectimax1", f"{stronger_key}+expectimax1", {"mode": "expectimax1"}),
        ("puct-64", f"{stronger_key}+puct-64", {"mode": "puct", "num_sims": 64}),
    ]
    search_matchups: List[Dict[str, Any]] = []
    search_opps = [strategic, expecti_ab]

    for tag, ag_name, kw in search_configs:
        s_agent = NeuralMCTSAgent(ag_name, stronger_model, device, temperature=0.0, **kw)
        for idx, opp in enumerate(search_opps):
            t0 = time.perf_counter()
            summary, games = play_duplicate_match(
                s_agent,
                opp,
                num_paired_boards=args.eval_boards,
                base_seed=40000 + idx * 1000,
                workers=1,
            )
            dt = time.perf_counter() - t0
            print(f"[ZeroShot:{tag}] {_summary_line(summary)} in {dt:.1f}s", flush=True)
            d = asdict(summary)
            d["search_mode"] = tag
            d["elapsed_sec"] = round(dt, 2)
            search_matchups.append(d)
            all_games.extend(games)

    # Self-play Blue vs Brown balance on stronger model
    balance_stats = run_self_play_balance(
        lambda: NeuralMCTSAgent(
            f"{stronger_key} (policy)", stronger_model, device, mode="policy", temperature=0.0
        ),
        lambda: NeuralMCTSAgent(
            f"{stronger_key} (policy)", stronger_model, device, mode="policy", temperature=0.0
        ),
        label=f"{stronger_key} self-play",
        num_games=args.balance_games,
        base_seed=60000,
        workers=1,
        verbose=True,
    )

    # Aggregate behavioral telemetry across all evaluated games
    tracked_names = sorted(
        set([g.blue_name for g in all_games] + [g.brown_name for g in all_games])
    )
    agent_telemetry = aggregate_agent_telemetry(tracked_names, all_games)

    payload = {
        "config": vars(args),
        "device": str(device),
        "models": models_info,
        "raw_policy_matchups": raw_matchups,
        "raw_mean_win_rate": raw_mean_wr,
        "head_to_head": h2h_dict,
        "stronger_model": stronger_key,
        "zero_shot_search_matchups": search_matchups,
        "self_play_balance": balance_stats,
        "agent_telemetry": agent_telemetry,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] Phase 3 full report -> {args.out}", flush=True)
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--smoke-updates", type=int, default=2)
    p.add_argument("--eval-only", action="store_true")

    p.add_argument("--arch", type=str, default="se_resnet_small", choices=list(ARCHS))
    p.add_argument("--run-name", type=str, default="ppo_se_resnet")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--num-updates", type=int, default=220)
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--rollout-steps", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--ent-coef-start", type=float, default=0.012)
    p.add_argument("--ent-coef-end", type=float, default=0.001)
    p.add_argument("--score-shaping-scale", type=float, default=0.025)
    p.add_argument("--target-kl", type=float, default=0.05)
    p.add_argument("--snapshot-every", type=int, default=25)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--cb-boards", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--eval-boards", type=int, default=25)
    p.add_argument("--h2h-boards", type=int, default=30)
    p.add_argument("--balance-games", type=int, default=60)
    p.add_argument("--stronger", type=str, default="auto")

    p.add_argument("--save-dir", type=str, default="/content/halali-ai/checkpoints")
    p.add_argument("--out-dir", type=str, default="/content/halali-ai/experiments")
    p.add_argument("--out", type=str, default="/content/halali-ai/experiments/phase3_ppo.json")
    return p.parse_args()


def main():
    args = parse_args()
    if args.smoke_test:
        run_smoke_test(device_str=args.device, smoke_updates=args.smoke_updates)
        return
    if args.eval_only:
        run_full_eval(args)
        return
    train_one(args)


if __name__ == "__main__":
    main()
