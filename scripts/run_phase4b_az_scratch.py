#!/usr/bin/env python3
"""Phase 4B: Pure From-Scratch Chance-Node AlphaZero (PUCT vs Gumbel AlphaZero on se_resnet_small).

Supports:
  --probe           : Quick 1-iteration timing probe for both PUCT and Gumbel (games_per_iter=32).
  --algo puct|gumbel: Train a single from-scratch AlphaZero model.
  --eval-only       : Run full Phase 4B batched evaluation on az_puct_se_scratch & az_gumbel_se_scratch.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import sys
import time
from typing import Any, Dict, List

import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from agents.baselines import GreedyCaptureAgent, StrategicHeuristicAgent
from agents.neural_mcts import NeuralMCTSAgent
from agents.search_agents import ExpectiAlphaBetaAgent
from eval.arena import GameTelemetry, aggregate_agent_telemetry
from eval.batched_arena import play_batched_duplicate_match
from models.networks import build_model, count_parameters
from training.az_trainer import AlphaZeroTrainer


def make_eval_callback(run_name: str, device: torch.device, paired_boards: int = 15, seed_offset: int = 45001):
    greedy = GreedyCaptureAgent(name="GreedyCapture")
    strategic = StrategicHeuristicAgent(name="StrategicHeuristic")

    def _callback(model: torch.nn.Module, it: int) -> Dict[str, Any]:
        was_training = model.training
        model.eval()
        agent = NeuralMCTSAgent(run_name, model, device, mode="policy", temperature=0.0)
        sg, _ = play_batched_duplicate_match(agent, greedy, paired_boards=paired_boards, seed_offset=seed_offset)
        ss, _ = play_batched_duplicate_match(agent, strategic, paired_boards=paired_boards, seed_offset=seed_offset)
        if was_training:
            model.train()
        return {
            "greedy_wr": round(sg.a_win_rate, 4),
            "greedy_diff": round(sg.a_mean_score_diff, 2),
            "greedy_wdl": [sg.a_wins, sg.a_draws, sg.a_losses],
            "strategic_wr": round(ss.a_win_rate, 4),
            "strategic_diff": round(ss.a_mean_score_diff, 2),
            "strategic_wdl": [ss.a_wins, ss.a_draws, ss.a_losses],
        }

    return _callback


def run_probe(args: argparse.Namespace) -> Dict[str, Any]:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 4B Timing Probe (device={device}, games_per_iter=32) ===", flush=True)
    probe_results: Dict[str, Any] = {}

    for algo in ("puct", "gumbel"):
        trainer = AlphaZeroTrainer(
            arch="se_resnet_small",
            algorithm=algo,
            device=args.device,
            num_parallel_games=64,
            full_sims=64,
            fast_sims=20,
            full_search_prob=0.35,
            gumbel_sims=24,
            gumbel_m=12,
            lr=args.lr,
            batch_size=args.batch_size,
            replay_size=args.replay_size,
            seed=args.seed,
        )
        t_sp = time.perf_counter()
        samples, sp_stats = trainer.generate_self_play_games(32)
        sp_sec = time.perf_counter() - t_sp
        trainer.replay.extend(samples)

        t_tr = time.perf_counter()
        tr_stats = trainer.train_steps(args.steps_per_iter)
        tr_sec = time.perf_counter() - t_tr

        iter_sec = sp_sec + tr_sec
        print(
            f"[Probe:{algo}] sp={sp_sec:.2f}s ({sp_stats['samples']} samples, {sp_stats['avg_plies']} plies) | "
            f"tr({args.steps_per_iter} steps)={tr_sec:.2f}s | total_iter={iter_sec:.2f}s",
            flush=True,
        )

        cb = make_eval_callback(f"probe_{algo}", device, paired_boards=15)
        t_ev = time.perf_counter()
        ev_stats = cb(trainer.model, 1)
        ev_sec = time.perf_counter() - t_ev

        probe_results[algo] = {
            "sp_sec": round(sp_sec, 2),
            "tr_sec": round(tr_sec, 2),
            "ev_sec": round(ev_sec, 2),
            "iter_sec_no_eval": round(iter_sec, 2),
            "sp_stats": sp_stats,
            "tr_stats": {k: round(v, 4) for k, v in tr_stats.items()},
            "ev_stats": ev_stats,
        }
        print(
            f"[Probe:{algo}:eval] eval(30g x2)={ev_sec:.2f}s | {ev_stats}",
            flush=True,
        )
    return probe_results


def train_one(args: argparse.Namespace) -> Dict[str, Any]:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    trainer = AlphaZeroTrainer(
        arch="se_resnet_small",
        algorithm=args.algo,
        device=args.device,
        num_parallel_games=args.num_parallel_games,
        full_sims=args.full_sims,
        fast_sims=args.fast_sims,
        full_search_prob=args.full_search_prob,
        gumbel_sims=args.gumbel_sims,
        gumbel_m=args.gumbel_m,
        lr=args.lr,
        batch_size=args.batch_size,
        replay_size=args.replay_size,
        seed=args.seed,
    )
    cb = make_eval_callback(args.run_name, device, paired_boards=15, seed_offset=45001)
    res = trainer.train(
        num_iters=args.iters,
        games_per_iter=args.games_per_iter,
        train_steps_per_iter=args.steps_per_iter,
        save_dir=args.save_dir,
        run_name=args.run_name,
        eval_callback=cb,
        eval_every=args.eval_every,
    )
    hist_path = os.path.join(args.out_dir, f"{args.run_name}_history.json")
    os.makedirs(args.out_dir, exist_ok=True)
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "run_name": args.run_name,
                "algo": args.algo,
                "config": vars(args),
                "total_games": trainer.total_games,
                "total_samples": trainer.total_samples,
                "history": res["history"],
            },
            f,
            indent=2,
        )
    print(f"[Saved] Training history -> {hist_path}", flush=True)
    return res


def load_ckpt(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def run_evaluation(args: argparse.Namespace) -> Dict[str, Any]:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    puct_path = os.path.join(args.save_dir, "az_puct_se_scratch.pt")
    gumbel_path = os.path.join(args.save_dir, "az_gumbel_se_scratch.pt")

    puct_model, puct_ckpt = load_ckpt(puct_path, device)
    gumbel_model, gumbel_ckpt = load_ckpt(gumbel_path, device)

    models_info = {
        "az_puct_se_scratch": {
            "arch": puct_ckpt["arch"],
            "algorithm": puct_ckpt.get("algorithm", "puct"),
            "params": count_parameters(puct_model),
            "iter": puct_ckpt.get("iter"),
            "total_games": puct_ckpt.get("total_games"),
            "history": puct_ckpt.get("history", []),
        },
        "az_gumbel_se_scratch": {
            "arch": gumbel_ckpt["arch"],
            "algorithm": gumbel_ckpt.get("algorithm", "gumbel"),
            "params": count_parameters(gumbel_model),
            "iter": gumbel_ckpt.get("iter"),
            "total_games": gumbel_ckpt.get("total_games"),
            "history": gumbel_ckpt.get("history", []),
        },
    }

    greedy = GreedyCaptureAgent(name="GreedyCapture")
    strat = StrategicHeuristicAgent(name="StrategicHeuristic")
    eab2 = ExpectiAlphaBetaAgent(depth=2, name="ExpectiAB-d2")

    agents = {
        "puct_policy": NeuralMCTSAgent("AZ-PUCT-Policy", puct_model, device, mode="policy", temperature=0.0),
        "puct_gumbel32": NeuralMCTSAgent("AZ-PUCT-Gumbel32", puct_model, device, mode="gumbel", num_sims=32, temperature=0.0),
        "puct_puct64": NeuralMCTSAgent("AZ-PUCT-PUCT64", puct_model, device, mode="puct", num_sims=64, temperature=0.0),
        "gumbel_policy": NeuralMCTSAgent("AZ-Gumbel-Policy", gumbel_model, device, mode="policy", temperature=0.0),
        "gumbel_gumbel32": NeuralMCTSAgent("AZ-Gumbel-Gumbel32", gumbel_model, device, mode="gumbel", num_sims=32, temperature=0.0),
        "gumbel_puct64": NeuralMCTSAgent("AZ-Gumbel-PUCT64", gumbel_model, device, mode="puct", num_sims=64, temperature=0.0),
    }

    opponents = [("greedy", greedy), ("strategic", strat), ("eab2", eab2)]
    matchup_specs = []
    for model_tag in ("puct", "gumbel"):
        for mode_tag in ("policy", "gumbel32", "puct64"):
            ag = agents[f"{model_tag}_{mode_tag}"]
            for opp_tag, opp in opponents:
                matchup_specs.append(
                    (f"{model_tag}_{mode_tag}_vs_{opp_tag}", ag, opp, args.eval_boards, args.seed_offset)
                )

    matchup_specs.extend(
        [
            ("h2h_gumbel_vs_puct_policy", agents["gumbel_policy"], agents["puct_policy"], args.h2h_boards, args.seed_offset),
            ("h2h_gumbel_vs_puct_gumbel32", agents["gumbel_gumbel32"], agents["puct_gumbel32"], args.h2h_boards, args.seed_offset),
        ]
    )

    matchups: Dict[str, Any] = {}
    all_games: List[GameTelemetry] = []
    if args.resume and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            prev = json.load(f)
        matchups = prev.get("matchups", {})
        print(f"[Resume] Loaded {len(matchups)} existing matchups from {args.out}", flush=True)

    print(f"\n=== Phase 4B Batched Evaluation (device={device}, seed_offset={args.seed_offset}) ===", flush=True)

    for key, a, b, pairs, s_off in matchup_specs:
        if key in matchups:
            print(f"[{key}] skipped (already in {args.out})", flush=True)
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
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "phase": "4B_alphazero_from_scratch",
                    "config": vars(args),
                    "models": models_info,
                    "matchups": matchups,
                },
                f,
                indent=2,
            )

    # Determine stronger model from H2H gumbel32 + policy
    h2h_pol_wr = matchups["h2h_gumbel_vs_puct_policy"]["a_win_rate"]
    h2h_g32_wr = matchups["h2h_gumbel_vs_puct_gumbel32"]["a_win_rate"]
    stronger_key = "az_gumbel_se_scratch" if (h2h_pol_wr + h2h_g32_wr) >= 1.0 else "az_puct_se_scratch"
    stronger_prefix = "gumbel" if stronger_key == "az_gumbel_se_scratch" else "puct"

    # Self-play Blue/Brown balance (60 games = 30 paired boards) on stronger model (policy & gumbel32)
    balance: Dict[str, Any] = {}
    bal_pairs = max(1, args.balance_games // 2)
    for m_tag in ("policy", "gumbel32"):
        ag = agents[f"{stronger_prefix}_{m_tag}"]
        t0 = time.perf_counter()
        b_sum, b_games = play_batched_duplicate_match(ag, ag, paired_boards=bal_pairs, seed_offset=args.seed_offset + 1000)
        dt = time.perf_counter() - t0
        bal_dict = asdict(b_sum)
        bal_dict["elapsed_sec"] = round(dt, 2)
        balance[m_tag] = bal_dict
        tel = b_sum.telemetry
        print(
            f"[Balance:{stronger_key}:{m_tag}] ({b_sum.games_played}g): "
            f"Blue WR={tel['blue_win_rate']:.3f} ({tel['blue_wins']}W-{tel['draws']}D-{tel['brown_wins']}L), "
            f"Blue-Brown diff={tel['mean_blue_score_diff']:+.2f}, avg_plies={tel['avg_plies']:.1f} in {dt:.1f}s",
            flush=True,
        )

    tracked = sorted(set([g.blue_name for g in all_games] + [g.brown_name for g in all_games]))
    telemetry = aggregate_agent_telemetry(tracked, all_games)

    payload = {
        "phase": "4B_alphazero_from_scratch",
        "config": vars(args),
        "models": models_info,
        "matchups": matchups,
        "stronger_model": stronger_key,
        "self_play_balance": balance,
        "agent_telemetry": telemetry,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] Phase 4B report -> {args.out}", flush=True)
    return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--probe", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--resume", action="store_true")

    p.add_argument("--algo", type=str, default="puct", choices=["puct", "gumbel"])
    p.add_argument("--run-name", type=str, default="az_puct_se_scratch")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--games-per-iter", type=int, default=64)
    p.add_argument("--steps-per-iter", type=int, default=80)
    p.add_argument("--num-parallel-games", type=int, default=64)

    p.add_argument("--full-sims", type=int, default=64)
    p.add_argument("--fast-sims", type=int, default=20)
    p.add_argument("--full-search-prob", type=float, default=0.35)
    p.add_argument("--gumbel-sims", type=int, default=24)
    p.add_argument("--gumbel-m", type=int, default=12)

    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--replay-size", type=int, default=120_000)
    p.add_argument("--eval-every", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--eval-boards", type=int, default=25)
    p.add_argument("--h2h-boards", type=int, default=30)
    p.add_argument("--balance-games", type=int, default=60)
    p.add_argument("--seed-offset", type=int, default=41001)

    p.add_argument("--save-dir", type=str, default=os.path.join(ROOT_DIR, "checkpoints"))
    p.add_argument("--out-dir", type=str, default=os.path.join(ROOT_DIR, "experiments"))
    p.add_argument("--out", type=str, default=os.path.join(ROOT_DIR, "experiments", "phase4b_alphazero_scratch.json"))
    return p.parse_args()


def main():
    args = parse_args()
    os.chdir(ROOT_DIR)
    if args.probe:
        run_probe(args)
        return
    if args.eval_only:
        run_evaluation(args)
        return
    train_one(args)


if __name__ == "__main__":
    main()
