"""Track 19 Fresh Paired Confirmation Arena (256 pairs vs Track 15 + 128 pairs vs PFSP-5A, d4, Pro-d5-q2)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ["HALALI_CHANCE_MODE"] = "baseline"

import numpy as np
import torch

from agents.fast_neural_mcts import FastBatchedChanceMCTS, load_fast_mcts_lib
from agents.search_agents import ExpectiAlphaBetaProAgent
from eval.batched_arena import play_batched_duplicate_match
from scripts.eval_track8_matched import SAFETY_LIMIT, board_values, bootstrap, load_model, record_match
from scripts.eval_track13 import Player
from scripts.eval_track16 import Classical
from scripts.probe_track19 import run_probes
from scripts.run_track9_distill import atomic, digest
from scripts.track19_stage2 import make_replay_evaluator

PARENT = ROOT / "checkpoints/track15_extended.pt"
PFSP5A = ROOT / "checkpoints/pfsp_league_s5a.pt"


class ClassicalPro(ExpectiAlphaBetaProAgent):
    """Deterministic board-keyed tie-breaking wrapper for ExpectiAB-Pro-d5-q2."""

    def __init__(self, seed_offset: int, depth: int = 5, q_depth: int = 2, eval_mode: int = 0):
        super().__init__(depth=depth, max_flips_root=5, eval_mode=eval_mode, q_depth=q_depth, node_limit=2_000_000)
        self.offset = seed_offset
        self.name = f"pro_d{depth}_q{q_depth}"
        self.pool = ThreadPoolExecutor(max_workers=12)

    def select_game_batch(self, states, rng, game_ids):
        def choose(state, game):
            board = self.offset + game // 2
            stream = np.random.default_rng([19003, board, state.current_player, state.ply_count])
            return self.select_action(state, stream)
        return list(self.pool.map(choose, states, game_ids))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True, help="Candidate checkpoint path")
    p.add_argument("--out", required=True, help="Output JSON report path")
    p.add_argument("--sims", type=int, default=128)
    p.add_argument("--t15-pairs", type=int, default=256)
    p.add_argument("--out-pairs", type=int, default=128)
    p.add_argument("--seed-base", type=int, default=199_500_001)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    assert load_fast_mcts_lib().mcts_chance_mode() == 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.ckpt)
    out_path = Path(args.out)

    probes = dict(
        candidate=run_probes(str(ckpt_path), device.type),
        incumbent=run_probes(str(PARENT), device.type),
    )

    cand_m = load_model(ckpt_path, device)
    t15_m = load_model(PARENT, device)
    pfsp_m = load_model(PFSP5A, device)

    sims = 8 if args.smoke else args.sims
    t15_pairs = 4 if args.smoke else args.t15_pairs
    out_pairs = 4 if args.smoke else args.out_pairs
    d4_depth = 2 if args.smoke else 4
    pro_depth = 2 if args.smoke else 5

    cand_s = FastBatchedChanceMCTS(cand_m, device, fpu_reduction=0.15, score_weight=0.08)
    t15_s = FastBatchedChanceMCTS(t15_m, device, fpu_reduction=0.15, score_weight=0.08)
    pfsp_s = FastBatchedChanceMCTS(pfsp_m, device, fpu_reduction=0.15, score_weight=0.08)
    cand_s.puct_evaluator = make_replay_evaluator(cand_m, device, cand_s.score_weight)
    t15_s.puct_evaluator = make_replay_evaluator(t15_m, device, t15_s.score_weight)
    pfsp_s.puct_evaluator = make_replay_evaluator(pfsp_m, device, pfsp_s.score_weight)

    class EvalPlayer(Player):
        def __init__(self, name, search, cfg):
            super().__init__(name, search, cfg)
            self.adaptive = False

    plan = [
        ("cand_vs_track15_p128", "track15", t15_pairs, args.seed_base),
        ("cand_vs_pfsp5a_p128", "pfsp5a", out_pairs, args.seed_base + 100_000),
        ("cand_vs_d4_p128", "d4", out_pairs, args.seed_base + 200_000),
        ("cand_vs_pro5_p128", "pro5", out_pairs, args.seed_base + 300_000),
    ]

    matches = {}
    for mname, opp, pairs, seed in plan:
        cfg = dict(seed=seed, pairs=pairs, classical_depth=d4_depth, schedule=dict(base=sims))
        pa = EvalPlayer("cand", cand_s, cfg)
        if opp == "track15":
            pb = EvalPlayer("track15", t15_s, cfg)
        elif opp == "pfsp5a":
            pb = EvalPlayer("pfsp5a", pfsp_s, cfg)
        elif opp == "d4":
            pb = Classical(cfg)
            pb.name = "d4"
        else:
            pb = ClassicalPro(seed, depth=pro_depth, q_depth=2, eval_mode=0)
            pb.name = "pro5"

        t0 = time.monotonic()
        snaps = {}
        try:
            summary, games = play_batched_duplicate_match(
                pa, pb, paired_boards=pairs, seed_offset=seed, max_plies_safety=SAFETY_LIMIT, scores_at_350=snaps
            )
        finally:
            if hasattr(pb, "pool"):
                pb.pool.shutdown()

        full = record_match(summary, games, snaps)
        vals = board_values(full, "cand", pb.name, seed, pairs)
        est = bootstrap(vals)["natural"]
        margins = [((g.blue_score - g.brown_score) if g.blue_name == "cand" else (g.brown_score - g.blue_score)) for g in games]
        outcomes = [((1.0 + g.winner) / 2.0 if g.blue_name == "cand" else (1.0 - g.winner) / 2.0) for g in games]
        w_m = [m for m, o in zip(margins, outcomes) if o == 1.0]
        l_m = [m for m, o in zip(margins, outcomes) if o == 0.0]
        blow30 = sum(1 for m in l_m if m <= -30)
        blow50 = sum(1 for m in l_m if m <= -50)

        matches[mname] = dict(
            seed=seed,
            pairs=pairs,
            sims=sims,
            seconds=round(time.monotonic() - t0, 1),
            estimates=est,
            mean_plies=round(float(np.mean([g.plies for g in games])), 1),
            win_margin_mean=round(float(np.mean(w_m)), 2) if w_m else 0.0,
            loss_margin_mean=round(float(np.mean(l_m)), 2) if l_m else 0.0,
            losses_le_30=blow30,
            losses_le_50=blow50,
            total_losses=len(l_m),
        )
        ov, bl, br = est["overall"], est["blue"], est["brown"]
        print(
            f"[confirm:{mname}] {ov['score']*100:.2f}% [{ov['score_ci95'][0]*100:.2f}, {ov['score_ci95'][1]*100:.2f}] "
            f"m={ov['margin']:+.2f} | Blue={bl['score']*100:.1f}%({bl['margin']:+.1f}) Brown={br['score']*100:.1f}%({br['margin']:+.1f}) "
            f"| W={matches[mname]['win_margin_mean']:+.1f} L={matches[mname]['loss_margin_mean']:+.1f} blow50={blow50}/{len(l_m)} ({matches[mname]['seconds']:.1f}s)",
            flush=True,
        )

    out = dict(
        checkpoint=str(ckpt_path),
        ckpt_sha256=digest(ckpt_path),
        sims=sims,
        smoke=args.smoke,
        probes=probes,
        matches=matches,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic(out_path, lambda f: f.write(json.dumps(out, indent=2).encode()))
    print(f"Saved confirmation report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
