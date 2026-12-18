"""Head-to-head flip sampling ablation. One model, identical boards, both colors."""
from dataclasses import asdict
from hashlib import sha256
import argparse
import ctypes
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from agents.fast_neural_mcts import FastBatchedChanceMCTS, load_fast_mcts_lib
from agents.neural_mcts import NeuralMCTSAgent
from eval.batched_arena import play_batched_duplicate_match
from scripts.benchmark_graphs import wrap_models
from scripts.run_track6_a100_large import load_frozen

MODES = ("baseline", "grouped", "randomized", "mixed")
KEY = "HALALI_CHANCE_MODE"
CKPT = ROOT / "checkpoints/hybrid_large_a100_best.pt"


class ModeSearch:
    """The arena invokes batches serially. Restore the process setting after each."""
    def __init__(self, base, mode):
        if not isinstance(base, FastBatchedChanceMCTS):
            raise RuntimeError("The four-way ablation requires the compiled search engine")
        self.base = base
        self.mode = mode

    def search_puct_batch(self, *args, **kwargs):
        previous = os.environ.get(KEY)
        try:
            os.environ[KEY] = self.mode
            if self.base.lib.mcts_chance_mode() != MODES.index(self.mode):
                raise RuntimeError("Unexpected chance sampler")
            return self.base.search_puct_batch(*args, **kwargs)
        finally:
            if previous is None:
                os.environ.pop(KEY, None)
            else:
                os.environ[KEY] = previous


def summarize(games, name):
    by_board = {}
    for g in games:
        blue = g.blue_name == name
        points = (1 + (g.winner if blue else -g.winner)) / 2
        by_board.setdefault(g.board_seed, {})["blue" if blue else "brown"] = points
    if 2 * len(by_board) != len(games) or any(len(v) != 2 for v in by_board.values()):
        raise RuntimeError("Missing duplicate board")
    paired = np.array([sum(v.values()) / 2 for v in by_board.values()])
    rng = np.random.default_rng(81566)
    means = rng.choice(paired, (10000, len(paired))).mean(axis=1)
    return dict(by_board=by_board, games=[asdict(g) for g in games],
                score_ci95=np.quantile(means, [0.025, 0.975]).tolist(),
                ply_caps=sum(g.end_reason == "ply_cap" for g in games))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    pairs = 2 if args.smoke else 160
    budgets = [4] if args.smoke else [64, 128]
    seed = 8_299_001 if args.smoke else 8_200_001
    target = ROOT / ("logs/chance_smoke.tmp" if args.smoke else "experiments/chance_comparison.json")
    target.parent.mkdir(exist_ok=True)
    lib = load_fast_mcts_lib()
    lib.mcts_chance_mode.argtypes = []
    lib.mcts_chance_mode.restype = ctypes.c_int
    config = dict(model=CKPT.name, sha256=sha256(CKPT.read_bytes()).hexdigest(),
                  source=sha256((ROOT / "halali/fast_mcts.cpp").read_bytes()).hexdigest(),
                  pairs=pairs, budgets=budgets, seed=seed, modes=list(MODES))
    data = dict(config=config, matches={}, complete=False)
    if target.exists() and not args.smoke:
        data = json.loads(target.read_text())
        if data["config"] != config:
            raise ValueError("Existing comparison uses different settings or inputs")
    device = torch.device("cuda")
    model = wrap_models({"Track6": load_frozen(CKPT, device)[0]}, max_graphs=192)["Track6"]

    def player(mode, sims):
        a = NeuralMCTSAgent(f"{mode}-P{sims}", model, device, num_sims=sims)
        a.searcher = ModeSearch(a.searcher, mode)
        return a

    for sims in budgets:
        baseline = player("baseline", sims)
        for mode in MODES[1:]:
            a = player(mode, sims)
            if a.name in data["matches"]:
                continue
            start = time.monotonic()
            summary, games = play_batched_duplicate_match(a, baseline, paired_boards=pairs, seed_offset=seed)
            result = summarize(games, a.name)
            result.update(summary=asdict(summary), seconds=round(time.monotonic() - start, 1))
            data["matches"][a.name] = result
            data["complete"] = len(data["matches"]) == len(budgets) * (len(MODES) - 1)
            tmp = target.with_suffix(".partial")
            tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
            tmp.replace(target)
            print(a.name, summary.a_wins, summary.a_draws, summary.a_losses,
                  summary.a_win_rate, result["score_ci95"], result["seconds"], flush=True)


if __name__ == "__main__":
    main()
