"""Zero-training paired-board chance-mode & FPU search evaluation for Track 18.

Evaluates Track 15 extended (`checkpoints/track15_extended.pt`) against itself
with natural endings (`SAFETY_LIMIT`) across three arms sharing identical board
seeds at each budget so paired contrasts are exact:
  1. mixed_vs_baseline       (mixed,      fpu=0.15  vs baseline, fpu=0.15)
  2. randomized_vs_baseline  (randomized, fpu=0.15  vs baseline, fpu=0.15)
  3. fpu075_vs_baseline      (baseline,   fpu=0.075 vs baseline, fpu=0.15)

Outputs:
  --smoke     -> logs/track18_chance_games.json
  production  -> experiments/track18_chance_games.json
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ENV_KEY = "HALALI_CHANCE_MODE"
MODE_IDS: Dict[str, int] = {
    "baseline": 0,
    "grouped": 1,
    "randomized": 2,
    "mixed": 3,
}
DEFAULT_CHECKPOINT = ROOT / "checkpoints/track15_extended.pt"
SMOKE_BUDGETS: Tuple[Tuple[int, int], ...] = ((4, 23_099_001),)
PROD_BUDGETS: Tuple[Tuple[int, int], ...] = (
    (64, 23_100_001),
    (128, 23_200_001),
)
# Earlier Track 18 studies (audit, reanalysis, fresh, train, schedule, online, mix)
# occupy seeds strictly inside [18_000_000, 22_999_999].
EARLIER_TRACK18_SEED_RANGE = (18_000_000, 22_999_999)

ARMS: Tuple[Tuple[str, str, float, str, float], ...] = (
    ("mixed_vs_baseline", "mixed", 0.15, "baseline", 0.15),
    ("randomized_vs_baseline", "randomized", 0.15, "baseline", 0.15),
    ("fpu075_vs_baseline", "baseline", 0.075, "baseline", 0.15),
)


def _player_name(chance_mode: str, fpu: float) -> str:
    if chance_mode not in MODE_IDS:
        raise ValueError(f"Unknown chance mode: {chance_mode}")
    fpu_tag = f"{fpu:g}".replace("0.", "").replace(".", "p")
    return f"{chance_mode}_fpu{fpu_tag}"


def output_path(smoke: bool) -> Path:
    return ROOT / ("logs" if smoke else "experiments") / "track18_chance_games.json"


def configure_chance_mode_lib(lib):
    """Ensure ctypes signature is configured for mcts_chance_mode()."""
    if hasattr(lib, "mcts_chance_mode") and isinstance(lib.mcts_chance_mode, ctypes._CFuncPtr):
        lib.mcts_chance_mode.argtypes = []
        lib.mcts_chance_mode.restype = ctypes.c_int
    return lib


class ChanceModeSearch:
    """Per-player wrapper switching HALALI_CHANCE_MODE around each search call.

    halali/fast_mcts.cpp captures HALALI_CHANCE_MODE once inside mcts_batch_create.
    The arena calls both players serially, so wrapping search_puct_batch lets two
    agents use different chance modes and FPU reductions in the same match while
    restoring the process environment cleanly on exit.
    """

    def __init__(self, base, chance_mode: str, fpu_reduction: Optional[float] = None):
        if chance_mode not in MODE_IDS:
            raise ValueError(f"Unsupported chance mode '{chance_mode}'. Expected one of {sorted(MODE_IDS)}")
        self.base = base
        self.chance_mode = chance_mode
        self.expected_mode_id = MODE_IDS[chance_mode]
        self.fpu_reduction = float(base.fpu_reduction if fpu_reduction is None else fpu_reduction)
        configure_chance_mode_lib(self.base.lib)

    def search_puct_batch(self, *args, **kwargs):
        if abs(float(self.base.fpu_reduction) - self.fpu_reduction) > 1e-12:
            raise RuntimeError(
                f"Expected fpu_reduction={self.fpu_reduction}, got {self.base.fpu_reduction}"
            )
        previous = os.environ.get(ENV_KEY)
        try:
            os.environ[ENV_KEY] = self.chance_mode
            actual = int(self.base.lib.mcts_chance_mode())
            if actual != self.expected_mode_id:
                raise RuntimeError(
                    f"HALALI_CHANCE_MODE='{self.chance_mode}' mapped to {actual}, "
                    f"expected {self.expected_mode_id}"
                )
            return self.base.search_puct_batch(*args, **kwargs)
        finally:
            if previous is None:
                os.environ.pop(ENV_KEY, None)
            else:
                os.environ[ENV_KEY] = previous


def build_specs(
    smoke: bool = False,
    pairs: Optional[int] = None,
    budgets: Optional[List[Tuple[int, int]]] = None,
) -> List[dict]:
    """Construct the ordered paired-board match plan matching arena_track18 schema."""
    if pairs is None:
        pairs = 2 if smoke else 128
    if pairs < 1:
        raise ValueError(f"pairs must be >= 1, got {pairs}")
    schedule = tuple(budgets) if budgets is not None else (SMOKE_BUDGETS if smoke else PROD_BUDGETS)
    specs: List[dict] = []
    for sims, seed in schedule:
        if sims < 1 or seed < 0:
            raise ValueError(f"Invalid budget entry: sims={sims}, seed={seed}")
        for arm, a_mode, a_fpu, b_mode, b_fpu in ARMS:
            specs.append(
                dict(
                    a=_player_name(a_mode, a_fpu),
                    b=_player_name(b_mode, b_fpu),
                    seed=int(seed),
                    pairs=int(pairs),
                    sims=int(sims),
                    group=f"{arm}_p{sims}",
                    replicate=0,
                    a_mode=a_mode,
                    a_fpu=float(a_fpu),
                    b_mode=b_mode,
                    b_fpu=float(b_fpu),
                )
            )
    validate_seed_ranges(specs)
    return specs


def validate_seed_ranges(specs: List[dict]) -> None:
    """Verify no board seed overlaps earlier Track 18 experiments or duplicates within a group."""
    lo, hi = EARLIER_TRACK18_SEED_RANGE
    seen_groups = set()
    for s in specs:
        start = s["seed"]
        end = start + s["pairs"] - 1
        if not (end < lo or start > hi):
            raise ValueError(
                f"Seed range [{start}, {end}] overlaps earlier Track 18 range [{lo}, {hi}]"
            )
        key = (s["group"], s["replicate"], s["seed"], s["pairs"], s["sims"], s["b"])
        if key in seen_groups:
            raise ValueError(f"Duplicate match spec key: {key}")
        seen_groups.add(key)


def _run_match(spec: dict, searches: Dict[float, object], cfg_template: dict) -> dict:
    """Run one duplicate-board match with independent chance mode and FPU per seat."""
    from eval.batched_arena import play_batched_duplicate_match
    from scripts.arena_track18 import _values
    from scripts.eval_track8_matched import SAFETY_LIMIT, board_values, record_match
    from scripts.eval_track13 import Player

    class ChanceModePlayer(Player):
        def __init__(self, name: str, search: ChanceModeSearch, cfg: dict):
            super().__init__(name, search, cfg)
            self.adaptive = False
            self.chance_mode = search.chance_mode
            self.fpu_reduction = search.fpu_reduction

        def report(self, records):
            out = super().report(records)
            out["chance_mode"] = self.chance_mode
            out["fpu_reduction"] = self.fpu_reduction
            return out

    cfg = dict(
        seed=spec["seed"],
        pairs=spec["pairs"],
        schedule=dict(base=spec["sims"]),
    )
    a_search = ChanceModeSearch(searches[spec["a_fpu"]], spec["a_mode"], spec["a_fpu"])
    b_search = ChanceModeSearch(searches[spec["b_fpu"]], spec["b_mode"], spec["b_fpu"])
    players = [
        ChanceModePlayer(spec["a"], a_search, cfg),
        ChanceModePlayer(spec["b"], b_search, cfg),
    ]
    snapshots: Dict[int, Tuple[int, int]] = {}
    start = time.monotonic()
    summary, games = play_batched_duplicate_match(
        *players,
        paired_boards=spec["pairs"],
        seed_offset=spec["seed"],
        max_plies_safety=SAFETY_LIMIT,
        scores_at_350=snapshots,
    )
    seconds = time.monotonic() - start

    full = record_match(summary, games, snapshots)
    values = board_values(full, spec["a"], spec["b"], spec["seed"], spec["pairs"])[:, :, 0, :]
    import numpy as np

    compute = {}
    for player in players:
        report = player.report(full["records"])
        compute[player.name] = {
            k: report[k]
            for k in (
                "moves",
                "sims",
                "inputs",
                "sims_per_move",
                "inputs_per_move",
                "seconds",
                "chance_mode",
                "fpu_reduction",
            )
        }
    if sum(c["moves"] for c in compute.values()) != sum(g.plies for g in games):
        raise ValueError(f"Match move count mismatch for {spec}")
    compact = dict(
        spec=spec,
        seconds=round(seconds, 3),
        compute=compute,
        summary={k: v for k, v in full["summary"].items() if k != "telemetry"},
        scores=np.concatenate((values[:, :, 0], values[:, :, 1]), axis=1).tolist(),
    )
    _values(compact)
    return compact


def compute_contrasts(data: dict) -> dict:
    """Compute exact paired contrasts between arms sharing board seeds at each budget."""
    from scripts.arena_track18 import compare

    groups = list(dict.fromkeys(s["group"] for s in data["config"]["specs"]))
    budgets = sorted({s["sims"] for s in data["config"]["specs"]})
    contrasts = {}
    for sims in budgets:
        pairs = (
            (f"mixed_vs_baseline_p{sims}", f"randomized_vs_baseline_p{sims}"),
            (f"mixed_vs_baseline_p{sims}", f"fpu075_vs_baseline_p{sims}"),
            (f"randomized_vs_baseline_p{sims}", f"fpu075_vs_baseline_p{sims}"),
        )
        for g1, g2 in pairs:
            if g1 in groups and g2 in groups:
                a_label = g1.replace(f"_vs_baseline_p{sims}", "")
                b_label = g2.replace(f"_vs_baseline_p{sims}", "")
                contrasts[f"{a_label}_minus_{b_label}_p{sims}"] = compare(data, g1, g2)
    return contrasts


def run(
    smoke: bool = False,
    checkpoint: Optional[Path] = None,
    pairs: Optional[int] = None,
    out_path: Optional[Path] = None,
) -> dict:
    import torch

    from agents.fast_neural_mcts import FastBatchedChanceMCTS, load_fast_mcts_lib
    from scripts.arena_track18 import _validate_plan, _values, compare
    from scripts.collect_track15 import BucketedReplay
    from scripts.eval_track8_matched import (
        BOOTSTRAPS,
        BOOTSTRAP_SEED,
        SAFETY_LIMIT,
        load_model,
    )
    from scripts.run_track9_distill import atomic, digest

    ckpt = Path(checkpoint) if checkpoint is not None else DEFAULT_CHECKPOINT
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    path = Path(out_path) if out_path is not None else output_path(smoke)
    path.parent.mkdir(parents=True, exist_ok=True)

    specs = build_specs(smoke=smoke, pairs=pairs)
    _validate_plan(specs)
    lib = configure_chance_mode_lib(load_fast_mcts_lib())
    # Verify all required chance modes round-trip cleanly before launching GPU eval.
    prev_env = os.environ.get(ENV_KEY)
    try:
        for mode in ("baseline", "randomized", "mixed"):
            os.environ[ENV_KEY] = mode
            if int(lib.mcts_chance_mode()) != MODE_IDS[mode]:
                raise RuntimeError(f"Chance mode self-check failed for {mode}")
    finally:
        if prev_env is None:
            os.environ.pop(ENV_KEY, None)
        else:
            os.environ[ENV_KEY] = prev_env

    cfg = dict(
        version=1,
        smoke=smoke,
        checkpoint=dict(file=ckpt.name, sha256=digest(ckpt)),
        fast_mcts_sha256=digest(ROOT / "halali/fast_mcts.cpp"),
        specs=specs,
        safety_limit=SAFETY_LIMIT,
        modes=dict(MODE_IDS),
        scores="A as blue, A as brown, A blue margin, A brown margin. Natural endings, draws 0.5.",
        inputs="Root and leaf rows excluding padding and graph setup",
        bootstrap=dict(
            seed=BOOTSTRAP_SEED,
            draws=BOOTSTRAPS,
            method="percentile",
            coverage="Pointwise 95% conditional on frozen checkpoint",
            unit="Whole boards (paired across both colors and shared across arms at each budget)",
        ),
    )
    data = dict(config=cfg, matches=[], groups={}, contrasts={}, complete=False)
    if path.exists():
        data = json.loads(path.read_text())
        if cfg != data["config"] or [r["spec"] for r in data["matches"]] != specs[: len(data["matches"])]:
            raise ValueError(f"Incompatible match plan, checkpoint, or result order in {path}")
        for row in data["matches"]:
            _values(row)

    def save():
        atomic(path, lambda f: f.write(json.dumps(data, allow_nan=False, separators=(",", ":")).encode()))

    pending = specs[len(data["matches"]) :]
    if pending:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_model(ckpt, device)
        shared_eval = BucketedReplay(model, device, 0.08) if device.type == "cuda" else None
        fpu_values = sorted({s["a_fpu"] for s in specs} | {s["b_fpu"] for s in specs})
        searches: Dict[float, FastBatchedChanceMCTS] = {}
        for fpu in fpu_values:
            search = FastBatchedChanceMCTS(model, device, fpu_reduction=fpu)
            if shared_eval is not None:
                search.puct_evaluator = shared_eval
            searches[fpu] = search

        for spec in pending:
            row = _run_match(spec, searches, cfg)
            data["matches"].append(row)
            save()
            print(
                "Saved match",
                len(data["matches"]),
                spec["group"],
                f"seed={spec['seed']}",
                f"pairs={spec['pairs']}",
                f"a_score={row['summary']['a_win_rate']:.4f}",
                f"margin={row['summary']['a_mean_score_diff']:+.2f}",
                f"{row['seconds']:.1f}s",
                flush=True,
            )

    data["groups"] = {
        group: compare(data, group)
        for group in dict.fromkeys(s["group"] for s in specs)
    }
    data["contrasts"] = compute_contrasts(data)
    data["complete"] = True
    save()
    print(f"Complete {path}", flush=True)
    for group, stats in data["groups"].items():
        ov = stats["overall"]
        print(
            f"  {group}: score={ov['score']:.4f} ci95={ov['score_ci95']} "
            f"margin={ov['margin']:+.2f}",
            flush=True,
        )
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="2 paired boards at P4 -> logs/track18_chance_games.json")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Override checkpoint path (default: checkpoints/track15_extended.pt)")
    parser.add_argument("--pairs", type=int, default=None, help="Override paired board count per arm/budget")
    parser.add_argument("--out", type=Path, default=None, help="Override output JSON path")
    args = parser.parse_args()
    run(smoke=args.smoke, checkpoint=args.checkpoint, pairs=args.pairs, out_path=args.out)


if __name__ == "__main__":
    main()
