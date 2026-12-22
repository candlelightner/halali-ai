"""Fresh-board confirmation of mixed chance-node search (self-match + PFSP-5A + depth-4)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_chance_track18 import ChanceModeSearch, MODE_IDS, configure_chance_mode_lib

PARENT = ROOT / "checkpoints/track15_extended.pt"
PFSP5A = ROOT / "checkpoints/pfsp_league_s5a.pt"


def build_specs(smoke: bool) -> List[dict]:
    sims = 4 if smoke else 128
    self_pairs = 2 if smoke else 256
    out_pairs = 2 if smoke else 128
    base = 26_090_001 if smoke else 26_100_001
    return [
        dict(
            a="parent_mixed", b="parent_baseline",
            a_ckpt="parent", b_ckpt="parent", a_mode="mixed", b_mode="baseline",
            seed=base, pairs=self_pairs, sims=sims,
            group=f"mixed_vs_baseline_p{sims}_confirm", replicate=0,
        ),
        dict(
            a="parent_mixed", b="pfsp5a",
            a_ckpt="parent", b_ckpt="pfsp5a", a_mode="mixed", b_mode="baseline",
            seed=base + 100_000, pairs=out_pairs, sims=sims,
            group=f"mixed_vs_pfsp5a_p{sims}", replicate=0,
        ),
        dict(
            a="parent_baseline", b="pfsp5a",
            a_ckpt="parent", b_ckpt="pfsp5a", a_mode="baseline", b_mode="baseline",
            seed=base + 100_000, pairs=out_pairs, sims=sims,
            group=f"baseline_vs_pfsp5a_p{sims}", replicate=0,
        ),
        dict(
            a="parent_mixed", b="d4",
            a_ckpt="parent", b_ckpt="d4", a_mode="mixed", b_mode="baseline",
            seed=base + 200_000, pairs=out_pairs, sims=sims,
            group=f"mixed_vs_d4_p{sims}", replicate=0,
        ),
        dict(
            a="parent_baseline", b="d4",
            a_ckpt="parent", b_ckpt="d4", a_mode="baseline", b_mode="baseline",
            seed=base + 200_000, pairs=out_pairs, sims=sims,
            group=f"baseline_vs_d4_p{sims}", replicate=0,
        ),
    ]


def _run_match(spec: dict, searches: Dict[str, object], depth: int) -> dict:
    import numpy as np
    from eval.batched_arena import play_batched_duplicate_match
    from scripts.arena_track18 import _values
    from scripts.eval_track8_matched import SAFETY_LIMIT, board_values, record_match
    from scripts.eval_track13 import Player
    from scripts.eval_track16 import Classical

    class SeatPlayer(Player):
        def __init__(self, name: str, search: ChanceModeSearch, cfg: dict):
            super().__init__(name, search, cfg)
            self.adaptive = False
            self.chance_mode = search.chance_mode

        def report(self, records):
            out = super().report(records)
            out["chance_mode"] = self.chance_mode
            return out

    cfg = dict(
        seed=spec["seed"],
        pairs=spec["pairs"],
        classical_depth=depth,
        schedule=dict(base=spec["sims"]),
    )
    players = []
    snapshots: Dict[int, Tuple[int, int]] = {}
    try:
        for side in ("a", "b"):
            ckpt_key = spec[f"{side}_ckpt"]
            name = spec[side]
            if ckpt_key == "d4":
                pl = Classical(cfg)
                pl.name = name
            else:
                wrapped = ChanceModeSearch(searches[ckpt_key], spec[f"{side}_mode"], 0.15)
                pl = SeatPlayer(name, wrapped, cfg)
            players.append(pl)
        start = time.monotonic()
        summary, games = play_batched_duplicate_match(
            *players,
            paired_boards=spec["pairs"],
            seed_offset=spec["seed"],
            max_plies_safety=SAFETY_LIMIT,
            scores_at_350=snapshots,
        )
        seconds = time.monotonic() - start
    finally:
        for pl in players:
            if isinstance(pl, Classical):
                pl.pool.shutdown()

    full = record_match(summary, games, snapshots)
    values = board_values(full, spec["a"], spec["b"], spec["seed"], spec["pairs"])[:, :, 0, :]
    compute = {}
    for pl in players:
        if isinstance(pl, Classical):
            sides = [int(g.blue_name != pl.name) for g in games]
            compute[pl.name] = dict(
                depth=depth,
                moves=sum(g.move_count_by_player[i] for g, i in zip(games, sides)),
                seconds=sum(g.think_time_sec_by_player[i] for g, i in zip(games, sides)),
            )
        else:
            rep = pl.report(full["records"])
            compute[pl.name] = {
                k: rep[k]
                for k in ("moves", "sims", "inputs", "sims_per_move", "inputs_per_move", "seconds", "chance_mode")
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


def run(smoke: bool) -> dict:
    import torch
    from agents.fast_neural_mcts import FastBatchedChanceMCTS, load_fast_mcts_lib
    from scripts.arena_track18 import _validate_plan, _values, compare
    from scripts.collect_track15 import BucketedReplay
    from scripts.eval_track8_matched import BOOTSTRAPS, BOOTSTRAP_SEED, SAFETY_LIMIT, load_model
    from scripts.run_track9_distill import atomic, digest

    for p in (PARENT, PFSP5A):
        if not p.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {p}")

    specs = build_specs(smoke)
    _validate_plan(specs)
    depth = 1 if smoke else 4
    out = ROOT / ("logs" if smoke else "experiments") / "track18_confirm_games.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    cfg = dict(
        version=1,
        smoke=smoke,
        classical_depth=depth,
        specs=specs,
        checkpoints={
            "parent": dict(file=PARENT.name, sha256=digest(PARENT)),
            "pfsp5a": dict(file=PFSP5A.name, sha256=digest(PFSP5A)),
        },
        safety_limit=SAFETY_LIMIT,
        bootstrap=dict(seed=BOOTSTRAP_SEED, draws=BOOTSTRAPS, method="percentile"),
    )
    data = dict(config=cfg, matches=[], groups={}, contrasts={}, complete=False)
    if out.exists():
        data = json.loads(out.read_text())
        if data["config"] != cfg or [r["spec"] for r in data["matches"]] != specs[:len(data["matches"])]:
            raise ValueError(f"Incompatible confirmation plan in {out}")
        for row in data["matches"]:
            _values(row)

    def save():
        atomic(out, lambda f: f.write(json.dumps(data, allow_nan=False, separators=(",", ":")).encode()))

    configure_chance_mode_lib(load_fast_mcts_lib())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    searches: Dict[str, object] = {}
    for key, path in (("parent", PARENT), ("pfsp5a", PFSP5A)):
        model = load_model(path, device)
        s = FastBatchedChanceMCTS(model, device, fpu_reduction=0.15)
        if device.type == "cuda":
            s.puct_evaluator = BucketedReplay(model, device, s.score_weight)
        searches[key] = s

    for spec in specs[len(data["matches"]):]:
        row = _run_match(spec, searches, depth)
        data["matches"].append(row)
        save()
        print(
            f"Saved match {len(data['matches'])} {spec['group']} "
            f"seed={spec['seed']} pairs={spec['pairs']} "
            f"a_score={row['summary']['a_win_rate']:.4f} "
            f"margin={row['summary']['a_mean_score_diff']:+.2f} {row['seconds']:.1f}s",
            flush=True,
        )

    sims = 4 if smoke else 128
    data["groups"] = {g: compare(data, g) for g in dict.fromkeys(s["group"] for s in specs)}
    data["contrasts"] = {
        f"mixed_minus_baseline_vs_pfsp5a_p{sims}": compare(
            data, f"mixed_vs_pfsp5a_p{sims}", f"baseline_vs_pfsp5a_p{sims}"
        ),
        f"mixed_minus_baseline_vs_d4_p{sims}": compare(
            data, f"mixed_vs_d4_p{sims}", f"baseline_vs_d4_p{sims}"
        ),
    }
    data["complete"] = True
    save()
    print("Completed confirmation", out, flush=True)
    for k, v in data["groups"].items():
        ov = v["overall"]
        print(f"  {k}: {ov['score']*100:.2f}% [{ov['score_ci95'][0]*100:.2f}, {ov['score_ci95'][1]*100:.2f}] m={ov['margin']:+.2f}", flush=True)
    for k, v in data["contrasts"].items():
        ov = v["overall"]
        print(f"  CONTRAST {k}: {ov['score']*100:+.2f} pp [{ov['score_ci95'][0]*100:+.2f}, {ov['score_ci95'][1]*100:+.2f}]", flush=True)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    run(p.parse_args().smoke)
