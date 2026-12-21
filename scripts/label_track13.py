"""Screen fresh Track 6 disagreements, then label both arms on new hidden boards."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.collect_track12 import save, PARENT
from scripts.paired_track12 import digest, layouts, play_pairs
from scripts.track12_states import unpack


def read_sources():
    src = ROOT / "data/track13/track12_positions.json"
    scan = ROOT / "experiments/track13/track12_search.json"
    audit = json.loads(scan.read_text())
    samples = json.loads(src.read_text())["samples"]
    cfg = audit["config"]
    assert audit["complete"] and cfg["source"] == digest(src)
    assert cfg["collection"]["seed"] == 13_120_001 and cfg["collection"]["sha256"] == digest(PARENT)
    assert cfg["budgets"] == [32, 64, 128, 256, 512, 1024]
    assert len(samples) == len(audit["rows"])
    return samples, audit["rows"], digest(scan)


def heldout():
    return {case["public_state"] for name in ("", "track12_replication")
            for case in json.loads((ROOT / "experiments" / name / "track12_review.json").read_text())["cases"]}


def selection(samples, rows, smoke):
    # A stable initial random sample serves as the control, independent of all outcomes.
    rng = np.random.default_rng(13_410_001)
    pools = defaultdict(list)
    excluded = heldout()
    for i, row in enumerate(rows):
        if (row["phase"] not in ("middle", "late") or row["base"]["action"] == row["deep"]["action"]
                or row["played"] != row["base"]["action"] or samples[i]["state"] in excluded):
            continue
        if layouts(unpack(samples[i]["state"])) < 16:
            continue
        pools[row["side"] + "_" + row["phase"]].append(i)
    assert len(pools) == 4
    for ids in pools.values():
        rng.shuffle(ids)
    pools = {k: v[:3 if smoke else 112] for k, v in sorted(pools.items())}
    take = 1 if smoke else min(32, min(map(len, pools.values()))//2)
    if take < (1 if smoke else 16):
        raise RuntimeError(f"Too few disagreements for matched arms: {list(map(len, pools.values()))}")
    return pools, take


def benefits(records):
    scores = defaultdict(list)
    for r in records:
        scores[r["id"]].append((r["deep"][0]-r["base"][0])/2)
    return {i: float(np.mean(v)) for i, v in scores.items()}


def label(smoke):
    samples, rows, fingerprint = read_sources()
    folder = ROOT / ("logs" if smoke else "experiments")
    pools, take = selection(samples, rows, smoke)
    base_cfg = dict(version=1, smoke=smoke, sims=4 if smoke else 64, batch=16 if smoke else 192,
                    source=fingerprint, per_group=take, groups={k:len(v) for k,v in pools.items()})
    screen_path = folder / "track13_screen.json"
    ids = sorted(i for group in pools.values() for i in group)
    print("Screen pools", base_cfg["groups"], "taking", take, "per group per arm")
    play_pairs(samples, rows, ids, dict(base_cfg, seed=13_420_001, draws=2 if smoke else 8), screen_path)
    print("Stage finished screening")
    screen = json.loads(screen_path.read_text())
    assert screen["complete"]
    scores = benefits(screen["records"])
    control, target = [], []
    rng = np.random.default_rng(13_430_001)
    for group in pools.values():
        control.extend(group[:take])
        # Include reversals where the shallower move is better. Randomize ties independently.
        target.extend(sorted(group, key=lambda i: (-abs(scores[i]), rng.random()))[:take])
    assert len(control) == len(target) == 4*take
    cfg = dict(base_cfg, seed=13_440_001, draws=3 if smoke else 16,
               screen=digest(screen_path), control=control, target=target,
               method="Largest absolute paired score changes vs uniform within side and phase")
    print("Shared positions", len(set(control) & set(target)))
    play_pairs(samples, rows, sorted(set(control+target)), cfg, folder / "track13_labels.json")
    print("Stage finished fresh labels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run a tiny label test on the full scan")
    label(parser.parse_args().smoke)
