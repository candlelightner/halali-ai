"""Two learning rates x two checkpoints, paired against the incumbent on new boards."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from halali.engine import transform_obs_batch
from scripts.reanalyse_track18 import fingerprint
from scripts.arena_track18 import compare, play
from scripts.train_track18 import (DEVICE, PARENT, digest, evaluate, fit, load_model,
                                   read, save)

RATES = {"high": 4e-5, "low": 1e-5}


def dataset(source, baseline, smoke, return_excluded=False):
    """Remove all orientations of every held-out input across the three splits."""
    parts, groups, offsets = [], [], []
    excluded = set()
    offset = 0
    for rep in range(3):
        path = source / f"track18_fresh_{rep}.npz"
        if digest(path) != baseline["config"]["inputs"][path.name]:
            raise ValueError("Changed game archive")
        cfg, ids, part = read(path, True, smoke)
        if cfg["replicate"] != rep or cfg["seed"] != 18_400_001 + 10_000*rep:
            raise ValueError("Unexpected game seeds")
        h = cfg["holdout"]
        for chunk in np.array_split(part["obs"][ids < 2*h].astype(np.float16), 16):
            if len(chunk):
                for sym in range(8):
                    excluded.update(map(fingerprint, transform_obs_batch(chunk, np.full(len(chunk), sym))))
        parts.append(part)
        groups.append((ids, h))
        offsets.append(offset)
        offset += len(ids)
    splits, stats = [], []
    for part, (ids, h), offset in zip(parts, groups, offsets):
        keep = np.array([fingerprint(row) not in excluded for row in part["obs"].astype(np.float16)])
        train = np.flatnonzero((ids >= 2*h) & keep)
        n = len(np.unique(ids[train]))
        if n != cfg["games"] - 2*h:
            raise ValueError("Not every training game represented")
        stats.append(dict(games=n, retained=len(train), excluded=int((ids >= 2*h).sum()-len(train))))
        splits.append(dict(train=train+offset, tune=np.flatnonzero((ids >= h) & (ids < 2*h))+offset,
                           test=np.flatnonzero(ids < h)+offset))
    tensors = {k: torch.from_numpy(np.concatenate([part[k] for part in parts])).cuda() for k in parts[0]}
    if return_excluded:
        return tensors, splits, stats, excluded
    return tensors, splits, stats


def run(smoke, arena):
    dest = ROOT / ("logs" if smoke else "checkpoints")
    reports = ROOT / ("logs" if smoke else "experiments")
    source = ROOT / ("logs" if smoke else "data")
    training = reports / "track18_training.json"
    baseline = json.loads(training.read_text())
    path = reports / "track18_schedule.json"
    original = baseline["config"]
    if not baseline["complete"] or original["inputs"][PARENT.name] != digest(PARENT):
        raise ValueError("Expected complete original study and frozen parent")
    if original["smoke"] != smoke or original["steps"] != (8 if smoke else 512):
        raise ValueError("Unexpected baseline configuration")
    cfg = dict(version=2, smoke=smoke, training=digest(training), rates=RATES,
               early=original["steps"]//8, late=original["steps"], parent=digest(PARENT),
               comparison="Two starting rates, common cosine floor 5e-6 and 512-step horizon. "
                          "Short fit is a prefix. Paired pointwise contrasts share boards and opponent.")
    cfg["pooling"] = "One shared pool of three train splits, three optimizer seeds. Exclude all holdouts and D4 equivalents. Equal 512 updates at each rate."
    result = dict(config=cfg, replicas={}, fits={}, complete=False)
    if path.exists():
        result = json.loads(path.read_text())
        if cfg != result["config"]:
            raise ValueError("Schedule configuration changed")
    roster = {"parent": PARENT}
    groups = [rate+suffix for rate in RATES for suffix in ("_early", "_late", "_pooled")]
    for rep in range(3):
        for group in groups:
            key = f"{group}_{rep}"
            roster[key] = dest / f"track18_{key}.pt"
            if key in result["fits"] and digest(roster[key]) != result["fits"][key]["sha256"]:
                raise ValueError("Inconsistent saved model " + key)
    if arena:
        if not result["complete"] or len(result["fits"]) != 18:
            raise ValueError("Incomplete fits")
        specs = [dict(a=f"{group}_{rep}", b="parent", group=group, replicate=rep,
                      seed=(18_900_001 if smoke else 19_100_001) + rep*10_000,
                      pairs=2 if smoke else 128, sims=4 if smoke else 64)
                 for rep in range(3) for group in groups]
        matches = reports / "track18_schedule_games.json"
        data = play(matches, roster, specs, smoke)
        contrasts = [("low_early", "high_early"), ("low_late", "high_late"),
                     ("high_pooled", "high_late"), ("low_pooled", "low_late"),
                     ("low_early", "low_late"), ("high_early", "high_late")]
        data["contrasts"] = {a+"_minus_"+b: compare(data, a, b) for a,b in contrasts}
        save(matches, data)
        print("Finished paired schedule contrasts", flush=True)
        return
    data, splits, coverage = dataset(source, baseline, smoke)
    result["coverage"] = coverage
    combined = np.concatenate([split["train"] for split in splits])
    for rep, pools in enumerate(splits):
        stats = dict(train=len(pools["train"]), pooled=len(combined))
        stats["parent_tune"] = evaluate(load_model(PARENT, DEVICE), data, pools["tune"])
        result["replicas"][str(rep)] = stats
        for label, rate in RATES.items():
            short, long = f"{label}_early_{rep}", f"{label}_late_{rep}"
            pooled = f"{label}_pooled_{rep}"
            if pooled not in result["fits"]:
                result["fits"][pooled] = fit("base", rep, dict(original, lr=rate), data,
                                              dict(pools, train=combined), roster[pooled])
                save(path, result)
            if short in result["fits"] and long in result["fits"]:
                continue
            start = time.monotonic()
            full = fit("base", rep, dict(original, lr=rate), data, pools, roster[long],
                       early=(cfg["early"], roster[short]))
            model = load_model(roster[short], DEVICE)
            result["fits"][short] = dict(sha256=digest(roster[short]), steps=cfg["early"],
                                       tune=evaluate(model, data, pools["tune"]),
                                       test=evaluate(model, data, pools["test"]))
            result["fits"][long] = full
            print("Saved rate", rep, label, round(time.monotonic()-start, 2), flush=True)
            save(path, result)
            del model
    result["complete"] = True
    save(path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--arena", action="store_true")
    args = parser.parse_args()
    run(args.smoke, args.arena)
