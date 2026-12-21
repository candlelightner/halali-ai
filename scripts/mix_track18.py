"""Confirm public replay refresh at 1,152 games with fixed lighter update schedule."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts.arena_track18 import compare, play
from scripts.reanalyse_track18 import fingerprint
from scripts.schedule_track18 import dataset
from scripts.train_track18 import PARENT, digest, fit, read, save


def run(smoke, arena):
    reports = ROOT / ("logs" if smoke else "experiments")
    dest = ROOT / ("logs" if smoke else "checkpoints")
    source = ROOT / ("logs" if smoke else "data")
    baseline = json.loads((reports / "track18_training.json").read_text())
    reference = reports / "track18_schedule.json"
    rates = json.loads(reference.read_text())
    cfg = dict(baseline["config"], lr=1e-5)
    if (not rates["complete"] or rates["config"]["rates"]["low"] != cfg["lr"]
            or rates["config"]["training"] != digest(reports / "track18_training.json")
            or cfg["smoke"] != smoke or digest(PARENT) != cfg["inputs"][PARENT.name]):
        raise ValueError("Incompatible schedule controls")
    config = dict(smoke=smoke, controls=digest(reference), lr=cfg["lr"], steps=cfg["steps"],
                  batch=cfg["batch"], replace_seed=22_000_001,
                  treatment="Replace random fresh rows with all eligible refreshed rows. "
                            "One shared mixture, matched optimizer and augmentation seeds.",
                  endpoint="Direct mix vs pooled control on 128 new paired boards per seed at P64")
    path = reports / "track18_mix.json"
    result = dict(config=config, fits={}, complete=False)
    if path.exists():
        result = json.loads(path.read_text())
        if config != result["config"]:
            raise ValueError("Changed mixture")
    roster = {"parent": PARENT}
    for rep in range(3):
        for label in ("mix", "low_pooled"):
            name = f"{label}_{rep}"
            roster[name] = dest / f"track18_{name}.pt"
            fits = result["fits"] if label == "mix" else rates["fits"]
            if name in fits and digest(roster[name]) != fits[name]["sha256"]:
                raise ValueError("Model changed " + name)
    if arena:
        if not result["complete"] or len(result["fits"]) != 3:
            raise ValueError("Incomplete fits")
        specs = []
        for group in ("mix_vs_pooled", "mix_vs_parent", "pooled_vs_parent"):
            for rep in range(3):
                a, b = f"mix_{rep}", f"low_pooled_{rep}"
                specs.append(dict(a=b if group == "pooled_vs_parent" else a,
                                  b=b if group == "mix_vs_pooled" else "parent",
                                  seed=(22_100_001 if not smoke else 22_200_001)+10_000*rep,
                                  pairs=2 if smoke else 128, sims=4 if smoke else 64,
                                  group=group, replicate=rep))
        matches = reports / "track18_mix_games.json"
        report = play(matches, roster, specs, smoke)
        report["difference_vs_parent"] = compare(report, "mix_vs_parent", "pooled_vs_parent")
        save(matches, report)
        print("Completed mixture analysis", flush=True)
        return
    archive = source / "track18_reanalysis.npz"
    if digest(archive) != cfg["inputs"][archive.name]:
        raise ValueError("Reanalysis mismatch")
    _, _, old = read(archive, False, smoke)
    data, splits, coverage, excluded = dataset(source, baseline, smoke, return_excluded=True)
    if coverage != rates["coverage"]:
        raise ValueError("Selection mismatch")
    allowed = np.flatnonzero([fingerprint(row.astype(np.float16)) not in excluded for row in old["obs"]])
    original = np.concatenate([split["train"] for split in splits])
    rng = np.random.default_rng(config["replace_seed"])
    replaced = rng.choice(len(original), len(allowed), replace=False)
    mixed = original.copy()
    mixed[replaced] = len(data["obs"]) + np.arange(len(allowed))
    for k in data:
        data[k] = torch.cat((data[k], torch.from_numpy(old[k][allowed]).cuda()))
    games = []
    for rep, split in enumerate(splits):
        with np.load(source / f"track18_fresh_{rep}.npz", allow_pickle=False) as raw:
            ids = raw["ids"]
            offset = sum(sum(len(v) for v in s.values()) + c["excluded"]
                         for s,c in zip(splits[:rep],coverage[:rep]))
            retained = split["train"][np.isin(split["train"], mixed)] - offset
            games.append(len(np.unique(ids[retained])))
    result["coverage"] = dict(training_rows=len(mixed), refreshed=len(allowed),
                              excluded=len(old["obs"])-len(allowed), fresh_games=games)
    print("Coverage", result["coverage"], flush=True)
    if not smoke and sum(games) != 1152:
        raise ValueError("A fresh game was dropped")
    for rep, split in enumerate(splits):
        name = f"mix_{rep}"
        if name in result["fits"]:
            continue
        result["fits"][name] = fit("base", rep, cfg, data, dict(split, train=mixed), roster[name])
        save(path, result)
        print("Saved mixture", name, flush=True)
    result["complete"] = True
    save(path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--arena", action="store_true")
    args = parser.parse_args()
    run(args.smoke, args.arena)
