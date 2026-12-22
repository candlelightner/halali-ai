"""Evaluate Track 18 v2 and schedule checkpoints on the held-out Track 18 test sets."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from scripts.eval_track8_matched import load_model
from scripts.schedule_track18 import dataset
from scripts.train_track18 import DEVICE, PARENT, digest, evaluate, save


def main():
    baseline = json.loads((ROOT / "experiments/track18_training.json").read_text())
    data, splits, _ = dataset(ROOT / "data", baseline, smoke=False)
    candidates = [("parent", PARENT)]
    for group in ("high_pooled", "low_pooled", "mix", "v2"):
        for rep in range(3):
            p = ROOT / f"checkpoints/track18_{group}_{rep}.pt"
            if p.is_file():
                candidates.append((f"{group}_{rep}", p))

    results = {}
    for name, path in candidates:
        net = load_model(path, DEVICE)
        per_rep = [evaluate(net, data, split["test"]) for split in splits]
        mean = {k: sum(r[k] for r in per_rep) / len(per_rep) for k in per_rep[0]}
        results[name] = dict(file=path.name, sha256=digest(path), per_rep=per_rep, mean=mean)
        del net
        torch.cuda.empty_cache()
        print(
            f"{name:16s} ce={mean['policy_ce']:.4f} agree={mean['agreement']*100:.2f}% "
            f"brier={mean['brier']:.4f} oce={mean['outcome_ce']:.4f} "
            f"root_mse={mean['root_mse']:.4f} mae={mean['margin_mae_points']:.2f}",
            flush=True,
        )

    out = ROOT / "experiments/track18_diag.json"
    save(out, dict(test_splits=[len(s["test"]) for s in splits], results=results))
    print("Saved", out, flush=True)


if __name__ == "__main__":
    main()
