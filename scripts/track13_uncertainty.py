"""Separate sensitivity to the hidden deal from sensitivity to one action.

Use the random Track 12 screens, before shortlisting on perceived gains.
Decision weight is uniform within each report, with source-game bootstraps.
"""
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.summarize_track12 import read


def deal_change(x):
    """Fraction of ordered pairs of different draws with different W/D/L results."""
    if len(x) == 1:  # exactly one possible deal in the Track 12 protocol
        return 0.
    return float((x[:, None] != x).sum() / (len(x)*(len(x)-1)))


def measurement(rows):
    a, b = [np.array([row[k][0] for row in rows]) for k in ("base", "deep")]
    assert len(set(r["draw"] for r in rows)) == len(rows) and len(rows) in (1, 8)
    d = (b-a) / 2
    # E[d_i*d_j] for independent deals is the square of the true expected
    # score difference at this decision. The sample estimate can be negative.
    squared = ((d.sum()**2 - d@d) / (len(d)*(len(d)-1))) if len(d)>1 else float(d[0]**2)
    return dict(deal_change_p64=deal_change(a), deal_change_p512=deal_change(b),
                action_change=float(np.mean(a != b)), better=float(np.mean(b > a)),
                worse=float(np.mean(b < a)), score_delta=float(d.mean()), mean_square=squared)


def summarize(rows, rng):
    ids, idx = np.unique([r[0] for r in rows], return_inverse=True)
    names = list(rows[0][1])
    y = np.array([list(r[1].values()) for r in rows])
    counts = np.bincount(idx)
    total = np.zeros((len(ids), y.shape[1]))
    np.add.at(total, idx, y)
    w = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=5000)
    boot = (w @ total) / (w @ counts)[:, None]
    return dict(positions=len(rows), games=len(ids), metrics={
        k: dict(mean=float(y[:, j].mean()), ci95=np.quantile(boot[:, j], [.025, .975]).tolist())
        for j,k in enumerate(names)})


def main():
    grouped = defaultdict(list)
    for cohort, subdir in enumerate(("", "track12_replication")):
        folder = ROOT / "experiments" / subdir
        scan = read(folder / "track12_search.json")["rows"]
        records = read(folder / "track12_screen.json")["records"]
        pairs = defaultdict(list)
        for r in records:
            pairs[r["id"]].append(r)
        for i, group in pairs.items():
            pos = scan[i]
            assert pos["base"]["action"] != pos["deep"]["action"]
            item = (cohort * 256 + pos["game"], measurement(group))
            grouped[pos["phase"]].append(item)
            grouped["all"].append(item)
    assert len(grouped["all"]) == 640
    rng = np.random.default_rng(13462001)
    out = dict(method="Track 12 initial screens, equal decision weight, bootstrap 5000 whole games. "
                      "Both sides use P64 after the chosen action. Change refers to a different win, "
                      "draw or loss. Mean_square is a cross-draw estimate of squared expected score "
                      "difference per decision. Deals sampled with replacement conditional on public state.",
               groups={k:summarize(v, rng) for k,v in grouped.items()})
    path = ROOT / "experiments/track13_uncertainty.json"
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for k,v in out["groups"].items():
        print(k, {name:round(m["mean"],4) for name,m in v["metrics"].items()})


if __name__ == "__main__":
    main()
