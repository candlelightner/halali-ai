"""Summarize matched Track 12 continuations without loading the engine or GPU."""
import argparse
from collections import defaultdict
import hashlib
import json
import sys
from math import log, sqrt
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.track12_config import folder as cohort_folder
REPS = 5000
SEED = 12123001
METRICS = ("score", "wins", "margin")


def read(path):
    data = json.loads(path.read_text())
    if data["complete"] is not True:
        raise ValueError(f"Incomplete input {path}")
    if "records" in data:
        records = data["records"]
        if len(records) != data.get("total", len(records)):
            raise ValueError(f"Missing pairs in {path}")
        if "ids" in data and set(data["ids"]) != {r["id"] for r in records}:
            raise ValueError(f"Wrong position IDs in {path}")
        for stage in ("search", "screen"):
            digest = data.get("config", {}).get(stage + "_sha256")
            source = path.with_name(f"track12_{stage}.json")
            if digest and digest != hashlib.sha256(source.read_bytes()).hexdigest():
                raise ValueError(f"Stale {stage} reference in {path}")
    return data


def groups(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[key(row)].append(row)
    return dict(sorted(result.items()))


def agreement(rows, budgets):
    n = len(rows)
    actions = np.asarray([r["actions"] for r in rows]).reshape(n, len(budgets))
    matches = {
        f"{a}_vs_{b}": float(np.mean(actions[:, i] == actions[:, j])) if n else None
        for i, a in enumerate(budgets) for j, b in enumerate(budgets) if i < j
    }
    return dict(positions=n, games=len({r["game"] for r in rows}),
                disagreements=int(np.sum(actions[:, 1] != actions[:, -2])),
                played_matches_base=sum(r["played"] == r["actions"][1] for r in rows),
                agreement=matches)


def classify(row, budget):
    base, deep = row["base"], row["deep"]
    final = row["actions"][-1]
    lead = row["ahead"]
    confidence = row["top_visits"][1] / budget

    def exposure(action):
        if action["safe"] is None:
            return "unknown"
        return "safe" if action["safe"] else "exposed"

    return dict(side=row["side"], phase=row["phase"],
                side_phase=f'{row["side"]}_{row["phase"]}',
                kind=f'{base["kind"]}_to_{deep["kind"]}',
                exposure=f"{exposure(base)}_to_{exposure(deep)}",
                standing="ahead" if lead > 0 else "behind" if lead < 0 else "tied",
                final_choice="base" if final == base["action"] else
                             "deep" if final == deep["action"] else "other",
                confidence="under_25" if confidence < .25 else
                           "25_to_under_50" if confidence < .50 else
                           "50_to_under_75" if confidence < .75 else "75_plus")


def paired(records):
    """Return layout x arm x metric, preserving pairing before averaging."""
    if len({r["draw"] for r in records}) != len(records):
        raise ValueError(f'Duplicate draw for {records[0]["id"]}')
    data = np.asarray([[r["base"], r["deep"]] for r in records], dtype=float)
    outcome = data[:, :, 0]
    if not np.isin(outcome, [-1, 0, 1]).all():
        raise ValueError("Invalid outcome")
    return np.stack(((outcome + 1) / 2, outcome == 1, data[:, :, 1]), axis=-1)


def bounded_ci(mean, n, family=1):
    # Hoeffding for independent paired score differences in [-1, 1].
    radius = sqrt(2 * log(2 * family / .05) / n)
    return [max(-1., mean - radius), min(1., mean + radius)]


def individual(row, values, family):
    n = len(values)
    diff = values[:, 1] - values[:, 0]
    result = dict(id=row["id"], game=row["game"], ply=row["ply"], hidden=row["hidden"],
                  draws=n, **row["labels"])
    for j, name in enumerate(METRICS):
        result[name] = dict(base=values[:, 0, j].mean(), deep=values[:, 1, j].mean(),
                            delta=diff[:, j].mean(),
                            se=diff[:, j].std(ddof=1) / sqrt(n) if n > 1 else None)
    score = result["score"]
    score.update(improved=int(sum(diff[:, 0] > 0)), worsened=int(sum(diff[:, 0] < 0)),
                 unchanged=int(sum(diff[:, 0] == 0)))
    if row["hidden"]:
        score["ci95"] = bounded_ci(score["delta"], n)
        score["simultaneous_ci95"] = bounded_ci(score["delta"], n, family)
    return result


def pooled(rows, rng):
    n = len(rows)
    if not n:
        return dict(positions=0, games=0, draws=0)
    means = np.stack([r["means"] for r in rows])
    delta = means[:, 1] - means[:, 0]
    games, index = np.unique([r["game"] for r in rows], return_inverse=True)
    count = len(games)
    out = dict(positions=n, games=count, draws=sum(r["draws"] for r in rows),
               outcome_changes=sum(r["changes"] for r in rows))
    if count > 1:
        totals = np.zeros((count, len(METRICS)))
        np.add.at(totals, index, delta)
        sizes = np.bincount(index)
        # One game draw carries all decisions from that game, with multiplicity.
        estimates = np.empty((REPS, len(METRICS)))
        for start in range(0, REPS, 250):
            block = estimates[start:start + 250]
            sample = rng.integers(count, size=(len(block), count))
            block[:] = totals[sample].sum(axis=1) / sizes[sample].sum(axis=1)[:, None]
        limits = np.quantile(estimates, [.025, .975], axis=0)
    for j, name in enumerate(METRICS):
        degenerate = count > 1 and np.ptp(totals[:, j] / sizes) == 0
        out[name] = dict(base=means[:, 0, j].mean(), deep=means[:, 1, j].mean(),
                         delta=delta[:, j].mean(), constant_game_effect=bool(degenerate),
                         ci95=limits[:, j].tolist() if count > 1 and not degenerate else None)
    return out


def summarize(records, lookup, seed):
    rng = np.random.default_rng(seed)
    by_id = groups(records, lambda r: r["id"])
    decisions, positions = [], []
    for key, draws in by_id.items():
        row = lookup[key]
        if row["base"]["action"] == row["deep"]["action"]:
            raise ValueError(f"Undisputed position {key}")
        values = paired(draws)
        changes = int(np.count_nonzero(values[:, 0, 0] != values[:, 1, 0]))
        positions.append(dict(row, means=values.mean(axis=0), draws=len(draws), changes=changes))
        decisions.append(individual(row, values, len(by_id)))
    result = dict(all=pooled(positions, rng),
                  hidden=pooled([r for r in positions if r["hidden"]], rng),
                  revealed=pooled([r for r in positions if not r["hidden"]], rng),
                  decisions=decisions)
    if positions:
        for label in positions[0]["labels"]:
            buckets = groups(positions, lambda r: r["labels"][label])
            result["by_" + label] = {k: pooled(v, rng) for k, v in buckets.items()}
    return result


def main(smoke):
    folder = cohort_folder(smoke)
    scan = read(folder / "track12_search.json")
    budgets = scan["config"]["budgets"]
    rows = scan["rows"]
    lookup = {r["id"]: r for r in rows}
    if len(rows) != len(lookup):
        raise ValueError("Duplicate position ID")
    for row in rows:
        row["labels"] = classify(row, budgets[1])
    search = dict(budgets=budgets, base=budgets[1], deep=budgets[-2],
                  all=agreement(rows, budgets))
    for label in ("side", "phase", "side_phase", "confidence"):
        buckets = groups(rows, lambda r: r["labels"][label])
        search["by_" + label] = {k: agreement(v, budgets) for k, v in buckets.items()}

    screened = read(folder / "track12_screen.json")["records"]
    confirmed = read(folder / "track12_confirm.json")["records"]
    selected = {r["id"] for r in confirmed}
    subset = [r for r in screened if r["id"] in selected]
    if selected != {r["id"] for r in subset}:
        raise ValueError("Confirmation includes unscreened decisions")
    screen = summarize(screened, lookup, SEED)
    confirm = summarize(confirmed, lookup, SEED + 1)
    confirm["selected_screen_estimate"] = summarize(subset, lookup, SEED + 2)["all"]
    summary = dict(
        search=search, screen=screen, confirm=confirm,
        methods=dict(
            bootstrap_reps=REPS, seed=SEED,
            estimand="Each sampled disagreement has equal weight after averaging paired layouts. "
                     "Stratum sampling rates vary. These estimates do not measure whole-game win rates.",
            metrics="Deep minus base from the mover's perspective. Score gives draws half credit. "
                    "Wins is the outright win fraction. Margin uses game points.",
            intervals="Aggregate 95% percentile intervals resample source games within each report. "
                      "Omitted for one game or constant game effects and unstable for small groups. "
                      "No observed outcome changes does not establish equivalence. Subgroups are exploratory.",
            decisions="SE uses paired layout differences when replicated. Individual hidden score "
                      "intervals use Hoeffding bounds, with simultaneous intervals Bonferroni-adjusted "
                      "within stage. Revealed outcomes are fixed under the continuation policy.",
            selection="Confirmation uses fresh layouts for decisions with at least 10 hidden tiles "
                      "ranked by positive screening score gain, then margin, at most one per game. "
                      "The selected screening estimate is optimistic. Interpret confirmation only for "
                      "this selected set. Keep the two stages separate.",
            labels="Confidence is base top visit percentage. Final choice uses the largest budget on "
                   "the same tree. Exposure concerns the moved piece on the next reply. Flips are unknown."
        ))
    path = folder / "track12_summary.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    print("Saved", path, "screen", screen["all"], "confirmation", confirm["all"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args().smoke)
