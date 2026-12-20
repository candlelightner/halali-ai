"""Third-stage, fresh-layout check of the four largest confirmation gains per cohort."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.paired_track12 import digest, PARENT, play_pairs
from scripts.summarize_track12 import classify, individual, paired, read, summarize


def main():
    samples, moves, cases = [], [], []
    comparisons, lookup = {}, {}
    pooled = {"screen": [], "confirm": []}
    for cohort, subdir in enumerate(("", "track12_replication")):
        folder = ROOT / "experiments" / subdir
        positions = ROOT / "data" / subdir / "track12_positions.json"
        scan = read(folder / "track12_search.json")
        assert scan["config"]["source"] == digest(positions)
        assert scan["config"]["collection"]["sha256"] == digest(PARENT)
        data = json.loads(positions.read_text())["samples"]
        offset = len(lookup)
        for r in scan["rows"]:
            key = r["id"] + offset
            lookup[key] = dict(r, id=key, game=r["game"] + cohort*256, labels=classify(r, 64))
        for name in pooled:
            batch = read(folder / f"track12_{name}.json")
            pooled[name].extend(dict(item, id=item["id"] + offset) for item in batch["records"])
        summary = json.loads((folder / "track12_summary.json").read_text())
        confirmed = summary["confirm"]["decisions"]
        ranked = sorted(confirmed, key=lambda x: (-x["score"]["delta"], -x["margin"]["delta"], x["id"]))
        for decision in ranked[:4]:
            source = decision["id"]
            r = scan["rows"][source]
            assert r["hidden"] >= 10 and decision["draws"] == 32
            assert r["id"] == data[source]["id"] == source
            i = len(moves)
            cases.append(dict(cohort=cohort, source=source, confirmation32=decision["score"]["delta"],
                              state=data[source]["state"], base=r["base"], deep=r["deep"]))
            samples.append(data[source])
            moves.append(dict(r, id=i, labels=classify(r, 64)))
        # Estimate the contrast with a shared set of game multiplicities for both phases.
        screen = summary["screen"]["decisions"]
        phase_cases = [d for d in screen if d["phase"] in ("opening", "late")]
        _, inverse = np.unique([d["game"] for d in phase_cases], return_inverse=True)
        n = int(inverse.max())+1
        weights = np.random.default_rng(128801+cohort).multinomial(n, np.full(n, 1/n), size=10000)
        contrast = np.zeros(len(weights))
        for phase, sign in (("late", 1), ("opening", -1)):
            mask = np.array([d["phase"] == phase for d in phase_cases])
            y = np.array([d["score"]["delta"] for d in phase_cases])[mask]
            w = weights[:, inverse[mask]]
            contrast += sign * ((w @ y) / w.sum(axis=1))
        by_phase = summary["screen"]["by_phase"]
        comparisons[str(cohort)] = dict(
            late_minus_opening=by_phase["late"]["score"]["delta"] - by_phase["opening"]["score"]["delta"],
            ci95=np.quantile(contrast, [.025, .975]).tolist(),
        )

    assert len(cases) == 8
    cfg = dict(seed=12_390_001, sims=64, batch=192, draws=128, smoke=False, cases=cases,
               checkpoint=digest(PARENT), rank_by="score gain over 32 fresh layouts, margin, position ID")
    path = ROOT / "experiments/track12_verify.json"
    play_pairs(samples, moves, list(range(len(moves))), cfg, path)
    records = read(path)["records"]
    report = dict(phase_contrasts=comparisons, verification=[])
    for name in pooled:
        combined = summarize(pooled[name], lookup, 12397001)
        del combined["decisions"]
        report[name] = combined
    report["methods"] = dict(
        pooled="Disjoint cohorts, decisions equally weighted, 5000 whole-game bootstrap resamples",
        phase_contrasts="Late minus opening, 10000 paired whole-game resamples within cohort",
        verification="Top four per cohort by confirmation score gain, margin then ID. "
                     "128 new paired draws each. Simultaneous 95% Hoeffding bounds across eight cases.")
    for i, row in enumerate(moves):
        values = paired([r for r in records if r["id"] == i])
        assert len(values) == cfg["draws"]
        result = individual(row, values, len(cases))
        report["verification"].append(dict(**result, cohort=cases[i]["cohort"], source=cases[i]["source"]))
    dest = path.with_name("track12_evidence.json")
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Verified", len(cases), "positions")


if __name__ == "__main__":
    main()
