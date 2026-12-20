"""Audit search decisions by reading cumulative visit counts from the same tree."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.track12_config import folder as cohort_folder
from scripts.collect_track12 import make_search, save, choose, SEED, PARENT
from scripts.track12_states import unpack, describe, selftest


def scan(smoke):
    selftest()
    data = cohort_folder(smoke, "data")
    src = data / "track12_positions.json"
    collection = json.loads(src.read_text())
    assert collection["config"]["sha256"] == hashlib.sha256(PARENT.read_bytes()).hexdigest()
    samples = collection["samples"]
    budgets = [2, 4, 8, 16, 32, 64] if smoke else [32, 64, 128, 256, 512, 1024]
    batch = 16 if smoke else 160
    cfg = dict(budgets=budgets, collection=collection["config"], batch=batch,
               source=hashlib.sha256(src.read_bytes()).hexdigest())
    path = cohort_folder(smoke) / "track12_search.json"
    out = dict(config=cfg, rows=[], complete=False)
    if path.exists() and not smoke:
        out = json.loads(path.read_text())
        assert out["config"] == cfg
    search = make_search()
    start = time.monotonic()
    rng = np.random.default_rng(SEED + 4000)
    for begin in range(len(out["rows"]), len(samples), batch):
        chunk = samples[begin:begin+batch]
        public = [unpack(r["state"]) for r in chunk]
        snapshots = dict.fromkeys(budgets)
        policies, _ = search.search_puct_batch(public, budgets[-1], rng, add_noise=False, root_snapshots=snapshots)
        if not begin:
            separate, _ = search.search_puct_batch(public, budgets[1], rng, add_noise=False)
        for i, (state, row) in enumerate(zip(public, chunk)):
            assert state.ply_count == row["ply"] and row["id"] == begin+i
            actions, top_visits = [], []
            for budget in budgets:
                legal, _, _, visits, _, _ = snapshots[budget][i]
                assert visits.sum() == budget
                actions.append(int(legal[visits.argmax()]))
                top_visits.append(int(visits.max()))
            assert actions[-1] == choose(policies[i], state.get_legal_actions())
            if not begin:
                assert actions[1] == choose(separate[i], state.get_legal_actions())
            legal, _, priors, visits, vsum, raw = snapshots[budgets[-2]][i]
            def stats(action):
                j = legal.tolist().index(action)
                return dict(action=action, prior=round(float(priors[j]), 6), visits=int(visits[j]),
                            q=round(float(vsum[j]/visits[j]), 6) if visits[j] else None,
                            **describe(state, action))
            a, b = stats(actions[1]), stats(actions[-2])
            assert a["legal"] and b["legal"]
            out["rows"].append(dict({k:v for k,v in row.items() if k != "state"},
                                    actions=actions, top_visits=top_visits, raw=round(raw, 6),
                                    base=a, deep=b, ahead=state.scores[state.current_player] -
                                    state.scores[1-state.current_player]))
        out["complete"] = len(out["rows"]) == len(samples)
        save(path, out)
        print("Scanned", len(out["rows"]), "of", len(samples), "in", round(time.monotonic()-start), "s")
    print("Different moves", sum(r["actions"][1] != r["actions"][-2] for r in out["rows"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    scan(parser.parse_args().smoke)
