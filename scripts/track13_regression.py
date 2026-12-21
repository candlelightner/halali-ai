"""Replay frozen Track 12 review decisions with the three Track 13 P64 players."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from agents.fast_neural_mcts import FastBatchedChanceMCTS, load_fast_mcts_lib
from scripts.collect_track12 import PARENT, choose, save
from scripts.eval_track8_matched import load_model
from scripts.paired_track12 import digest
from scripts.search_replay import SearchReplay
from scripts.summarize_track12 import paired, read
from scripts.track12_states import unpack


SEED = 13_480_001
MODELS = {"track6": PARENT, "target": ROOT / "checkpoints/track13_target.pt",
          "control": ROOT / "checkpoints/track13_control.pt"}
DATA = ROOT / "experiments"
REVIEWS = (DATA / "track12_review.json", DATA / "track12_replication/track12_review.json")
VERIFY = DATA / "track12_verify.json"
EVIDENCE = DATA / "track12_evidence.json"


def frozen_cases():
    """Join by cohort and source ID. The final eight have separate paired draws."""
    cases, index = [], {}
    for cohort, path in enumerate(REVIEWS):
        review = json.loads(path.read_text())["cases"]
        assert len(review) == (36, 37)[cohort]
        assert sum(c["stage"] == "confirm" for c in review) == 32
        for c in review:
            key = cohort, c["id"]
            e = c["evidence"]
            assert key not in index and c["id"] == e["id"]
            assert (c["stage"], e["draws"]) in (("confirm", 32), ("screen", 1))
            index[key] = len(cases)
            cases.append(dict(c, cohort=cohort))

    verify = read(VERIFY)
    cfg = verify["config"]
    assert cfg["checkpoint"] == digest(PARENT) and cfg["sims"] == 64
    final = json.loads(EVIDENCE.read_text())["verification"]
    assert len(final) == len(cfg["cases"]) == 8
    for i, (src, evidence) in enumerate(zip(cfg["cases"], final)):
        key = src["cohort"], src["source"]
        case = cases[index[key]]
        assert key == (evidence["cohort"], evidence["source"])
        assert case["stage"] == "confirm" and "verification" not in case
        assert src["state"] == case["public_state"]
        assert all(src[a]["action"] == case[a]["action"] for a in ("base", "deep"))
        values = paired([r for r in verify["records"] if r["id"] == i])
        assert len(values) == evidence["draws"] == 128 and evidence["id"] == i
        assert evidence["score"]["delta"] == (values[:, 1, 0] - values[:, 0, 0]).mean()
        case["verification"] = evidence
    return cases


def evaluate(checkpoint, states, cases):
    device = torch.device("cuda")
    model = load_model(checkpoint, device)
    search = FastBatchedChanceMCTS(model, device)
    search.puct_evaluator = SearchReplay(model, device, search.score_weight)
    snapshots = {64: None}
    policies, _ = search.search_puct_batch(states, 64, np.random.default_rng(SEED),
                                            add_noise=False, root_snapshots=snapshots)
    rows = []
    for case, state, policy, stats in zip(cases, states, policies, snapshots[64]):
        legal, _, priors, visits, _, _ = stats
        # The C++ expander computes softmax over legal logits before search.
        np.testing.assert_array_equal(legal, state.get_legal_actions())
        np.testing.assert_allclose(priors.sum(dtype=np.float64), 1.0, atol=1e-6)
        assert np.all(priors >= 0) and visits.sum() == 64
        action = choose(policy, legal)
        assert action == legal[visits.argmax()]
        base, deep = case["base"]["action"], case["deep"]["action"]
        assert base != deep and base in legal and deep in legal
        pick = "base" if action == base else "deep" if action == deep else "other"
        prob = dict(zip(legal.tolist(), priors.tolist()))
        rows.append(dict(action=action, pick=pick, prior_base=prob[base], prior_deep=prob[deep],
                         top_visits=int(visits.max())))
    assert len(rows) == len(cases)
    return rows


def decision(case, predictions, stage):
    e = case["verification"] if stage == "verify" else case["evidence"]
    gain = {"base": 0.0, "deep": e["score"]["delta"], "other": None}
    return dict(cohort=case["cohort"], source=case["id"], stage=stage, phase=e["phase"],
                side=e["side"], draws=e["draws"], kind=e["kind"],
                base=case["base"]["action"], deep=case["deep"]["action"],
                paired_score=e["score"],
                models={name: dict(row, estimated_gain=gain[row["pick"]])
                        for name, row in predictions.items()})


def summary(rows):
    results = {}
    for name in MODELS:
        picks = [row["models"][name] for row in rows]
        counts = {k: sum(p["pick"] == k for p in picks) for k in ("base", "deep", "other")}
        known = [p["estimated_gain"] for p in picks if p["estimated_gain"] is not None]
        results[name] = dict(picks=counts, known=len(known),
                             mean_gain_known_only=float(np.mean(known)) if known else None,
                             mean_prior_base=float(np.mean([p["prior_base"] for p in picks])),
                             mean_prior_deep=float(np.mean([p["prior_deep"] for p in picks])))
    return dict(n=len(rows), models=results)


def main(smoke):
    os.environ["HALALI_CHANCE_MODE"] = "baseline"
    assert torch.cuda.is_available() and load_fast_mcts_lib().mcts_chance_mode() == 0
    cases = frozen_cases()
    states = [unpack(c["public_state"]) for c in cases]
    checkpoints, predictions = {}, {}
    for name, path in MODELS.items():
        path = PARENT if smoke else path
        checkpoints[name] = dict(file=path.name, sha256=digest(path))
        predictions[name] = evaluate(path, states, cases)
        if smoke:
            assert predictions[name] == predictions["track6"]

    reviews, final = [], []
    for i, case in enumerate(cases):
        picks = {name: rows[i] for name, rows in predictions.items()}
        reviews.append(decision(case, picks, case["stage"]))
        if "verification" in case:
            final.append(decision(case, picks, "verify"))
    assert len(final) == 8
    groups = dict(first=[r for r in reviews if r["cohort"] == 0],
                  repeat=[r for r in reviews if r["cohort"] == 1],
                  confirmation=[r for r in reviews if r["stage"] == "confirm"],
                  revealed=[r for r in reviews if r["stage"] == "screen"],
                  final_eight=final)
    report = dict(
        config=dict(smoke=smoke, checkpoints=checkpoints, sims=64, seed=SEED, chance="baseline",
                    noise=False, batch=len(states),
                    sources={str(p.relative_to(ROOT)): digest(p) for p in (*REVIEWS, VERIFY, EVIDENCE)}),
        methods=[
            "Base and deep are frozen Track 6 P64 and P512 actions. Priors use legal softmax. "
            "Each pick comes from a new P64 search. Batch size can change close choices.",
            "Estimated gain uses the Track 12 paired score difference with Track 6 P64 continuations "
            "(win 1, draw 0.5). Base scores zero gain. Other actions have unknown gain.",
            "Means weight covered decisions equally. Coverage can differ by model. "
            "Selected cases cannot establish a change in playing strength. Use independent matches.",
            "First and repeat contain 64 confirmation cases and nine revealed cases in total. "
            "The final eight overlap confirmation and use separate 128-layout estimates.",
        ],
        summary={group: summary(rows) for group, rows in groups.items()},
        reviews=reviews, final_eight=final,
    )
    path = (ROOT / "logs" if smoke else DATA) / "track13_regression.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, report)
    print("Saved", path, "final eight", report["summary"]["final_eight"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Use Track 6 for all models and save in logs")
    main(parser.parse_args().smoke)
