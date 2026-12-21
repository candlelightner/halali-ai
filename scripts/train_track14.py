"""Learn square-level expected scores with counts, explicit odds, or per-tile predictions."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from models.flip_forecast import FlipForecast, check_probabilities, flip_probabilities
from scripts.flip_targets import load_parent, training_data, features, enumerate_actions, PARENT
from scripts.label_track13 import benefits, heldout
from scripts.paired_track12 import digest
from scripts.summarize_track12 import read
from scripts.track12_states import unpack


MODES = ("counts", "probabilities", "conditional")
SEEDS = (14_110_001, 14_110_002, 14_110_003)


def source(smoke):
    path = ROOT / "data/track13/track12_positions.json"
    data = json.loads(path.read_text())
    assert data["config"]["seed"] == 13_120_001
    excluded = heldout()
    snapshots = [s["state"] for s in data["samples"] if s["hidden"] and s["state"] not in excluded]
    return [unpack(s) for s in snapshots[:32 if smoke else None]], set(snapshots), digest(path)


def heldout_cases(model, used, smoke):
    """No rollout outcomes are used for fitting or choosing an epoch."""
    test, cases, states, actions = [], [], [], []
    rng = np.random.default_rng(14_210_001)
    for cohort, subdir in enumerate(("", "track12_replication")):
        folder = ROOT / "experiments" / subdir
        positions = ROOT / "data" / subdir / "track12_positions.json"
        scan = read(folder / "track12_search.json")
        assert scan["config"]["source"] == digest(positions)
        samples = json.loads(positions.read_text())["samples"]
        candidates = [s for s in samples if s["hidden"] and s["state"] not in used]
        rng.shuffle(candidates)
        test += [unpack(s["state"]) for s in candidates[:8 if smoke else 256]]
        outcomes = benefits(read(folder / "track12_screen.json")["records"])
        for i, advantage in sorted(outcomes.items()):
            r = scan["rows"][i]
            a, b = [r[k]["action"] for k in ("base", "deep")]
            if min(a, b) >= 49 or samples[i]["state"] in used:
                continue
            states.append(unpack(samples[i]["state"]))
            actions.append([a, b])
            cases.append(dict(cohort=cohort, source=i, game=r["game"] + cohort*256, phase=r["phase"],
                              both_flip=max(a,b)<49, realized_delta=advantage, choices=[a,b],
                              picks=dict(prior=int(r["deep"]["prior"] > r["base"]["prior"]),
                                         p64=0, p512=1)))
    children = enumerate_actions(model, states, actions)
    obs, feat, root = features(model, states)
    exact = np.array([[entry[a]["mean"] for a in pair] for entry,pair in zip(children, actions)])
    for i,case in enumerate(cases):
        case["exact"] = exact[i].tolist()
        case["picks"]["enumerated"] = int(exact[i].argmax())
        # Approximate single-ply values with the baseline chance scheduler.
        for visits in (1, 4):
            scores = []
            for action in case["choices"]:
                result = children[i][action]
                p = np.array(result["probs"])
                counts = np.zeros_like(p)
                for step in range(1, visits+1):
                    counts[(step*p-counts).argmax()] += 1
                scores.append(float(counts @ result["scores"] / visits))
            case["picks"][f"sampled{visits}"] = int(np.argmax(scores))
    return test, cases, (obs,feat,root), exact


def tensors(model, states):
    obs, feat, root, truth = training_data(model, states)
    mask = obs[:, 1].flatten(1)
    weights = flip_probabilities(obs)[:, :, None]
    assert int(mask.sum()) == sum(s.face_down_count for s in states)
    torch.testing.assert_close(weights.sum(1), torch.ones_like(weights[:, 0]))
    delta = truth - root[:, None, None]
    expected = (delta*weights).sum(1)
    return obs, feat, mask, weights, delta, expected


def fit(mode, seed, data, epochs):
    torch.manual_seed(seed)
    head = FlipForecast(mode).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00005)
    obs, feat, mask, weights, delta, expected = data
    generator = torch.Generator(device="cuda").manual_seed(seed)
    history = []
    for _ in range(epochs):
        losses = []
        for ix in torch.randperm(len(obs), generator=generator, device="cuda").split(128):
            pred = head(feat[ix], obs[ix])
            loss = (pred["delta"]-expected[ix]).square()
            if mode == "conditional":
                separate = (weights[ix]*(pred["by_tile"]-delta[ix]).square()).sum(1)
                loss = (loss+separate)*.5
            loss = (loss * mask[ix]).sum() / mask[ix].sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
        history.append(float(torch.stack(losses).mean()))
        scheduler.step()
    return head.eval(), history


@torch.no_grad()
def score_head(head, data, cases, inputs, exact, name):
    obs, feat, mask, weights, delta, expected = data
    pred = torch.cat([head(f,o)["delta"] for f,o in zip(feat.split(128),obs.split(128))])
    residual = (pred-expected)*mask
    top = pred.masked_fill(~mask.bool(), -torch.inf).argmax(1)
    gap = expected.masked_fill(~mask.bool(), -torch.inf).max(1).values
    gap -= expected.gather(1,top[:,None]).squeeze(1)
    obs, feat, root = inputs
    forecast = (root[:,None]+head(feat,obs)["delta"]).clamp(0,1).cpu().numpy()
    for i, row in enumerate(cases):
        ranks = [float(forecast[i,a]) if a < 49 else exact[i,j] for j,a in enumerate(row["choices"])]
        row["picks"][name] = int(np.argmax(ranks))
    return dict(rmse=float((residual.square().sum()/mask.sum()).sqrt()),
                mae=float(residual.abs().sum()/mask.sum()), best_flip_gap=float(gap.mean()))


def decision_summary(cases):
    result = {}
    ratios = np.array([r["realized_delta"] for r in cases])
    games, inverse = np.unique([r["game"] for r in cases], return_inverse=True)
    n = len(games)
    weights = np.random.default_rng(14_450_001).multinomial(n, np.full(n,1/n), size=5000)
    denom = weights @ np.bincount(inverse)
    picks = {k:np.array([r["picks"][k] for r in cases]) for k in cases[0]["picks"]}
    for m in MODES:
        picks[m] = np.mean([p for k,p in picks.items() if k.startswith(m+"_")], axis=0)

    def estimate(mask):
        observed = ratios * mask
        sums = np.bincount(inverse, weights=observed)
        ci = np.quantile((weights @ sums)/denom, [.025,.975])
        return dict(delta=float(observed.mean()), ci95=ci.tolist())

    for k, p in picks.items():
        result[k] = dict(vs_p64=estimate(p), vs_counts=estimate(p-picks["counts"]),
                         deep_fraction=float(p.mean()))
    return dict(n=len(cases), games=n, results=result)


def main(smoke):
    start = time.monotonic()
    net = load_parent()
    train, used, fingerprint = source(smoke)
    error = check_probabilities(train + [unpack(r["state"]) for r in
        json.loads((ROOT / "data/track13/track12_positions.json").read_text())["samples"]
        if not r["hidden"]][:8])
    print("Maximum probability error", error, "training positions", len(train))
    trials = SEEDS[:1] if smoke else SEEDS
    epochs = 2 if smoke else 24
    folder = ROOT / ("logs" if smoke else "experiments")
    dest = ROOT / ("logs" if smoke else "checkpoints")
    train_data = tensors(net, train)
    print("Enumerated training outcomes", round(time.monotonic()-start,1), "s")
    validation, cases, inputs, exact = heldout_cases(net, used, smoke)
    check_probabilities(validation)
    val_data = tensors(net, validation)
    report = dict(epochs=epochs, seeds=trials, source=fingerprint, parent=digest(PARENT),
                  probability_error=error, training_positions=len(train),
                  train_squares=int(train_data[2].sum()), validation_positions=len(validation),
                  validation_squares=int(val_data[2].sum()), runs={},
                  notes="All tests use fresh positions relative to training. Decision comparisons use "
                        "Track 12 pairs where at least one move was a flip. Deterministic alternatives "
                        "use a one-ply parent estimate. Aggregate heads average choices over seeds. "
                        "Intervals resample whole source games, with 5000 replicates.")
    for seed in trials:
        for mode in MODES:
            name = f"{mode}_{seed}"
            head, losses = fit(mode, seed, train_data, epochs)
            stats = score_head(head, val_data, cases, inputs, exact, name)
            print(name, stats, flush=True)
            if seed == SEEDS[0]:
                path = dest / f"track14_{mode}.pt"
                tmp = path.with_suffix(".tmp")
                torch.save(dict(mode=mode, seed=seed, parent=report["parent"],
                                weights=head.state_dict(), bias_scale=4.), tmp)
                loaded = FlipForecast(mode).cuda().eval()
                loaded.load_state_dict(torch.load(tmp, weights_only=True)["weights"])
                with torch.no_grad():
                    x, f = inputs[0][:8], inputs[1][:8]
                    torch.testing.assert_close(head(f,x)["delta"], loaded(f,x)["delta"])
                tmp.replace(path)
                stats["checkpoint"] = digest(path)
            report["runs"][name] = dict(loss=losses, **stats)
    report.update(cases=cases, paired=decision_summary(cases),
                  flip_vs_flip=decision_summary([r for r in cases if r["both_flip"]]),
                  flip_vs_move=decision_summary([r for r in cases if not r["both_flip"]]))
    path = folder / "track14_forecasts.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Saved", path, "seconds", round(time.monotonic()-start,1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args().smoke)
