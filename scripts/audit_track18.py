"""Measure exact observation reuse, PUCT coverage and the cost of a per-tree cache."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from agents.fast_neural_mcts import FastBatchedChanceMCTS, load_fast_mcts_lib
from halali.constants import ACTION_SPACE_SIZE
from scripts.collect_track15 import BucketedReplay
from scripts.collect_track17 import PARENT
from scripts.eval_track8_matched import load_model
from scripts.run_track9_distill import atomic, digest, restore_state


SEED = 18_100_001
ARCHIVE = ROOT / "data/track17_targets.npz"
BUDGETS = (32, 64, 128)
REDUCTIONS = (0.15, 0.0, 0.075, 0.30)
SIMS = BUDGETS[-1]


def describe(x):
    x = np.asarray(x, dtype=np.float64)
    levels = (5, 25, 50, 75, 95)
    return dict(mean=float(x.mean()), **{f"p{k}": float(v) for k, v in
                                       zip(levels, np.percentile(x, levels))})


def sample(size):
    """Proportional stratification with largest-remainder rounding, before reading targets."""
    with np.load(ARCHIVE, allow_pickle=False) as z:
        cfg = json.loads(z["config"].item())
        assert not cfg["smoke"] and cfg["teacher_sims"] == 512 and cfg["parent"] == digest(PARENT)
        h, ids, states = cfg["holdout"], z["ids"], z["states"]
        tune = np.flatnonzero((ids >= h) & (ids < 2 * h))
        assert size <= len(tune) and np.unique(ids[tune]).size == h
        groups = defaultdict(list)
        for i in tune:
            state = restore_state(states[i])
            n = state.face_down_count
            phase = "opening" if n >= 30 else "middle" if n >= 10 else "late" if n else "revealed"
            side = "blue" if state.current_player == 0 else "brown"
            groups[phase + "_" + side].append(int(i))
        rng = np.random.default_rng(SEED)
        names = sorted(groups)
        quotas = np.array([len(groups[name]) for name in names]) * size / len(tune)
        counts = quotas.astype(int)
        counts[np.argsort(counts - quotas, kind="stable")[:size-counts.sum()]] += 1
        strata, selected = {}, []
        for name, count in zip(names, counts):
            rows = groups[name]
            strata[name] = dict(available=len(rows), sampled=int(count))
            selected.extend(rng.choice(rows, count, replace=False).tolist())
        rng.shuffle(selected)
        assert len(set(selected)) == len(selected) == size
        public = [restore_state(states[i]) for i in selected]
        teachers = z["counts"][selected]
        assert np.all(teachers.sum(1) == 512)
        mask = np.stack([s.get_legal_mask() for s in public])
        assert not teachers[~mask].any() and np.all(mask.sum(1) > 1)
    meta = dict(tune_game_ids_inclusive=[h, 2*h-1], games=len(np.unique(ids[selected])),
                positions=size, strata=strata, archive_rows=selected)
    return public, teachers, meta


class Reuse:
    """Assign each request to the narrowest cache scope that would serve it."""
    def __init__(self):
        self.seen = set()
        self.batch = set()
        self.local = []
        self.rows = []
        self.padded = 0

    def begin(self, n):
        self.batch.clear()
        self.local = [set() for _ in range(n)]
        self.counts = np.zeros((n, 4), dtype=np.int64)

    def observe(self, ids, obs):
        self.padded += len(ids) + (-len(ids) % 16)
        for tree, row in zip(ids, obs):
            key = row.tobytes()
            here = self.local[tree]
            if key in here:
                scope = 0
            else:
                here.add(key)
                if key in self.batch:
                    scope = 1
                else:
                    self.batch.add(key)
                    scope = 2 if key in self.seen else 3
                    self.seen.add(key)
            self.counts[tree, scope] += 1

    def finish(self, requests):
        np.testing.assert_array_equal(self.counts.sum(1), requests)
        self.rows.append(self.counts)

    def result(self):
        counts = np.concatenate(self.rows)
        within, batch, previous, unique = counts.sum(0).tolist()
        total = int(counts.sum())
        assert unique == len(self.seen)
        return dict(requests=total, padded_rows=self.padded, distinct=unique,
                    within_tree=within, within_tree_rate=within/total,
                    cross_tree_same_batch=batch, cross_batch=previous,
                    cross_tree_rate=(batch+previous)/total, all_duplicate_rate=1-unique/total,
                    trees_with_hits=int(np.count_nonzero(counts[:, 0])),
                    requests_per_tree=describe(counts.sum(1)),
                    within_tree_rate_per_tree=describe(counts[:, 0]/counts.sum(1)))


class TreeCache:
    """Serve exact hits from owned host storage. Never share outputs between trees."""
    def __init__(self, replay, n):
        self.replay = replay
        self.tables = [{} for _ in range(n)]
        self.policy = np.empty((n * (SIMS + 1), ACTION_SPACE_SIZE), dtype=np.float32)
        self.value = np.empty(len(self.policy), dtype=np.float32)
        self.requests = self.used = self.padded = 0

    def observe(self, ids, obs):
        # The evaluator runs synchronously before C++ can overwrite this view.
        self.ids = ids

    def __call__(self, obs):
        slots, missing = [], []
        start = self.used
        for i, (tree, row) in enumerate(zip(self.ids, obs)):
            table = self.tables[tree]
            key = row.tobytes()
            slot = table.get(key)
            if slot is None:
                table[key] = slot = self.used
                self.used += 1
                missing.append(i)
            slots.append(slot)
        self.ids = None
        self.requests += len(obs)
        if missing:
            self.padded += len(missing) + (-len(missing) % 16)
            all_new = len(missing) == len(obs)
            p, v = self.replay(obs if all_new else obs[missing])
            # BucketedReplay lends views that the next graph launch overwrites.
            self.policy[start:self.used] = p
            self.value[start:self.used] = v
            if all_new:
                return p, v
        return self.policy[slots], self.value[slots]


def root_metrics(stats, target, reduction, sims, c_puct):
    legal, _, prior, visits, sums, raw = stats
    assert visits.sum() == sims and np.isclose(prior.sum(), 1.)
    prior = prior.astype(np.float64)
    teacher = target[legal] / 512.
    top = int(teacher.argmax())
    pick = int(visits.argmax())
    unused = visits == 0
    # CDecisionNode uses raw_value before any visit, then the backed-up mean.
    reduction = float(np.float32(reduction))
    fpu = sums.sum()/sims - reduction
    metrics = dict(
        initial_fpu=raw-reduction, root_fpu=fpu,
        unvisited=unused.sum(), unvisited_fraction=unused.mean(),
        unvisited_prior_mass=prior[unused].sum(), unvisited_p512_mass=teacher[unused].sum(),
        missed_all_p512_maxima=np.all(unused[teacher == teacher[top]]),
        exact_agreement=legal[pick] == target.argmax(),
        tied_agreement=teacher[pick] == teacher[top], chosen_p512_mass=teacher[pick],
        policy_tv=np.abs(visits/sims-teacher).sum()/2,
    )
    if unused.any():
        q = sums[~unused]/visits[~unused]
        u = c_puct * np.sqrt(sims+1) * prior/(1+visits)
        metrics["best_unvisited_minus_visited_puct"] = fpu + u[unused].max() - (q + u[~unused]).max()
    return metrics


def sweep(search, states, teachers, batch):
    reuse = Reuse()
    support = defaultdict(list)
    sweep_results = {}
    baseline = {}
    for reduction in REDUCTIONS:
        search.fpu_reduction = reduction
        first = reduction == REDUCTIONS[0]
        results = {s: defaultdict(list) for s in BUDGETS}
        for i in range(0, len(states), batch):
            chunk = states[i:i+batch]
            snap = dict.fromkeys(BUDGETS)
            requests = np.empty(len(chunk), dtype=np.int64)
            if first:
                reuse.begin(len(chunk))
            search.search_puct_batch(chunk, SIMS, np.random.default_rng(SEED+i), add_noise=False,
                                     root_snapshots=snap, input_counts=requests,
                                     evaluation_observer=reuse.observe if first else None)
            if first:
                reuse.finish(requests)
                for legal, _, prior, _, _, raw in snap[SIMS]:
                    p = np.sort(prior.astype(np.float64))[::-1]
                    support["legal"].append(len(legal))
                    support["prior_top"].append(p[0])
                    support["prior_ge_1pct"].append((p >= .01).sum())
                    support["prior_95pct_count"].append(1+np.searchsorted(p.cumsum(), .95))
                    support["prior_effective_count"].append(np.exp(-(p*np.log(p.clip(1e-30))).sum()))
                    support["raw_value"].append(raw)
            for s in BUDGETS:
                for j, stats in enumerate(snap[s]):
                    metrics = root_metrics(stats, teachers[i+j], reduction, s, search.c_puct)
                    for k, v in metrics.items():
                        results[s][k].append(v)
        if first:
            duplicates = reuse.result()
            reuse = None  # Release the full observation keys before the remaining sweeps.
            baseline = results
        summary = {}
        for s, rows in results.items():
            summary[s] = {k: describe(v) for k, v in rows.items()}
            summary[s]["roots_with_unvisited"] = int(np.count_nonzero(rows["unvisited"]))
            summary[s]["vs_default"] = {}
            for k in ("exact_agreement", "tied_agreement", "policy_tv", "unvisited_p512_mass"):
                diff = np.asarray(rows[k], dtype=float) - baseline[s][k]
                summary[s]["vs_default"][k] = dict(mean=float(diff.mean()),
                                                   higher=int((diff > 0).sum()), lower=int((diff < 0).sum()))
        sweep_results[str(reduction)] = summary
        print("FPU", reduction, "P128 agreement", summary[SIMS]["exact_agreement"]["mean"], flush=True)
    search.fpu_reduction = REDUCTIONS[0]
    return dict(duplicates=duplicates, root={k: describe(v) for k, v in support.items()}, fpu=sweep_results)


def timed_pass(search, states, batch, cached):
    """Time complete searches, including cache setup and teardown for each batch."""
    replay = search.puct_evaluator
    policies, values = [], []
    requests = misses = padded = 0
    torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(0, len(states), batch):
        chunk = states[i:i+batch]
        rng = np.random.default_rng(SEED+i)
        if cached:
            cache = TreeCache(replay, len(chunk))
            search.puct_evaluator = cache
            try:
                p, v = search.search_puct_batch(chunk, SIMS, rng, add_noise=False,
                                                evaluation_observer=cache.observe)
            finally:
                search.puct_evaluator = replay
            requests += cache.requests
            misses += cache.used
            padded += cache.padded
            del cache
        else:
            p, v = search.search_puct_batch(chunk, SIMS, rng, add_noise=False)
        policies.extend(p)
        values.extend(v)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    stats = dict(seconds=seconds, roots_per_second=len(states)/seconds)
    if cached:
        stats.update(requests=requests, hits=requests-misses, evaluated=misses, padded_rows=padded)
    return stats, np.stack(policies), np.asarray(values)


def compare_cache(search, states, batch, rounds, indices):
    # Exercise both paths once, then alternate which path runs first.
    for use_cache in (False, True):
        timed_pass(search, states[:batch], batch, use_cache)
    warmed = set(search.puct_evaluator.cache)
    records = []
    for r in range(rounds):
        order = ("baseline", "cache") if r % 2 == 0 else ("cache", "baseline")
        trial = {k: timed_pass(search, states, batch, k == "cache") for k in order}
        assert set(search.puct_evaluator.cache) == warmed
        base, p, v = trial["baseline"]
        cache, q, w = trial["cache"]
        changed = p.argmax(1) != q.argmax(1)
        record = dict(first=order[0], baseline=base, cache=cache,
                      speedup=base["seconds"]/cache["seconds"],
                      action_agreement=float((~changed).mean()),
                      changed_archive_rows=np.asarray(indices)[changed].tolist(),
                      identical_visit_fraction=float((p == q).all(1).mean()),
                      mean_policy_tv=float(np.abs(p-q).sum(1).mean()/2),
                      max_root_value_difference=float(np.abs(v-w).max()))
        records.append(record)
        print("Timing pair", r+1, "speedup", record["speedup"], "changed", changed.sum(), flush=True)
    return dict(pairs=records, median_speedup=float(np.median([r["speedup"] for r in records])),
                median_seconds={k: float(np.median([r[k]["seconds"] for r in records]))
                                for k in ("baseline", "cache")})


def main(smoke):
    os.environ["HALALI_CHANCE_MODE"] = "baseline"
    assert torch.cuda.is_available() and load_fast_mcts_lib().mcts_chance_mode() == 0
    size, batch, rounds = (32, 32, 2) if smoke else (1024, 128, 4)
    states, teachers, meta = sample(size)
    device = torch.device("cuda")
    model = load_model(PARENT, device)
    search = FastBatchedChanceMCTS(model, device)
    assert search.fpu_reduction == REDUCTIONS[0]
    search.puct_evaluator = BucketedReplay(model, device, search.score_weight)
    # Capture and check every graph size before measuring the two pathways.
    obs = np.stack([s.encode_obs() for s in states[:batch]])
    for n in range(16, batch+1, 16):
        search.puct_evaluator(obs[:n])
    report = sweep(search, states, teachers, batch)
    report["timing"] = compare_cache(search, states, batch, rounds, meta["archive_rows"])
    report["config"] = dict(
        smoke=smoke, seed=SEED, sample=meta, batch=batch, checkpoint=PARENT.name,
        checkpoint_sha256=digest(PARENT), archive_sha256=digest(ARCHIVE),
        budgets=BUDGETS, teacher_sims=512, reductions=REDUCTIONS, default_fpu_reduction=REDUCTIONS[0],
        c_puct=search.c_puct, score_weight=search.score_weight, chance_mode="baseline", noise=False,
        gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
        omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
    )
    report["methods"] = [
        "Seeded proportional sample by phase and side from Track 17 tuning games. "
        "Opening has 30+ hidden tiles, middle 10-29, late 1-9, revealed zero.",
        "Exact keys use all 36 float32 public observation planes, including side, both scores, "
        "hidden counts, frozen bird, return restrictions and endgame and inactivity counters. "
        "Absolute ply and private layouts are outside the observation. No symmetry folding.",
        "Count live root and leaf evaluation requests before padding at default P128. Terminal "
        "backups do not call the network. A repeated input counts once, first within the tree, "
        "then elsewhere in this batch, then in earlier batches. Rates divide by all requests.",
        "These counts bound evaluation reuse along these traces. Search history, visit statistics "
        "and chance schedules can differ at identical observations. Merging search nodes needs "
        "separate correctness and playing-strength tests.",
        "The cache stores only logits and combined value per tree, reset on each search. "
        "Paired timings include full synchronized searches and cache lifetime after warmup. "
        "Bucketed GPU batches round up to 16. FP16 grouping can change close choices. "
        "Speedup divides baseline seconds by cached seconds and applies to this host prototype.",
        "Noise-free snapshots share one tree per reduction. Initial FPU equals raw value minus "
        "reduction. Later FPU uses backed-up root mean minus reduction. The next-choice PUCT "
        "gap is reported only where at least one move remains unvisited.",
        "Prior effective count is exp(entropy). Exact agreement uses the lowest ID among ties. "
        "Tied agreement accepts any archived P512 maximum. TV is half the L1 distance between "
        "visit policies. Comparisons measure agreement with the default teacher. "
        "Playing strength requires independent matches.",
    ]
    path = ROOT / ("logs" if smoke else "experiments") / "track18_audit.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic(path, lambda f: f.write(json.dumps(report, indent=2, allow_nan=False).encode()))
    print("Saved", path, "duplicates", report["duplicates"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Audit 32 tune roots at full P128 in logs")
    main(parser.parse_args().smoke)
