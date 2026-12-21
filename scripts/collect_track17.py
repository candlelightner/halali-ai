"""Fresh, public Track 15 self-play states and P512 action utility targets."""
import argparse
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
from halali.fast_engine import FastHalaliEngine
from halali.constants import ACTION_SPACE_SIZE
from scripts.eval_track8_matched import load_model
from scripts.run_track9_distill import atomic, digest, restore_state
from scripts.collect_track15 import BucketedReplay
from scripts.track12_states import pack

PARENT = ROOT / "checkpoints/track15_extended.pt"
SEED = 17_000_001


def trajectories(search, cfg):
    """Use one reservoir per trajectory, independent of the action RNG."""
    rng = np.random.default_rng(SEED)
    sample = np.random.default_rng(SEED+1)
    num, cap = cfg["games"], cfg["cap"]
    envs = [FastHalaliEngine(seed=int(rng.integers(2**62))) for _ in range(num)]
    pools = [[] for _ in envs]
    seen = [set() for _ in envs]
    active = list(range(num))
    ply = 0
    while active:
        if ply >= 10000:
            raise RuntimeError("Game exceeded safety limit")
        public = [envs[i].to_belief_state() for i in active]
        policies, _ = search.search_puct_batch(public, cfg["play_sims"], rng, add_noise=True)
        remaining = []
        for i, state, policy in zip(active, public, policies):
            legal = state.get_legal_actions()
            if ply >= 6 and len(legal) > 1:
                key = state.encode_obs().tobytes()
                if key not in seen[i]:
                    seen[i].add(key)
                    k = len(seen[i])-1 if len(seen[i]) <= cap else int(sample.integers(len(seen[i])))
                    if k < cap:
                        row = np.frombuffer(bytes.fromhex(pack(state)), dtype=np.uint8)
                        if k == len(pools[i]):
                            pools[i].append(row)
                        else:
                            pools[i][k] = row
            weights = policy[legal].astype(np.float64) ** (1 / (.75 if ply < 16 else .20))
            if not envs[i].step(int(rng.choice(legal, p=weights/weights.sum()))):
                remaining.append(i)
        active = remaining
        ply += 1
        if ply % 100 == 0:
            print("Ply", ply, "live", len(active))
    ids, states = [], []
    unique = set()
    for i, pool in enumerate(pools):
        for row in pool:
            key = restore_state(row).encode_obs().tobytes()
            if key not in unique:
                ids.append(i)
                states.append(row)
                unique.add(key)
    order = sample.permutation(len(ids))
    return dict(ids=np.asarray(ids, np.int32)[order], states=np.stack(states)[order],
                winner=np.asarray([s.winner for s in envs], np.int8),
                margin=np.asarray([s.scores[0]-s.scores[1] for s in envs], np.int16),
                plies=np.asarray([s.ply_count for s in envs], np.int32))


def run(smoke):
    os.environ["HALALI_CHANCE_MODE"] = "baseline"
    assert load_fast_mcts_lib().mcts_chance_mode() == 0
    start = time.monotonic()
    path = ROOT / ("logs" if smoke else "data") / "track17_targets.npz"
    cfg = dict(version=3, seed=SEED, smoke=smoke, parent=digest(PARENT), games=12 if smoke else 512,
               holdout=2 if smoke else 64, cap=8 if smoke else 64, play_sims=4 if smoke else 64,
               teacher_sims=16 if smoke else 512, batch=32 if smoke else 320)
    assert cfg["parent"] == json.loads((ROOT / "experiments/track15_extended.json").read_text())["sha256"]
    device = torch.device("cuda")
    model = load_model(PARENT, device)
    search = FastBatchedChanceMCTS(model, device, dirichlet_eps=.14)
    search.puct_evaluator = BucketedReplay(model, device, search.score_weight)
    if path.exists() and not smoke:
        with np.load(path, allow_pickle=False) as f:
            assert json.loads(f["config"].item()) == cfg
            data = {k:f[k] for k in ("states", "ids", "winner", "margin", "plies")}
            counts, targets, probes = f["counts"], f["targets"], f["probes"]
    else:
        data = trajectories(search, cfg)
        counts = np.empty((0,ACTION_SPACE_SIZE),np.uint16)
        targets = np.empty_like(counts, dtype=np.float16)
        probes = np.empty((0,7), dtype=np.float32)
    n = len(data["ids"])
    assert np.array_equal(np.unique(data["ids"]), np.arange(cfg["games"]))
    assert len(counts) == len(targets) == len(probes) <= n and np.all(counts.sum(1)==cfg["teacher_sims"])

    def save():
        atomic(path, lambda f: np.savez_compressed(f, config=json.dumps(cfg), **data,
                                                   counts=counts, targets=targets, probes=probes))
        print("Saved", len(counts), "of", n, "positions", round(time.monotonic()-start), "seconds")
    save()
    for i in range(len(counts), n, cfg["batch"]):
        public = [restore_state(row) for row in data["states"][i:i+cfg["batch"]]]
        sims = cfg["teacher_sims"]
        probe = cfg["play_sims"]//2
        snap = dict.fromkeys((probe, cfg["play_sims"], sims))
        policy, root = search.search_puct_batch(public, sims, np.random.default_rng(SEED+2+i),
                                                add_noise=False, root_snapshots=snap)
        visits = np.rint(np.stack(policy)*sims).astype(np.uint16)
        assert np.all(visits.sum(1)==sims)
        q = np.zeros_like(visits, dtype=np.float32)
        for j, (actions, _, _, ns, sums, _) in enumerate(snap[sims]):
            assert np.array_equal(ns,visits[j,actions]) and ns.sum()==sims
            assert np.all(public[j].get_legal_mask()[actions])
            used = ns > 0
            q[j,actions[used]] = sums[used]/ns[used]
        assert np.abs(q).max() <= 1.00001
        np.testing.assert_allclose((visits*q).sum(1)/sims, root, atol=1e-5)
        stats = []
        for small, regular in zip(snap[probe], snap[cfg["play_sims"]]):
            legal, ns = small[0], small[3]
            assert ns.sum()==probe and regular[3].sum()==cfg["play_sims"]
            second, first = np.sort(ns)[-2:]
            prior = small[2].astype(np.float64)
            assert np.isclose(prior.sum(),1.) and np.all(prior>=0)
            p2, p1 = np.sort(prior)[-2:]
            entropy = -(prior*np.log(prior.clip(1e-20))).sum()/np.log(len(legal))
            stats.append((first-second, legal[ns.argmax()], regular[0][regular[3].argmax()],
                          legal[prior.argmax()], p1, p1-p2, 1-entropy))
        probes = np.concatenate((probes, np.asarray(stats,np.float32)))
        counts = np.concatenate((counts,visits))
        targets = np.concatenate((targets,q.astype(np.float16)))
        if (i // cfg["batch"]) % 10 == 9 or len(counts)==n:
            save()
    print("Completed", digest(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
