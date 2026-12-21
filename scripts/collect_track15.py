"""Generate new, disjoint Track 6 P512 teacher examples in a bounded L4 session."""
import argparse
from hashlib import sha256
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
from scripts.eval_track8_matched import load_model
from scripts.run_track9_distill import PARENT, atomic, collect, digest, restore_state
from scripts.search_replay import SearchReplay


def fingerprint(state):
    return sha256(state.encode_obs().tobytes()).digest()


class BucketedReplay(SearchReplay):
    """Bound the number of captured CUDA graphs as the number of live trees falls."""

    def __call__(self, obs):
        n = len(obs)
        pad = -n % 16
        if not pad:
            return super().__call__(obs)
        padded = np.empty((n + pad, *obs.shape[1:]), dtype=obs.dtype)
        padded[:n], padded[n:] = obs, obs[-1]
        p, v = super().__call__(padded)
        return p[:n], v[:n]


def load_targets(path):
    """Yield the public input and dense policy for each sparse archive row."""
    with np.load(path, allow_pickle=False) as data:
        states, ids, validation = data["states"], data["game_ids"], data["validation"]
        widths, actions, visits = data["widths"], data["actions"], data["visits"]
        budget = json.loads(data["config"].item())["teacher_sims"]
    assert len(states) == len(ids) == len(validation) == len(widths)
    assert widths.sum() == len(actions) == len(visits)
    offset = 0
    for row, game, held, width in zip(states, ids, validation, widths):
        end = offset + int(width)
        env = restore_state(row)
        counts = np.zeros(ACTION_SPACE_SIZE, dtype=np.uint16)
        counts[actions[offset:end]] = visits[offset:end]
        assert counts.sum() == budget and not counts[~env.get_legal_mask()].any()
        yield env, game, held, counts.astype(np.float32)/budget
        offset = end


def main(seconds, smoke):
    start = time.monotonic()
    stop = start + seconds
    os.environ["HALALI_CHANCE_MODE"] = "baseline"
    assert load_fast_mcts_lib().mcts_chance_mode() == 0
    source = ROOT / "data/track9_distill.npz"
    archive = ROOT / ("logs" if smoke else "data") / "track15_fresh.npz"
    report = ROOT / ("logs" if smoke else "experiments") / "track15_fresh.json"
    if not smoke and (archive.exists() or report.exists()):
        raise FileExistsError("Use a new archive and seed range for the next run")
    cfg = dict(seed=15_700_001, parent=PARENT.name, parent_sha256=digest(PARENT),
               excluded_archive_sha256=digest(source), smoke=smoke, chance_mode="baseline",
               games=8 if smoke else 320, selfplay_sims=4 if smoke else 64,
               teacher_sims=16 if smoke else 512, position_cap=5 if smoke else 100,
               collect_plies=15 if smoke else 350, batch=8 if smoke else 320,
               split="Game IDs divisible by 10 are validation", round_seed_stride=100000)
    with np.load(source, allow_pickle=False) as old:
        assert json.loads(old["config"].item())["parent_sha256"] == cfg["parent_sha256"]
        seen = {fingerprint(restore_state(s)) for s in old["states"]}
    search = FastBatchedChanceMCTS(load_model(PARENT, torch.device("cuda")), torch.device("cuda"),
                                   dirichlet_eps=.14)
    search.puct_evaluator = BucketedReplay(search.model, torch.device("cuda"), search.score_weight)
    parts = []
    rounds = []

    def publish(final=False):
        data = {k:np.concatenate([chunk[k] for chunk in parts]) for k in parts[0]}
        n = len(data["states"])
        assert data["widths"].sum() == len(data["actions"]) == len(data["visits"])
        assert data["visits"].sum() == n*cfg["teacher_sims"]
        atomic(archive, lambda f: np.savez_compressed(f, config=json.dumps(cfg), **data))
        if final:
            assert sum(1 for _ in load_targets(archive)) == n
        stats = dict(config=cfg, rounds=rounds, positions=n, games=len(np.unique(data["game_ids"])),
                     train=int((~data["validation"]).sum()), validation=int(data["validation"].sum()),
                     blue=int((data["player"] == 0).sum()), hidden=int((data["hidden"] > 0).sum()),
                     changed=int((data["shallow"] != data["deep"]).sum()),
                     seconds=round(time.monotonic()-start, 1), sha256=digest(archive), verified=final)
        atomic(report, lambda f: f.write(json.dumps(stats, indent=2, allow_nan=False).encode()))
        print("Saved", n, "labels", stats["seconds"], "seconds verified", final)

    last = start
    collect_seconds = 0
    while time.monotonic()+max(30, 1.15*collect_seconds) < stop:
        index = len(rounds)
        seed = cfg["seed"] + index*cfg["round_seed_stride"]
        before = time.monotonic()
        ids, states = collect(search, dict(cfg, seed=seed))
        keep = []
        for i, row in enumerate(states):
            key = fingerprint(restore_state(row))
            if key not in seen:
                keep.append(i)
                seen.add(key)
        ids, states = ids[keep] + index*cfg["games"], states[keep]
        collect_seconds = time.monotonic()-before
        record = dict(seed=seed, available=len(ids), labelled=0, collection_seconds=round(collect_seconds,1))
        rounds.append(record)
        print("Collected", record)
        for offset in range(0, len(ids), cfg["batch"]):
            if time.monotonic() >= stop:
                break
            block = slice(offset, offset+cfg["batch"])
            public = [restore_state(row) for row in states[block]]
            snap = {cfg["selfplay_sims"]:None}
            policy, value = search.search_puct_batch(public, cfg["teacher_sims"],
                np.random.default_rng(seed+2+offset), add_noise=False, root_snapshots=snap)
            counts = np.rint(np.stack(policy)*cfg["teacher_sims"]).astype(np.uint16)
            assert np.all(counts.sum(1) == cfg["teacher_sims"]) and np.isfinite(value).all()
            assert not counts[~np.stack([s.get_legal_mask() for s in public])].any()
            rows, actions = counts.nonzero()
            shallow, deep = [], []
            for i, (legal, _, _, visits, _, _) in enumerate(snap[cfg["selfplay_sims"]]):
                assert visits.sum() == cfg["selfplay_sims"]
                shallow.append(legal[visits.argmax()])
                deep.append(legal[counts[i, legal].argmax()])
            parts.append(dict(states=states[block].copy(), game_ids=ids[block], validation=ids[block]%10 == 0,
                              widths=np.bincount(rows).astype(np.uint16), actions=actions.astype(np.uint16),
                              visits=counts[rows, actions], value=np.asarray(value, np.float32),
                              shallow=np.asarray(shallow, np.uint16), deep=np.asarray(deep, np.uint16),
                              player=np.asarray([s.current_player for s in public], np.uint8),
                              hidden=np.asarray([s.face_down_count for s in public], np.uint8)))
            record["labelled"] += len(public)
            if time.monotonic()-last > 150:
                publish()
                last = time.monotonic()
        if smoke:
            break
        if record["labelled"] == len(ids) and time.monotonic() < stop:
            publish()
            last = time.monotonic()
    if parts:
        publish(True)
    else:
        raise RuntimeError("Insufficient time to produce labels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.seconds, args.smoke)
