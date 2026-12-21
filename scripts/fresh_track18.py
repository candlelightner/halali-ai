"""Collect three independent Track 18 replay archives, resuming by finished replica.

States, counts, action utilities and TD targets share one row order. Index the
Blue-perspective final labels with ids. Search and TD use the mover perspective.
"""
import argparse
from hashlib import blake2b
import json
from pathlib import Path
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from agents.fast_neural_mcts import FastBatchedChanceMCTS, load_fast_mcts_lib
from halali.constants import ACTION_SPACE_SIZE, PLAYER_BLUE
from halali.fast_engine import FastHalaliEngine
from scripts.collect_track15 import BucketedReplay
from scripts.collect_track17 import PARENT
from scripts.eval_track8_matched import SAFETY_LIMIT, load_model
from scripts.run_track9_distill import STATE_BYTES, atomic, digest, restore_state
from scripts.track12_states import pack


def td_returns(roots, terminal_blue, lam):
    """Undiscounted TD(lambda) at each decision, starting with Blue on ply zero."""
    result = np.empty(len(roots), dtype=np.float64)
    result[-1] = terminal_blue if len(roots) % 2 else -terminal_blue
    for t in range(len(roots) - 2, -1, -1):
        result[t] = -((1 - lam) * roots[t + 1] + lam * result[t + 1])
    return result


def checked_returns(game, roots, lam):
    if not game.done or not roots or len(roots) != game.ply_count:
        raise ValueError("Missing roots or unfinished trajectory")
    terminal = .92 * game.outcome(PLAYER_BLUE) + .08 * np.tanh((game.scores[0] - game.scores[1]) / 30.)
    roots = np.asarray(roots, dtype=np.float64)
    signs = np.where(np.arange(len(roots)) % 2 == 0, 1., -1.)
    one_step = np.append(-roots[1:], signs[-1] * terminal)
    np.testing.assert_array_equal(td_returns(roots, terminal, 0.), one_step)
    np.testing.assert_array_equal(td_returns(roots, terminal, 1.), signs * terminal)
    result = td_returns(roots, terminal, lam)
    for values in (roots, result):
        if not np.isfinite(values).all() or np.max(np.abs(values)) > 1.00001:
            raise ValueError("Out-of-range search utility or TD return")
    return result


def retain(pool, seen, cap, rng, state, snapshot, policy, root, sims):
    # Hash only the public observation. Engine bytes also include the ply number.
    key = blake2b(state.encode_obs().tobytes(), digest_size=16).digest()
    if key in seen:
        return
    seen.add(key)
    slot = len(seen) - 1 if len(seen) <= cap else int(rng.integers(len(seen)))
    if slot >= cap:
        return
    actions, _, _, visits, sums, _ = snapshot
    if not state.belief_mode or state.hidden_board.any():
        raise ValueError("Private training position")
    if (visits.sum() != sims or (visits < 0).any()
            or not np.array_equal(actions, state.get_legal_actions())
            or not np.array_equal(visits, np.rint(policy[actions] * sims))):
        raise ValueError("Search snapshot disagrees with public legal actions or policy")
    used = visits > 0
    q = sums[used] / visits[used]
    if np.max(np.abs(q)) > 1.00001 or not np.isclose(q @ visits[used] / sims, root, atol=1e-5):
        raise ValueError("Action values disagree with root utility")
    # Keep only visited edges. Boolean indexing also releases the dense snapshot buffers.
    row = (key, state.ply_count, bytes.fromhex(pack(state)), actions[used],
           visits[used].astype(np.uint16), q.astype(np.float16))
    if slot == len(pool):
        pool.append(row)
    else:
        pool[slot] = row


def collect(search, cfg):
    start = time.monotonic()
    seed, n, cap = cfg["seed"], cfg["games"], cfg["cap"]
    budget_rng, search_rng, play_rng, sample_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
    ]
    games = [FastHalaliEngine(seed=seed + i) for i in range(n)]
    pools, seen, history = ([[] for _ in games], [set() for _ in games], [[] for _ in games])
    active = list(range(n))
    ply = full_plies = full_roots = fast_roots = 0
    while active:
        if ply >= SAFETY_LIMIT:
            raise RuntimeError("Trajectory reached the safety limit")
        full = budget_rng.random() < cfg["full_probability"]
        sims = cfg["full_sims"] if full else cfg["fast_sims"]
        if full:
            full_plies += 1
            full_roots += len(active)
        else:
            fast_roots += len(active)
        public = [games[i].to_belief_state() for i in active]
        snapshots = {sims: None} if full and ply >= cfg["min_ply"] else None
        policies, roots = search.search_puct_batch(
            public, sims, search_rng, add_noise=False, root_snapshots=snapshots,
        )
        remaining = []
        temp = .75 if ply < 16 else .20
        for j, i in enumerate(active):
            state = public[j]
            if state.current_player != ply % 2 or state.ply_count != ply:
                raise ValueError("Unexpected turn order")
            history[i].append(roots[j])
            legal = state.get_legal_actions()
            if snapshots is not None and len(legal) > 1:
                retain(pools[i], seen[i], cap, sample_rng, state, snapshots[sims][j],
                       policies[j], roots[j], sims)
            weights = policies[j][legal].astype(np.float64) ** (1 / temp)
            action = int(play_rng.choice(legal, p=weights / weights.sum()))
            if not games[i].step(action):
                remaining.append(i)
        active = remaining
        ply += 1
        if ply % 100 == 0:
            print("Replicate", cfg["replicate"], "ply", ply, "live", len(active),
                  "seconds", round(time.monotonic() - start), flush=True)

    td = [checked_returns(g, r, cfg["td_lambda"]) for g, r in zip(games, history)]
    retained = sum(map(len, pools))
    if not retained or any(len(pool) != min(cap, len(keys)) for pool, keys in zip(pools, seen)):
        raise ValueError("Unexpected reservoir size")
    # Keep identical observations out of different game splits, as in Track 17.
    unique = {}
    for i, pool in enumerate(pools):
        for key, *row in pool:
            unique.setdefault(key, (i, *row))
    positions = len(unique)
    data = dict(states=np.empty((positions, STATE_BYTES), dtype=np.uint8),
                ids=np.empty(positions, dtype=np.int32),
                winner=np.asarray([g.winner for g in games], dtype=np.int8),
                margin=np.asarray([g.scores[0] - g.scores[1] for g in games], dtype=np.int16),
                plies=np.asarray([g.ply_count for g in games], dtype=np.int32),
                counts=np.zeros((positions, ACTION_SPACE_SIZE), dtype=np.uint16),
                targets=np.zeros((positions, ACTION_SPACE_SIZE), dtype=np.float16),
                td=np.empty(positions, dtype=np.float32))
    for j, (i, t, raw, actions, visits, q) in zip(sample_rng.permutation(positions), unique.values()):
        data["states"][j] = np.frombuffer(raw, dtype=np.uint8)
        data["ids"][j] = i
        data["counts"][j, actions] = visits
        data["targets"][j, actions] = q
        data["td"][j] = td[i][t]
        public = restore_state(data["states"][j])
        if public.ply_count != t or not public.get_legal_mask()[actions].all():
            raise ValueError("Misaligned packed position")
    if (not np.all(data["counts"].sum(axis=1) == cfg["teacher_sims"])
            or full_roots + fast_roots != data["plies"].sum()):
        raise ValueError("Incomplete trajectory or search labels")
    stats = dict(replicate=cfg["replicate"], seed=seed, positions=positions,
                 games=n, games_sampled=len(np.unique(data["ids"])), eligible=sum(map(len, seen)),
                 duplicate_positions_removed=retained - positions,
                 full_plies=full_plies, fast_plies=ply - full_plies, full_roots=full_roots,
                 fast_roots=fast_roots, max_plies=ply, td_min=float(data["td"].min()),
                 td_max=float(data["td"].max()), collection_seconds=round(time.monotonic() - start, 3))
    return data, stats


def run(smoke=False):
    os.environ["HALALI_CHANCE_MODE"] = "baseline"
    dest = ROOT / ("logs" if smoke else "data")
    report = ROOT / ("logs" if smoke else "experiments") / "track18_fresh.json"
    dest.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    full = 8 if smoke else 128
    config = dict(version=1, smoke=smoke, parent=digest(PARENT), games=12 if smoke else 512,
                  holdout=2 if smoke else 64, cap=8 if smoke else 64, min_ply=6,
                  full_sims=full, fast_sims=4 if smoke else 32, teacher_sims=full,
                  full_probability=.45, chance_mode="baseline", add_noise=False,
                  temperature="0.75 before ply 16, then 0.20", td_lambda=.7, score_weight=.08,
                  seed_prefix=18_400_001, seed_stride=10_000, replicas=3)
    if config["parent"] != json.loads((ROOT / "experiments/track15_extended.json").read_text())["sha256"]:
        raise ValueError("Track 15 extended checkpoint mismatch")
    summary = dict(config=config, replicates=[], complete=False)
    if report.exists():
        summary = json.loads(report.read_text())
        if summary["config"] != config:
            raise ValueError("Incompatible collection report")
    search = None
    for rep in range(config["replicas"]):
        cfg = dict(config, replicate=rep, seed=config["seed_prefix"] + rep * config["seed_stride"])
        path = dest / f"track18_fresh_{rep}.npz"
        if rep < len(summary["replicates"]):
            saved = summary["replicates"][rep]
            if saved["seed"] != cfg["seed"] or not path.exists() or digest(path) != saved["sha256"]:
                raise ValueError(f"Missing or modified completed replica {rep}")
            print("Verified", path, flush=True)
            continue
        if path.exists():
            # A disconnect after the atomic NPZ rename can precede the report update.
            with np.load(path, allow_pickle=False) as archive:
                if json.loads(archive["config"].item()) != cfg:
                    raise ValueError(f"Incompatible archive {path}")
                stats = json.loads(archive["stats"].item())
                if (stats["positions"] != len(archive["ids"])
                        or not np.all(archive["counts"].sum(axis=1) == full)):
                    raise ValueError(f"Invalid interrupted archive {path}")
            stats["seconds"] = stats["collection_seconds"]
            stats["recovered"] = True
        else:
            if search is None:
                if load_fast_mcts_lib().mcts_chance_mode() != 0:
                    raise RuntimeError("Expected baseline chance search")
                device = torch.device("cuda")
                model = load_model(PARENT, device)
                search = FastBatchedChanceMCTS(model, device, score_weight=config["score_weight"])
                search.puct_evaluator = BucketedReplay(model, device, search.score_weight)
            start = time.monotonic()
            data, stats = collect(search, cfg)
            atomic(path, lambda f: np.savez_compressed(
                f, config=json.dumps(cfg), stats=json.dumps(stats, allow_nan=False), **data))
            del data
            stats["seconds"] = round(time.monotonic() - start, 3)
        stats.update(file=path.name, sha256=digest(path))
        summary["replicates"].append(stats)
        summary["complete"] = len(summary["replicates"]) == config["replicas"]
        atomic(report, lambda f: f.write(json.dumps(summary, indent=2, allow_nan=False).encode()))
        print("Saved replica", rep, stats, flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
