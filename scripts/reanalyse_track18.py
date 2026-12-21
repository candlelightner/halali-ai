"""Refresh a uniform sample of distinct Track 10 public observations at P128.

Run python3 scripts/reanalyse_track18.py [--smoke] on the L4. Rerunning the
production command resumes the last verified prefix with identical source hashes.
The replay supplies past outcomes and margins. Only the search labels are new.
"""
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
from halali.constants import (
    ACTION_SPACE_SIZE, ENDGAME_TOTAL_PLIES, INITIAL_TILE_COUNTS, MAX_NO_PROGRESS_PLIES,
    OBS_SHAPE, TILE_OWNER, TOTAL_TILES, TileType,
)
from halali.engine import (
    BLUE_INITIAL_OWN, BROWN_INITIAL_OWN, SCORE_NORM, TILE_TO_OBS_CHANNEL, transform_obs_batch,
)
from halali.fast_engine import FastHalaliEngine
from scripts.collect_track15 import BucketedReplay
from scripts.eval_track8_matched import load_model
from scripts.run_track9_distill import atomic, digest, restore_state
from scripts.run_track11_score import SOURCE, replay

PARENT = ROOT / "checkpoints/track15_extended.pt"
EXCLUDE = ROOT / "data/track17_targets.npz"
CHANNEL_TO_TILE = np.argsort(TILE_TO_OBS_CHANNEL).astype(np.uint8)
OWNERS = np.asarray(TILE_OWNER)
SEED = 18_050_001


def restore_obs(obs):
    """Recover a live public belief position from the original 36 FP16 planes.

    Absolute ply is absent. Its zero sentinel is irrelevant to baseline chance
    search. Both actual end conditions (endgame and no-progress clocks) are kept.
    No private tiles or historical policy targets enter the reconstruction.
    """
    x = np.asarray(obs, dtype=np.float16)
    if x.shape != OBS_SHAPE or not np.isfinite(x).all():
        raise ValueError("Malformed replay observation")
    state = FastHalaliEngine(belief_mode=True)
    s = state._state
    state.board[:] = CHANNEL_TO_TILE[x[:12].reshape(12, -1).argmax(0)]
    me = 0 if x[17, 0, 0] else 1
    s.current_player = me

    def scalar(channel, scale):
        return round(float(x[channel, 0, 0]) * scale)

    def marker(channel):
        squares = np.flatnonzero(x[channel])
        if len(squares) > 1:
            raise ValueError("Multiple markers in one observation plane")
        return int(squares[0]) if len(squares) else -1

    s.frozen_bird_sq = marker(12)
    for i, side in enumerate((me, 1-me)):
        s.scores[side] = scalar(18+i, SCORE_NORM)
        s.pingpong_src[side] = marker(13+2*i)
        s.pingpong_dst[side] = marker(14+2*i)
    s.face_down_count = scalar(21, TOTAL_TILES)
    s.endgame_plies_left = scalar(23, ENDGAME_TOTAL_PLIES)
    s.no_progress_plies = scalar(24, MAX_NO_PROGRESS_PLIES)
    for i, initial in enumerate(INITIAL_TILE_COUNTS):
        s.unrevealed_counts[i] = scalar(25+i, initial)
    s.blue_own_count = scalar(32, BLUE_INITIAL_OWN)
    s.brown_own_count = scalar(33, BROWN_INITIAL_OWN)
    if (not state.belief_mode or state.hidden_board.any() or state.done or
            not np.array_equal(state.encode_obs().astype(np.float16), x)):
        raise ValueError("Reconstructed observation differs from replay")
    owners = OWNERS[state.board]
    if (s.face_down_count != np.count_nonzero(state.board == TileType.FACE_DOWN)
            or sum(s.unrevealed_counts) != s.face_down_count
            or any(not 0 <= v <= cap for v, cap in zip(s.unrevealed_counts, INITIAL_TILE_COUNTS))
            or s.blue_own_count != np.count_nonzero(owners == 0)
            or s.brown_own_count != np.count_nonzero(owners == 1)
            or not 0 <= s.no_progress_plies < MAX_NO_PROGRESS_PLIES
            or not 0 <= s.endgame_plies_left <= ENDGAME_TOTAL_PLIES
            or bool(s.face_down_count) == bool(s.endgame_plies_left)
            or (not s.face_down_count and min(s.blue_own_count, s.brown_own_count) == 0)):
        raise ValueError("Inconsistent counts or terminal replay position")
    return state


def fingerprint(obs):
    return sha256(obs.tobytes()).digest()


def exclusion_keys():
    """Exclude the entire Track 17 set, including D4-equivalent inputs."""
    with np.load(EXCLUDE, allow_pickle=False) as archive:
        states = archive["states"]
    excluded = set()
    for i in range(0, len(states), 512):
        obs = np.stack([restore_state(row).encode_obs() for row in states[i:i+512]]).astype(np.float16)
        for symmetry in range(8):
            transformed = transform_obs_batch(obs, np.full(len(obs), symmetry))
            excluded.update(map(fingerprint, transformed))
    return excluded, len(states)


def sample(cfg):
    excluded, reference_rows = exclusion_keys()
    src = replay()
    obs = src["obs"]
    if obs.dtype != np.float16 or obs.shape != (450000, *OBS_SHAPE):
        raise ValueError("Unexpected replay dtype or shape")
    # Randomly select one occurrence per observed state, then sample the keys.
    # Stopping deduplication at the first N unique rows would favor common states.
    rng = np.random.default_rng(cfg["seed"])
    representative = {}
    overlap = 0
    for i in rng.permutation(len(obs)):
        key = fingerprint(obs[i])
        if key in excluded:
            overlap += 1
        else:
            representative[key] = i
    ix = rng.choice(np.fromiter(representative.values(), dtype=np.int64),
                    size=cfg["positions"], replace=False)
    coverage = dict(source_rows=len(obs), track17_rows=reference_rows, excluded_replay_rows=overlap,
                    unique_eligible=len(representative), duplicate_eligible_rows=len(obs)-overlap-len(representative),
                    selected=len(ix), selected_track17_symmetry_overlap=0)
    data = dict(obs=obs[ix], mask=src["legal_mask"][ix].astype(bool),
                result=src["wdl_cls"][ix].astype(np.int64), margin=src["score_diff"][ix].astype(np.float32))
    policy = src["policy"][ix].astype(np.float32)
    full = src["train_policy"][ix].astype(bool)
    if (not np.isfinite(policy).all() or np.any(policy < 0) or policy[~data["mask"]].any()
            or not np.allclose(policy.sum(1), 1., atol=.001) or not np.isin(data["result"], [0,1,2]).all()):
        raise ValueError("Invalid historical policy or outcome")
    policy /= policy.sum(1, keepdims=True)
    states = []
    for row, mask in zip(data["obs"], data["mask"]):
        state = restore_obs(row)
        if not mask.any() or not np.array_equal(state.get_legal_mask(), mask):
            raise ValueError("Legal moves differ from the replay mask")
        states.append(state)
    selected = set(map(fingerprint, data["obs"]))
    if len(selected) != len(states) or not selected.isdisjoint(excluded):
        raise ValueError("Sample uniqueness or exclusion check failed")
    hidden = np.array([s.face_down_count for s in states])
    coverage.update(blue=int(data["obs"][:,17,0,0].sum(dtype=np.float64)),
                    full_search=int(full.sum()), forced=int((data["mask"].sum(1)==1).sum()),
                    opening=int((hidden>=30).sum()), middle=int(((hidden>=10)&(hidden<30)).sum()),
                    late=int(((hidden>0)&(hidden<10)).sum()), revealed=int((hidden==0).sum()),
                    roundtrip_obs_and_mask_checked=len(states))
    return states, data, policy, full, coverage


def reanalyse(search, states, cfg, start):
    sims = cfg["teacher_sims"]
    stats = {sims: None}
    policies, roots = search.search_puct_batch(states, sims, np.random.default_rng(cfg["seed"]+1+start),
                                              add_noise=False, root_snapshots=stats)
    counts = np.rint(np.stack(policies)*sims).astype(np.uint16)
    q = np.zeros_like(counts, dtype=np.float32)
    for i, (actions, _, _, visits, sums, _) in enumerate(stats[sims]):
        if (not np.array_equal(actions, states[i].get_legal_actions()) or visits.sum()!=sims
                or not np.array_equal(visits, counts[i,actions])):
            raise ValueError("Invalid search support or visits")
        used = visits > 0
        q[i,actions[used]] = sums[used]/visits[used]
    np.testing.assert_allclose((counts*q).sum(1)/sims, roots, atol=1e-5)
    if not np.isfinite(q).all() or np.abs(q).max() > 1.00001:
        raise ValueError("Invalid mover utilities")
    return counts, q.astype(np.float16)


def drift(old, counts, full, sims):
    new = counts.astype(np.float32)/sims
    tv = np.abs(new-old).sum(1)*.5
    changed = old.argmax(1)!=new.argmax(1)
    unsupported = (new*(old==0)).sum(1)
    groups = {}
    for name, ix in (("all", np.ones(len(old),bool)), ("historical_full", full), ("historical_fast", ~full)):
        if ix.any():
            groups[name] = dict(n=int(ix.sum()), mean_total_variation=float(tv[ix].mean()),
                                top_move_changed=float(changed[ix].mean()),
                                new_mass_on_old_zeros=float(unsupported[ix].mean()))
    return groups


def run(smoke):
    start = time.monotonic()
    os.environ["HALALI_CHANCE_MODE"] = "baseline"
    if load_fast_mcts_lib().mcts_chance_mode() != 0:
        raise RuntimeError("Requires baseline chance mode")
    path = ROOT / ("logs" if smoke else "data") / "track18_reanalysis.npz"
    report = ROOT / ("logs" if smoke else "experiments") / "track18_reanalysis.json"
    path.parent.mkdir(exist_ok=True)
    report.parent.mkdir(exist_ok=True)
    cfg = dict(version=1, seed=SEED, smoke=smoke, positions=64 if smoke else 32768,
               batch=32 if smoke else 320, teacher_sims=128, chance_mode="baseline", add_noise=False,
               source=digest(ROOT / SOURCE), parent=digest(PARENT), exclude=digest(EXCLUDE),
               sampling="Uniform without replacement over distinct FP16 observations excluding Track 17 D4 orbits",
               ply="Not encoded. Absolute ply set to zero. Baseline chance mode and game rules ignore it.")
    track17 = json.loads((ROOT / "experiments/track17_training.json").read_text())["config"]
    track11 = json.loads((ROOT / "experiments/track11_training.json").read_text())
    if (cfg["source"] != track11["inputs"][SOURCE] or cfg["parent"] != track17["source"]["parent"]
            or cfg["exclude"] != track17["source_sha256"]):
        raise ValueError("Replay, parent or exclusion archive differs from study records")
    states, data, old, full, coverage = sample(cfg)
    print("Validated", coverage, flush=True)
    n = len(states)
    counts = np.empty((n,ACTION_SPACE_SIZE),np.uint16)
    targets = np.empty_like(counts, dtype=np.float16)
    done, search_seconds = 0, 0.
    if path.exists() and not smoke:
        with np.load(path,allow_pickle=False) as saved:
            if json.loads(saved["config"].item()) != cfg:
                raise ValueError("Cannot resume incompatible replay settings")
            done = len(saved["counts"])
            if not (0 < done <= n and (done == n or done % cfg["batch"] == 0)):
                raise ValueError("Invalid saved search prefix")
            for key, arr in data.items():
                np.testing.assert_array_equal(saved[key], arr[:done])
            counts[:done], targets[:done] = saved["counts"], saved["targets"]
            search_seconds = float(saved["search_seconds"])
        print("Restored", done, "searches", flush=True)
    resumed = done
    setup_seconds = time.monotonic()-start
    device = torch.device("cuda")
    if done < n:
        model = load_model(PARENT, device)
        search = FastBatchedChanceMCTS(model,device)
        search.puct_evaluator = BucketedReplay(model,device,search.score_weight)

    def validate(end):
        c, q = counts[:end], targets[:end]
        if (np.any(c.sum(1)!=cfg["teacher_sims"]) or c[~data["mask"][:end]].any()
                or not np.isfinite(q).all() or np.any(np.abs(q)>1) or q[c==0].any()):
            raise ValueError("Invalid visits, support or utilities in saved search rows")
    validate(done)
    for i in range(done,n,cfg["batch"]):
        end = min(i+cfg["batch"], n)
        before = time.monotonic()
        counts[i:end], targets[i:end] = reanalyse(search,states[i:end],cfg,i)
        search_seconds += time.monotonic()-before
        if end == n or (i//cfg["batch"]+1)%16 == 0:
            validate(end)
            atomic(path, lambda f: np.savez_compressed(
                f, config=json.dumps(cfg), counts=counts[:end], targets=targets[:end],
                search_seconds=search_seconds, **{k:v[:end] for k,v in data.items()}))
            print("Saved", end, "of", n, "searches", round(search_seconds,2), "search seconds", flush=True)
    with np.load(path,allow_pickle=False) as saved:
        for key, value in dict(**data, counts=counts, targets=targets).items():
            if saved[key].dtype != value.dtype or not np.array_equal(saved[key],value):
                raise ValueError(f"Roundtrip failed for {key}")
    stats = dict(config=cfg, complete=True, coverage=coverage, sha256=digest(path),
                 gpu=torch.cuda.get_device_name(device), resumed_rows=resumed,
                 setup_seconds=setup_seconds, search_seconds=search_seconds,
                 positions_per_search_second=n/search_seconds, drift=drift(old,counts,full,cfg["teacher_sims"]),
                 interpretation="Descriptive only. Historical full policies were noisy and pruned. Fast turns had "
                 "different budgets. Teacher weights also changed. A changed action does not establish a gain. "
                 "Outcome and margin labels retain historical play. Top ties use the first legal action ID.")
    stats["invocation_seconds"] = time.monotonic()-start
    atomic(report, lambda f:f.write(json.dumps(stats,allow_nan=False,indent=2).encode()))
    print("Complete", report, stats["drift"], flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
