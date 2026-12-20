"""Paired counterfactual games for search disagreements, with fresh confirmation."""
import argparse
from collections import defaultdict, deque
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.track12_config import folder as cohort_folder
from scripts.collect_track12 import make_search, save, choose, SEED, PARENT
from scripts.track12_states import unpack, determinize, pack


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def layouts(public):
    """Count assignments of the remaining pieces and hunter orientations."""
    counts = public.unrevealed_counts
    return math.factorial(sum(counts)) // math.prod(math.factorial(k) for k in counts) * 4**counts[3]


def plan(rows, cfg, screen):
    if screen is None:
        # Draw positions inside each stratum before seeing any continuation results.
        groups = defaultdict(list)
        for row in rows:
            if row["base"]["action"] != row["deep"]["action"]:
                groups[row["phase"], row["side"]].append(row["id"])
        rng = np.random.default_rng(cfg["seed"])
        ids = []
        for (phase, side), group in sorted(groups.items()):
            rng.shuffle(group)
            ids.extend(group if phase == "revealed" else group[:cfg["per_stratum"]])
        return sorted(ids)

    # Select based on screening results only. Never reuse screening draws in
    # confirmation estimates, and spread the limited budget across source games.
    assert screen["complete"]
    scores = defaultdict(list)
    for r in screen["records"]:
        i = r["id"]
        if rows[i]["hidden"] >= 10:
            scores[i].append(((r["deep"][0]-r["base"][0])/2, r["deep"][1]-r["base"][1]))
    ranked = sorted(scores, key=lambda i: (*np.mean(scores[i], axis=0), -i), reverse=True)
    games, ids = set(), []
    for i in ranked:
        if np.mean(scores[i], axis=0)[0] <= 0 or rows[i]["game"] in games:
            continue
        ids.append(i)
        games.add(rows[i]["game"])
        if len(ids) == cfg["confirm_limit"]:
            break
    return ids


def run(smoke, confirm):
    dest = cohort_folder(smoke)
    src = cohort_folder(smoke, "data") / "track12_positions.json"
    search_file = dest / "track12_search.json"
    screen_file = dest / "track12_screen.json"
    path = dest / "track12_confirm.json" if confirm else screen_file
    samples = json.loads(src.read_text())["samples"]
    audit = json.loads(search_file.read_text())
    rows = audit["rows"]
    assert audit["complete"] and audit["config"]["source"] == digest(src)
    assert audit["config"]["collection"]["sha256"] == digest(PARENT)
    assert len(rows) == len(samples) and audit["config"]["collection"]["sims"] == (4 if smoke else 64)
    cfg = dict(version=1, smoke=smoke, seed=SEED+(6000 if confirm else 5000),
               per_stratum=2 if smoke else 40, confirm_limit=3 if smoke else 32,
               draws=(3 if confirm else 2) if smoke else (32 if confirm else 8),
               sims=4 if smoke else 64, batch=16 if smoke else 192,
               search_sha256=digest(search_file), screen_sha256=digest(screen_file) if confirm else None,
               score="outcome +1/0/-1, final margin, additional plies, original mover perspective")
    screen = json.loads(screen_file.read_text()) if confirm else None
    ids = plan(rows, cfg, screen)
    play_pairs(samples, rows, ids, cfg, path)


def play_pairs(samples, rows, ids, cfg, path):
    """Run each alternative against the same hidden board and continuation policy."""
    positions = {i: unpack(samples[i]["state"]) for i in ids}
    tasks = [(i, d) for i in ids for d in range(cfg["draws"] if layouts(positions[i]) > 1 else 1)]
    np.random.default_rng(cfg["seed"]+1).shuffle(tasks)
    out = dict(config=cfg, ids=ids, records=[], total=len(tasks), complete=False)
    if path.exists() and not cfg["smoke"]:
        out = json.loads(path.read_text())
        if out["config"] != cfg or ids != out["ids"] or len(tasks) != out["total"]:
            raise ValueError("Mismatched continuation inputs")
    finished = {(r["id"], r["draw"]) for r in out["records"]}
    assert len(finished) == len(out["records"]) and finished.issubset(set(tasks))
    pending = deque(key for key in tasks if key not in finished)
    print("Selected", len(ids), "positions,", len(tasks), "pairs,", len(finished), "finished")
    if out["complete"]:
        return
    search = make_search()
    rng = np.random.default_rng(cfg["seed"]+2)
    partial = {}
    active = []
    start = time.monotonic()

    def advance(key, branch, world, action):
        i, d = key
        if world.step(action):
            side = positions[i].current_player
            margin = world.scores[side]-world.scores[1-side]
            plies = world.ply_count-positions[i].ply_count
            partial[key][branch] = [int(world.outcome(side)), margin, plies]
            if len(partial[key]) == 2:
                out["records"].append(dict(id=i, draw=d, **partial.pop(key)))
        else:
            if world.ply_count >= 10000:
                raise RuntimeError(f"Safety limit reached at {key}, {branch}")
            active.append((key, branch, world))

    steps = 0
    while pending or active:
        while pending and len(active) <= cfg["batch"]-2:
            key = pending.popleft()
            i, d = key
            state = positions[i]
            assert i == rows[i]["id"] and state.current_player == int(rows[i]["side"] == "brown")
            assert rows[i]["base"]["action"] != rows[i]["deep"]["action"]
            world = determinize(state, np.random.default_rng([cfg["seed"], i, d]))
            assert pack(world) == samples[i]["state"]
            partial[key] = {}
            for branch in ("base", "deep"):
                action = rows[i][branch]["action"]
                assert action in world.legal_actions()
                advance(key, branch, world.clone(), action)
        batch, active = active, []
        if batch:
            public = [w.to_belief_state() for _, _, w in batch]
            policies, _ = search.search_puct_batch(public, cfg["sims"], rng, add_noise=False)
            for (key, branch, w), state, policy in zip(batch, public, policies):
                advance(key, branch, w, choose(policy, state.get_legal_actions()))
        steps += 1
        if steps % 200 == 0:
            save(path, out)
            print("Saved", len(out["records"]), "/", len(tasks), "pairs, active", len(active),
                  "steps", steps, "seconds", round(time.monotonic()-start))
    assert not partial and len(out["records"]) == len(tasks)
    out["records"].sort(key=lambda r: (r["id"], r["draw"]))
    out["complete"] = True
    save(path, out)
    print("Finished", len(tasks), "pairs in", round(time.monotonic()-start), "seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    run(args.smoke, args.confirm)
