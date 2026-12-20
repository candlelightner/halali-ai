"""Sample public decisions from frozen Track 6 playing itself at P64."""
import argparse
import hashlib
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
from scripts.eval_track8_matched import load_model
from scripts.search_replay import SearchReplay
from scripts.track12_states import pack
from scripts.track12_config import SEED, folder

PARENT = ROOT / "checkpoints/hybrid_large_a100_best.pt"


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
    tmp.replace(path)


def make_search():
    os.environ["HALALI_CHANCE_MODE"] = "baseline"
    assert torch.cuda.is_available() and load_fast_mcts_lib().mcts_chance_mode() == 0
    device = torch.device("cuda")
    model = load_model(PARENT, device)
    search = FastBatchedChanceMCTS(model, device)
    search.puct_evaluator = SearchReplay(model, device, search.score_weight)
    return search


def choose(policy, legal):
    return int(legal[np.argmax(policy[legal])])


def collect(smoke):
    cfg = dict(games=8 if smoke else 256, sims=4 if smoke else 64,
               seed=SEED + (1000 if smoke else 0), per_stratum=2,
               checkpoint=PARENT.name, sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(),
               chance="baseline", sampling="uniform non-forced turns per game, color and phase")
    search = make_search()
    start = time.monotonic()
    envs = [FastHalaliEngine(seed=cfg["seed"] + i) for i in range(cfg["games"])]
    active = list(range(len(envs)))
    rng = np.random.default_rng(cfg["seed"] + 2000)
    sampling = np.random.default_rng(cfg["seed"] + 3000)
    strata = {}
    while active:
        states = [envs[i].to_belief_state() for i in active]
        policies, _ = search.search_puct_batch(states, cfg["sims"], rng, add_noise=False)
        remaining = []
        for i, public, policy in zip(active, states, policies):
            ply = public.ply_count
            if ply >= 10000:
                raise RuntimeError("Safety limit reached")
            legal = public.get_legal_actions()
            action = choose(policy, legal)
            if len(legal) > 1:
                assert public.belief_mode and not public.hidden_board.any()
                n = public.face_down_count
                phase = "opening" if n >= 30 else "middle" if n >= 10 else "late" if n else "revealed"
                side = "blue" if public.current_player == 0 else "brown"
                pool = strata.setdefault((i, side, phase), dict(seen=0, rows=[]))
                pool["seen"] += 1
                slot = pool["seen"] - 1 if pool["seen"] <= cfg["per_stratum"] else int(sampling.integers(pool["seen"]))
                if slot < cfg["per_stratum"]:
                    row = dict(game=i, side=side, phase=phase, ply=ply, hidden=n,
                               state=pack(public), played=action, legal=len(legal))
                    if slot == len(pool["rows"]):
                        pool["rows"].append(row)
                    else:
                        pool["rows"][slot] = row
            if not envs[i].step(action):
                remaining.append(i)
        active = remaining
        if active and envs[active[0]].ply_count % 100 == 0:
            print("ply", envs[active[0]].ply_count, "live", len(active), "seconds", round(time.monotonic()-start))

    samples = [dict(row, available=p["seen"]) for p in strata.values() for row in p["rows"]]
    for j, row in enumerate(samples):
        row["id"] = j
    outcomes = [dict(scores=g.scores, plies=g.ply_count, winner=g.winner) for g in envs]
    path = folder(smoke, "data") / "track12_positions.json"
    save(path, dict(config=cfg, outcomes=outcomes, samples=samples))
    print("Saved", len(samples), "public positions in", len(outcomes), "finished games", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    collect(parser.parse_args().smoke)
