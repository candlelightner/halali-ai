"""Paired Track 15 confirmation at equal P128, including external-opponent contrasts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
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
from agents.search_agents import ExpectiAlphaBetaAgent
from eval.batched_arena import play_batched_duplicate_match
from scripts.collect_track15 import BucketedReplay
from scripts.eval_track8_matched import (
    BOOTSTRAPS, BOOTSTRAP_SEED, SAFETY_LIMIT, board_values, bootstrap, load_model, record_match,
)
from scripts.eval_track13 import Player

FILES = dict(extended="track15_extended.pt", distilled="track15_distilled.pt",
             track6="hybrid_large_a100_best.pt", pfsp="pfsp_league_s5a_best.pt")
DIRECT = [("extended", "distilled"), ("extended", "track6"), ("distilled", "track6")]
OUTSIDE = ("pfsp", "classical")
ROSTER = ("extended", "distilled", "track6")
PLAN = DIRECT + [(a, b) for b in OUTSIDE for a in ROSTER]


class Classical(ExpectiAlphaBetaAgent):
    """Match tie breaks across trials even when unrelated games end at different times."""

    def __init__(self, cfg):
        super().__init__(depth=cfg["classical_depth"], name="classical")
        self.offset = cfg["seed"]
        self.pool = ThreadPoolExecutor(max_workers=8)

    def select_game_batch(self, states, rng, game_ids):
        def choose(state, game):
            board = self.offset + game // 2
            stream = np.random.default_rng([16003, board, state.current_player, state.ply_count])
            return self.select_action(state, stream)
        return list(self.pool.map(choose, states, game_ids))


def configuration(smoke):
    gate = json.loads((ROOT / "experiments/track15_gate.json").read_text())
    extended = json.loads((ROOT / "experiments/track15_extended.json").read_text())
    expected = dict(extended=extended["sha256"], distilled=gate["checkpoints"]["student"]["sha256"],
                    track6=gate["checkpoints"]["teacher"]["sha256"],
                    pfsp="ef416b7d1102cce1329d0471ee0e300fb1edcf511c5b34d7d5f74dfb46b3d1ba")
    fingerprints = {}
    for name, file in FILES.items():
        actual = sha256((ROOT / "checkpoints" / file).read_bytes()).hexdigest()
        if actual != expected[name]:
            raise ValueError(f"Wrong checkpoint for {name}")
        fingerprints[name] = dict(file=file, sha256=actual)
    return dict(version=1, smoke=smoke, pairs=2 if smoke else 160,
                seed=16_999_001 if smoke else 16_100_001,
                schedule=dict(base=4 if smoke else 128), classical_depth=1 if smoke else 4,
                classical_ties="salt 16003, board seed, classical side, ply",
                chance_mode="baseline", max_plies_safety=SAFETY_LIMIT,
                checkpoints=fingerprints, plan=[list(p) for p in PLAN],
                primary="Extended minus Track 6 score, equal weight to PFSP and classical per board",
                bootstrap=dict(unit="whole board across colors and opponents", draws=BOOTSTRAPS,
                               seed=BOOTSTRAP_SEED, method="percentile", coverage="pointwise 95%"),
                scoring="Natural ending. Win 1, draw 0.5, loss 0. Positive margin favors first player.")


def analyze(data):
    cfg = data["config"]
    scores = {}
    for (a, b) in PLAN:
        key = f"{a}_vs_{b}"
        if key not in data["matches"]:
            continue
        row = data["matches"][key]
        values = board_values(row, a, b, cfg["seed"], cfg["pairs"])
        assert np.isclose(values[:, :, 0, 0].mean(), row["summary"]["a_win_rate"])
        for name in (a, b):
            if name in FILES:
                assert row["compute"][name]["sims_per_move"] == cfg["schedule"]["base"]
        scores[a, b] = values
        row["estimates"] = bootstrap(values)["natural"]
    if len(scores) != len(PLAN):
        return
    for a in ROSTER:
        scores[a, "outside"] = (scores[a, "pfsp"] + scores[a, "classical"]) / 2
        data["outside"][a] = bootstrap(scores[a, "outside"])["natural"]
    for a, b in DIRECT:
        for opp in (*OUTSIDE, "outside", "track6"):
            if (a, opp) in scores and (b, opp) in scores:
                data["comparisons"][f"{a}_minus_{b}_vs_{opp}"] = bootstrap(
                    scores[a, opp] - scores[b, opp])["natural"]
    data["complete"] = True


def main(smoke):
    os.environ["HALALI_CHANCE_MODE"] = "baseline"
    assert load_fast_mcts_lib().mcts_chance_mode() == 0
    cfg = configuration(smoke)
    path = ROOT / ("logs" if smoke else "experiments") / "track16_eval.json"
    data = dict(config=cfg, matches={}, outside={}, comparisons={}, complete=False)
    if not smoke and path.exists():
        data = json.loads(path.read_text())
        if data["config"] != cfg:
            raise ValueError("Incompatible tournament settings or checkpoints")
    device = torch.device("cuda")
    searches = {}

    def player(name):
        if name == "classical":
            return Classical(cfg)
        if name not in searches:
            model = load_model(ROOT / "checkpoints" / FILES[name], device)
            search = FastBatchedChanceMCTS(model, device)
            search.puct_evaluator = BucketedReplay(model, device, search.score_weight)
            searches[name] = search
        return Player(name, searches[name], cfg)

    def save():
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))
        tmp.replace(path)

    analyze(data)
    for a, b in PLAN:
        key = f"{a}_vs_{b}"
        if key in data["matches"]:
            continue
        print("Starting", key)
        left, right = player(a), player(b)
        start = time.monotonic()
        snapshots = {}
        summary, games = play_batched_duplicate_match(
            left, right, paired_boards=cfg["pairs"], seed_offset=cfg["seed"],
            max_plies_safety=SAFETY_LIMIT, scores_at_350=snapshots)
        if isinstance(right, Classical):
            right.pool.shutdown()
        match = record_match(summary, games, snapshots)
        match["seconds"] = round(time.monotonic() - start, 2)
        match["compute"] = {p.name:p.report(match["records"]) for p in (left, right)
                            if isinstance(p, Player)}
        data["matches"][key] = match
        analyze(data)
        save()
        print("Saved", key, match["estimates"]["overall"], "seconds", match["seconds"])
    assert data["complete"]
    save()
    print("Primary", data["comparisons"]["extended_minus_track6_vs_outside"]["overall"])
    print("Complete", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args().smoke)
