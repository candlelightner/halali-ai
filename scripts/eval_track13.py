"""Track 13 duplicate-board evaluation. Resume one completed matchup at a time."""
import argparse
from collections import Counter, defaultdict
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
from eval.batched_arena import play_batched_duplicate_match
from scripts.eval_track8_matched import (
    BOOTSTRAPS, BOOTSTRAP_SEED, SAFETY_LIMIT, board_values, bootstrap, load_model, record_match,
)
from scripts.search_replay import SearchReplay


MATCHES = [
    ("adaptive", "parent"), ("target", "control"), ("target", "parent"),
    ("control", "parent"), ("combined", "parent"), ("combined", "target"),
]
NETWORK = dict(parent="parent", adaptive="parent", target="target", control="control", combined="target")
CHECKPOINTS = dict(parent="hybrid_large_a100_best.pt", target="track13_target.pt",
                   control="track13_control.pt")


def phase(hidden):
    return "opening" if hidden >= 30 else "middle" if hidden >= 10 else "late" if hidden else "revealed"


def budget(stage, bank, schedule):
    base = schedule["base"]
    if stage == "opening":
        return schedule["opening"]
    if stage == "middle":
        extra = schedule["middle"] - base
        return base + extra if bank >= schedule["reserve"] + extra else base
    return min(base + bank, schedule["late"])


def rates(counts):
    moves = counts["moves"]
    return dict(counts, sims_per_move=counts["sims"] / moves if moves else None,
                inputs_per_move=counts["inputs"] / moves if moves else None)


class Player:
    """One instance per match seat. Banks are indexed by duplicate game, never by board."""
    def __init__(self, name, search, cfg):
        self.name = name
        self.search = search
        self.adaptive = name in ("adaptive", "combined")
        self.schedule = cfg["schedule"]
        self.games = [Counter() for _ in range(2 * cfg["pairs"])]
        self.phases = defaultdict(Counter)
        self.by_budget = defaultdict(Counter)
        self.total = Counter()
        self.seconds = 0.

    def search_limits(self, states, stages, banks):
        base = self.schedule["base"]
        budgets = [budget(stage, bank, self.schedule) if self.adaptive else base
                   for stage, bank in zip(stages, banks)]
        return budgets, dict(tree_budgets=np.asarray(budgets) if self.adaptive else None)

    def select_game_batch(self, states, rng, game_ids):
        start = time.perf_counter()
        stages = [phase(state.face_down_count) for state in states]
        base = self.schedule["base"]
        banks = [base * self.games[g]["moves"] - self.games[g]["sims"] for g in game_ids]
        budgets, options = self.search_limits(states, stages, banks)
        if any(not 0 < sims <= base + bank for sims, bank in zip(budgets, banks)):
            raise RuntimeError("Search limit exceeds game credit")

        counters = np.empty(len(states), dtype=np.int64)
        policies, _ = self.search.search_puct_batch(
            states, max(budgets), rng, add_noise=False, input_counts=counters,
            **options,
        )
        actions = []
        for state, game, stage, sims, policy, inputs in zip(states, game_ids, stages, budgets, policies, counters):
            legal = state.get_legal_actions()
            actions.append(int(legal[np.argmax(policy[legal])]))
            if not 1 <= inputs <= sims + 1:
                raise RuntimeError("Bad neural input count")
            for stats in (self.total, self.phases[stage], self.games[game], self.by_budget[sims]):
                stats.update(moves=1, sims=sims, inputs=int(inputs))
        self.seconds += time.perf_counter() - start
        return actions

    def report(self, records):
        for account, row in zip(self.games, records):
            game = row["game"]
            side = 0 if self.name == game["blue_name"] else 1
            if account["moves"] != game["move_count_by_player"][side]:
                raise RuntimeError("Move count disagrees with arena")
            credit = self.schedule["base"] * account["moves"] - account["sims"]
            if credit < 0 or (not self.adaptive and credit):
                raise RuntimeError("Invalid final simulation balance")
            row.setdefault("compute", {})[self.name] = dict(rates(account), credit=credit)
        return dict(**rates(self.total), seconds=self.seconds,
                    by_phase={k: rates(v) for k, v in self.phases.items()},
                    by_budget={str(k): rates(v) for k, v in sorted(self.by_budget.items())})


def configuration(smoke):
    schedule = (dict(base=4, opening=2, middle=5, reserve=8, late=8) if smoke else
                dict(base=64, opening=32, middle=72, reserve=128, late=128))
    return dict(version=2, batching="per_tree", smoke=smoke, pairs=2 if smoke else 80,
               seed=13_399_001 if smoke else 13_300_001, schedule=schedule,
               max_plies_safety=SAFETY_LIMIT, chance_mode="baseline", networks=NETWORK,
               bootstrap=dict(unit="board", draws=BOOTSTRAPS, seed=BOOTSTRAP_SEED, method="percentile"),
               score="Win 1, draw 0.5, loss 0. Margin is own points minus opponent points.",
               phases="Opening 30+ hidden, middle 10-29, late 1-9, revealed 0. Late budget covers both final phases.",
               compute="All turns including forced moves. Neural inputs include roots and evaluated leaves. "
                       "Graph warmup and reference checks affect timing but are excluded from input counts.",
               timing="Wall seconds include cache setup on first use. Agents sharing weights reuse warmed graphs.")


def run(smoke, adaptive_only):
    plan = MATCHES[:1] if adaptive_only else MATCHES
    path = ROOT / ("logs/track13_eval_smoke.json" if smoke else "experiments/track13_eval.json")
    contrasts = (("target", "control"), ("combined", "target"), ("combined", "adaptive"))
    run_matches(configuration(smoke), path, plan, None if adaptive_only else contrasts)


def run_matches(cfg, path, plan, contrasts, player_type=Player, *,
                checkpoints=CHECKPOINTS, loader=load_model):
    os.environ["HALALI_CHANCE_MODE"] = "baseline"
    smoke = cfg["smoke"]
    networks = cfg["networks"]
    path.parent.mkdir(exist_ok=True)
    data = dict(config=cfg, checkpoints={}, matches={}, comparisons={}, complete=False)
    if path.exists() and not smoke:
        data = json.loads(path.read_text())
        if data["config"] != cfg:
            raise ValueError(f"Incompatible evaluation configuration in {path}")

    def save():
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
        tmp.replace(path)

    paths = {}
    for net in sorted({networks[name] for match in plan for name in match}):
        p = ROOT / "checkpoints" / checkpoints[net]
        if smoke and not p.is_file() and checkpoints is CHECKPOINTS:
            p = p.with_name(CHECKPOINTS["parent"])
        fingerprint = dict(file=p.name, sha256=sha256(p.read_bytes()).hexdigest())
        if data["checkpoints"].setdefault(net, fingerprint) != fingerprint:
            raise ValueError(f"Checkpoint changed for {net}")
        paths[net] = p

    device = torch.device("cuda")
    if load_fast_mcts_lib().mcts_chance_mode() != 0:
        raise RuntimeError("Expected baseline chance search")
    searches = {}

    def player(name):
        p = paths[networks[name]]
        if p not in searches:
            model = loader(p, device)
            search = FastBatchedChanceMCTS(model, device)
            search.puct_evaluator = SearchReplay(model, device, search.score_weight)
            searches[p] = search
        return player_type(name, searches[p], cfg)

    scores = {}
    for a, b in plan:
        key = f"{a}_vs_{b}"
        if key not in data["matches"]:
            print("Starting", key, flush=True)
            left, right = player(a), player(b)
            start = time.perf_counter()
            snapshots = {}
            summary, games = play_batched_duplicate_match(
                left, right, paired_boards=cfg["pairs"], seed_offset=cfg["seed"],
                max_plies_safety=SAFETY_LIMIT, scores_at_350=snapshots,
            )
            elapsed = time.perf_counter() - start
            match = record_match(summary, games, snapshots)
            match["seconds"] = elapsed
            match["compute"] = {p.name: p.report(match["records"]) for p in (left, right)}
            data["matches"][key] = match
        match = data["matches"][key]
        values = board_values(match, a, b, cfg["seed"], cfg["pairs"])
        if not np.isclose(values[:, :, 0, 0].mean(), match["summary"]["a_win_rate"]):
            raise ValueError(f"Score disagrees with arena for {key}")
        scores[a, b] = values
        match["estimates"] = bootstrap(values)
        save()
        print(key, match["estimates"]["natural"]["overall"], "seconds", round(match["seconds"], 2),
              {k: round(v["sims_per_move"], 2) for k, v in match["compute"].items()}, flush=True)

    if contrasts is not None:
        for a, b in contrasts:
            delta = scores[a, "parent"] - scores[b, "parent"]
            data["comparisons"][f"{a}_minus_{b}_vs_parent"] = bootstrap(delta)
        data["complete"] = True
    save()
    print("Saved", path, "complete", data["complete"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Two paired boards at P4, fall back to parent for missing models")
    parser.add_argument("--adaptive-only", action="store_true", help="Run the parent checkpoint matchup before training")
    args = parser.parse_args()
    run(args.smoke, args.adaptive_only)
