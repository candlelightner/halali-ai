"""Fixed-budget, duplicate-board matches for Track 18.

play(path, roster, specs, smoke=False) resumes and returns the saved dictionary.
Roster maps names to checkpoint paths. Reserve 'd4' for the CPU player. Each
spec is dict(a=..., b=..., seed=..., pairs=..., sims=..., group=..., replicate=...).
Smoke uses depth 1 for d4. Board counts and neural budgets always come from specs.
compare(data, group) estimates A's performance. Supply a second group to subtract
its performance on identical opponents, boards, colors, budgets and replicates.
"""
from collections import defaultdict
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from agents.fast_neural_mcts import FastBatchedChanceMCTS, load_fast_mcts_lib
from eval.batched_arena import play_batched_duplicate_match
from scripts.collect_track15 import BucketedReplay
from scripts.eval_track8_matched import (
    BOOTSTRAPS, BOOTSTRAP_SEED, SAFETY_LIMIT, board_values, load_model, record_match,
)
from scripts.eval_track13 import Player
from scripts.eval_track16 import Classical
from scripts.run_track9_distill import atomic, digest


def _key(spec):
    return tuple(spec[k] for k in ("replicate", "seed", "pairs", "sims", "b"))


def _validate_plan(specs):
    if not specs:
        raise ValueError("Empty match plan")
    keys = set()
    seen = defaultdict(dict)
    for s in specs:
        if not all(isinstance(s[k], str) and s[k] for k in ("a", "b", "group")) or s["a"] == s["b"]:
            raise ValueError(f"Invalid competitors or group in {s}")
        if (any(type(s[k]) is not int for k in ("seed", "pairs", "sims", "replicate"))
                or s["pairs"] < 1 or s["sims"] < 1 or s["seed"] < 0):
            raise ValueError(f"Invalid match parameters in {s}")
        key = s["group"], _key(s)
        if key in keys:
            raise ValueError(f"Ambiguous duplicate group match {key}")
        keys.add(key)
        for board in range(s["seed"], s["seed"] + s["pairs"]):
            if seen[s["group"]].setdefault(board, s["replicate"]) != s["replicate"]:
                raise ValueError(f"Overlapping board seeds across replicates in {s['group']}")


def _values(row):
    """Validate compact data, including color alignment, before reuse."""
    s, summary = row["spec"], row["summary"]
    values = np.asarray(row["scores"], dtype=np.float64)
    if (values.shape != (s["pairs"], 4) or not np.isfinite(values).all()
            or not np.isin(values[:, :2], (0., .5, 1.)).all()
            or (summary["agent_a"], summary["agent_b"]) != (s["a"], s["b"])
            or summary["games_played"] != 2 * s["pairs"]
            or not np.isclose(values[:, :2].mean(), summary["a_win_rate"])
            or not np.isclose(values[:, 2:].mean(), summary["a_mean_score_diff"])):
        raise ValueError(f"Invalid board results for {s}")
    for i, side in enumerate(("blue", "brown")):
        for score, outcome in ((1., "wins"), (.5, "draws"), (0., "losses")):
            if np.count_nonzero(values[:, i] == score) != summary[f"a_{side}_{outcome}"]:
                raise ValueError(f"Invalid color scores for {s}")
        if not np.isclose(values[:, i + 2].mean(), summary[f"a_{side}_score_diff"]):
            raise ValueError(f"Invalid color margins for {s}")
    for name in (s["a"], s["b"]):
        stats = row["compute"][name]
        if name != "d4" and stats["sims"] != stats["moves"] * s["sims"]:
            raise ValueError(f"Unequal budget for {name}")
    return values


def _intervals(point, samples):
    result = {}
    for side, cols in (("overall", [0, 1]), ("blue", [0]), ("brown", [1])):
        out = {}
        for label, offset in (("score", 0), ("margin", 2)):
            ix = np.asarray(cols) + offset
            out[label] = float(point[ix].mean())
            out[label + "_ci95"] = np.quantile(samples[:, ix].mean(axis=1), [.025, .975]).tolist()
        result[side] = out
    return result


def compare(data, first_group, second_group=None):
    """Pointwise board-bootstrap intervals conditional on the observed fits.

    Average shared opponents within board, boards within fit, then fits equally.
    Use separate random draws across fits. The two colors always travel together.
    """
    def extract(group):
        plan = [s for s in data["config"]["specs"] if s["group"] == group]
        rows = [r for r in data["matches"] if r["spec"]["group"] == group]
        if not plan or [r["spec"] for r in rows] != plan:
            raise ValueError(f"Unknown or incomplete group {group}")
        return {_key(r["spec"]): _values(r) for r in rows}

    values = extract(first_group)
    if second_group is not None:
        baseline = extract(second_group)
        if values.keys() != baseline.keys():
            raise ValueError("Contrasts require matched replicates, board blocks, budgets and opponents")
        values = {k: v - baseline[k] for k, v in values.items()}

    boards = defaultdict(lambda: defaultdict(list))
    seeds = defaultdict(set)
    for (rep, seed, pairs, _, _), v in values.items():
        seeds[rep].add(seed)
        for i in range(pairs):
            boards[rep][seed + i].append(v[i])

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    fits = []
    aggregate = np.zeros((BOOTSTRAPS, 4))
    point = np.zeros(4)
    for rep, block in sorted(boards.items()):
        x = np.stack([np.mean(block[b], axis=0) for b in sorted(block)])
        n = len(x)
        draws = np.empty_like(aggregate)
        for start in range(0, BOOTSTRAPS, 500):
            chunk = draws[start:start + 500]
            weights = rng.multinomial(n, np.full(n, 1/n), size=len(chunk))
            chunk[:] = weights @ x / n
        center = x.mean(axis=0)
        fits.append(dict(replicate=rep, seeds=sorted(seeds[rep]), pairs=n,
                         **_intervals(center, draws)))
        aggregate += draws / len(boards)
        point += center / len(boards)
    return dict(replicates=fits, pairs=sum(r["pairs"] for r in fits),
                **_intervals(point, aggregate))


def _match(spec, depth, searches):
    a, b = spec["a"], spec["b"]
    cfg = dict(seed=spec["seed"], pairs=spec["pairs"], classical_depth=depth,
               schedule=dict(base=spec["sims"]))
    players = []
    snapshots = {}
    try:
        for name in (a, b):
            if name == "d4":
                player = Classical(cfg)
                player.name = name
            else:
                player = Player(name, searches[name], cfg)
                # Track 13 inferred the budget strategy from the display name.
                player.adaptive = False
            players.append(player)
        start = time.monotonic()
        summary, games = play_batched_duplicate_match(
            *players, paired_boards=spec["pairs"], seed_offset=spec["seed"],
            max_plies_safety=SAFETY_LIMIT, scores_at_350=snapshots,
        )
        seconds = time.monotonic() - start
    finally:
        for player in players:
            if isinstance(player, Classical):
                player.pool.shutdown()

    full = record_match(summary, games, snapshots)
    values = board_values(full, a, b, spec["seed"], spec["pairs"])[:, :, 0, :]
    compute = {}
    for player in players:
        if isinstance(player, Classical):
            sides = [int(g.blue_name != player.name) for g in games]
            compute[player.name] = dict(
                depth=depth, moves=sum(g.move_count_by_player[i] for g, i in zip(games, sides)),
                seconds=sum(g.think_time_sec_by_player[i] for g, i in zip(games, sides)),
            )
        else:
            report = player.report(full["records"])
            compute[player.name] = {k: report[k] for k in
                                    ("moves", "sims", "inputs", "sims_per_move", "inputs_per_move", "seconds")}
    if sum(c["moves"] for c in compute.values()) != sum(g.plies for g in games):
        raise ValueError(f"Match move count mismatch for {spec}")
    compact = dict(spec=spec, seconds=round(seconds, 3), compute=compute,
                   summary={k: v for k, v in full["summary"].items() if k != "telemetry"},
                   scores=np.concatenate((values[:, :, 0], values[:, :, 1]), axis=1).tolist())
    _values(compact)
    return compact


def play(path, roster, specs, smoke=False):
    """Run or resume an ordered plan, atomically checkpointing every completed match."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    specs = json.loads(json.dumps(specs, allow_nan=False))
    _validate_plan(specs)
    names = {s[k] for s in specs for k in ("a", "b")} - {"d4"}
    paths = {name: Path(roster[name]) for name in sorted(names)}
    cfg = dict(version=1, smoke=smoke, classical_depth=1 if smoke else 4,
               classical_ties="salt 16003, board seed, classical side, ply",
               specs=specs, checkpoints={k: dict(file=p.name, sha256=digest(p)) for k, p in paths.items()},
               chance_mode="baseline", safety_limit=SAFETY_LIMIT,
               scores="A as blue, A as brown, A blue margin, A brown margin. Natural endings, draws 0.5.",
               inputs="Root and leaf rows excluding padding and graph setup",
               bootstrap=dict(seed=BOOTSTRAP_SEED, draws=BOOTSTRAPS, method="percentile",
                              coverage="Pointwise 95% conditional on fitted checkpoints",
                              unit="Whole boards within each replicate, equal weight to replicates"))
    data = dict(config=cfg, matches=[], groups={}, complete=False)
    if path.exists():
        data = json.loads(path.read_text())
        if cfg != data["config"] or [r["spec"] for r in data["matches"]] != specs[:len(data["matches"])]:
            raise ValueError(f"Incompatible match plan, checkpoints or result order in {path}")
        for row in data["matches"]:
            _values(row)

    def save():
        atomic(path, lambda f: f.write(json.dumps(data, allow_nan=False, separators=(",", ":")).encode()))

    os.environ["HALALI_CHANCE_MODE"] = "baseline"
    searches = {}
    device = torch.device("cuda")
    for spec in specs[len(data["matches"]):]:
        if load_fast_mcts_lib().mcts_chance_mode() != 0:
            raise RuntimeError("Expected baseline chance search")
        # Cache only the two active networks. Player counters reset every match.
        current = (spec["a"], spec["b"])
        for name in list(searches):
            if name not in current:
                del searches[name]
        for name in current:
            if name != "d4" and name not in searches:
                model = load_model(paths[name], device)
                searches[name] = FastBatchedChanceMCTS(model, device)
                searches[name].puct_evaluator = BucketedReplay(model, device, searches[name].score_weight)
        row = _match(spec, cfg["classical_depth"], searches)
        data["matches"].append(row)
        save()
        print("Saved match", len(data["matches"]), spec, row["summary"]["a_win_rate"],
              row["seconds"], flush=True)

    data["groups"] = {group: compare(data, group) for group in dict.fromkeys(s["group"] for s in specs)}
    data["complete"] = True
    save()
    return data
