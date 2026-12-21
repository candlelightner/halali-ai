"""Online Track 18. Grow a public replay window as each learner generates fresh games."""
import argparse
import gc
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
from halali.engine import SYM_ACT_MAP, SYM_OBS_MAP
from scripts.arena_track18 import play
from scripts.collect_track15 import BucketedReplay
from scripts.fresh_track18 import collect
from scripts.reanalyse_track18 import fingerprint
from scripts.schedule_track18 import dataset
from scripts.train_track18 import DEVICE, PARENT, atomic, digest, evaluate, load_model, loss, read, save

ARCH = "hybrid_attn_se_large_probabilities"


def iteration_seed(rep, iteration):
    return 20_000_001 + 100_000 * rep + 1_000 * iteration


def learner(rep, cfg, baseline, source, dest, reports):
    smoke = cfg["smoke"]
    stem = f"track18_online_{rep}"
    restart = dest / (stem + "_resume.pt")
    output = dest / (stem + ".pt")
    report = reports / (stem + ".json")
    torch.manual_seed(cfg["seed"] + rep)
    net = load_model(PARENT, DEVICE).requires_grad_(True)
    optim = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4, fused=True)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(optim, cfg["rounds"]*cfg["updates"], eta_min=5e-6)
    history = []
    if restart.exists():
        saved = torch.load(restart, map_location="cpu", weights_only=False)
        if saved["config"] != cfg or saved["rep"] != rep:
            raise ValueError("Incompatible learner")
        net.load_state_dict(saved["model_state_dict"])
        optim.load_state_dict(saved["optimizer"])
        lr.load_state_dict(saved["scheduler"])
        history = saved["history"]
        if lr.last_epoch != len(history) * cfg["updates"]:
            raise ValueError("Optimizer step mismatch")
        del saved
    # The only retained evaluation data here are tuning games. Arena boards are independent.
    initial, splits, coverage, excluded = dataset(source, baseline, smoke, return_excluded=True)
    original = np.concatenate([p["train"] for p in splits])
    tune = np.concatenate([p["tune"] for p in splits])
    replay = {k: v[original] for k, v in initial.items()}
    validation = {k: v[tune] for k, v in initial.items()}
    del initial
    tune = np.arange(len(tune))
    obs_map = torch.as_tensor(SYM_OBS_MAP, device=DEVICE, dtype=torch.long)
    act_map = torch.as_tensor(SYM_ACT_MAP, device=DEVICE, dtype=torch.long)
    search = None
    usage = np.zeros(len(original), np.int32)
    total_new = 0

    def publish():
        net.eval()
        if not output.exists() or digest(output) != history[-1]["model_sha256"]:
            atomic(output, lambda f: torch.save(dict(arch=ARCH, model_state_dict=net.state_dict()), f))
            if digest(output) != history[-1]["model_sha256"]:
                raise ValueError("Restored weights differ from history")
        other = load_model(output, DEVICE)
        with torch.no_grad():
            probe = validation["obs"][:8]
            for k, v in net(probe).items():
                torch.testing.assert_close(v, other(probe)[k])
        save(report, dict(config=cfg, rep=rep, initial=coverage, history=history,
                          sha256=digest(output), resume_sha256=digest(restart),
                          complete=len(history) == cfg["rounds"]))

    for it in range(cfg["rounds"]):
        start = time.monotonic()
        seed = iteration_seed(rep, it)
        # Generation k uses the model saved after generation k-1.
        parent = history[it-1]["model_sha256"] if it else cfg["parent"]
        params = dict(cfg["collection"], seed=seed, replicate=rep, generation=it, parent=parent)
        path = source / f"{stem}_{it}.npz"
        if it < len(history):
            if history[it]["archive"] != digest(path):
                raise ValueError("Modified archived generation")
        elif not path.exists():
            net.eval()
            if search is None:
                search = FastBatchedChanceMCTS(net, DEVICE, score_weight=.08)
                search.puct_evaluator = BucketedReplay(net, DEVICE, search.score_weight)
            else:
                search.puct_evaluator.refresh()
            print("Starting generation", rep, it, seed, flush=True)
            data, stats = collect(search, params)
            atomic(path, lambda f: np.savez_compressed(f, config=json.dumps(params),
                                                        stats=json.dumps(stats), **data))
            del data
        with np.load(path, allow_pickle=False) as archive:
            stats = json.loads(archive["stats"].item())
        checked, ids, rows = read(path, True, smoke, expected_parent=parent)
        if (checked != params or stats["games"] != cfg["games"]
                or not np.array_equal(np.unique(ids), np.arange(cfg["games"]))):
            raise ValueError("Invalid game batch")
        keep = np.array([fingerprint(row) not in excluded for row in rows["obs"].astype(np.float16)])
        if len(np.unique(ids[keep])) != cfg["games"]:
            raise ValueError("Missing games after exclusion")
        total_new += int(keep.sum())
        for k in replay:
            replay[k] = torch.cat((replay[k], torch.from_numpy(rows[k][keep]).cuda()))[-cfg["capacity"]:]
        del rows
        usage = np.r_[usage, np.zeros(keep.sum(), np.int32)][-cfg["capacity"]:]
        rng = np.random.default_rng(seed+500)
        batch = cfg["batch"]
        indices = rng.integers(len(usage), size=(cfg["updates"], batch))
        np.add.at(usage, indices.ravel(), 1)
        if it < len(history):
            if history[it]["window"] != len(usage):
                raise ValueError("Replay restoration failed")
            continue
        training_start = time.monotonic()
        net.train()
        sym = torch.as_tensor(rng.integers(8, size=indices.shape), device=DEVICE)
        for ix, transform in zip(torch.as_tensor(indices, device=DEVICE), sym):
            optim.zero_grad(set_to_none=True)
            objective = loss(net, "base", replay, ix, transform, obs_map, act_map)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
            optim.step()
            lr.step()
        metrics = evaluate(net, validation, tune)
        atomic(output, lambda f: torch.save(dict(arch=ARCH, model_state_dict=net.state_dict()), f))
        history.append(dict(generation=it, board_seed=seed, new_games=(it+1)*cfg["games"],
                            new_rows=total_new, window=len(usage), excluded=int((~keep).sum()),
                            draws=int(usage.sum()), unique_rows_drawn=int(np.count_nonzero(usage)),
                            mean_draws_per_row=float(usage.mean()), max_draws=int(usage.max()),
                            training_seconds=time.monotonic()-training_start, seconds=time.monotonic()-start,
                            collection=stats, archive=digest(path), model_sha256=digest(output), tune=metrics))
        atomic(restart, lambda f: torch.save(dict(config=cfg, rep=rep, history=history,
                                                model_state_dict=net.state_dict(), optimizer=optim.state_dict(),
                                                scheduler=lr.state_dict()), f))
        publish()
        print("Saved online", rep, it, history[-1]["new_games"], len(usage), metrics["brier"], flush=True)
    publish()


def run(smoke, arena, only):
    os.environ["HALALI_CHANCE_MODE"] = "baseline"
    if load_fast_mcts_lib().mcts_chance_mode() != 0:
        raise RuntimeError("Unexpected chance mode")
    source = ROOT / ("logs" if smoke else "data")
    dest = ROOT / ("logs" if smoke else "checkpoints")
    reports = ROOT / ("logs" if smoke else "experiments")
    training = reports / "track18_training.json"
    baseline = json.loads(training.read_text())
    collection = json.loads((reports / "track18_fresh.json").read_text())["config"]
    collection = {k: v for k, v in collection.items()
                  if k not in ("seed_prefix", "seed_stride", "replicas", "holdout")}
    if collection["parent"] != digest(PARENT) or collection["smoke"] != smoke:
        raise ValueError("Unexpected parent or collection settings")
    cfg = dict(version=1, smoke=smoke, parent=digest(PARENT), baseline=digest(training),
               seed=21_000_001, collection=collection, rounds=2 if smoke else 8,
               games=collection["games"], capacity=500000, batch=8 if smoke else 256,
               updates=3 if smoke else 128, lr=1e-5, replay="all three prior training splits plus each fresh generation")
    if not arena:
        for rep in range(3) if only is None else [only]:
            learner(rep, cfg, baseline, source, dest, reports)
            gc.collect()
            torch.cuda.empty_cache()
        return
    roster = {"parent": PARENT}
    specs = []
    for rep in range(3):
        name = f"online_{rep}"
        roster[name] = dest / f"track18_{name}.pt"
        result = json.loads((reports / f"track18_{name}.json").read_text())
        if not result["complete"] or result["config"] != cfg or digest(roster[name]) != result["sha256"]:
            raise ValueError("Unverified final model")
        specs.append(dict(a=name, b="parent", group="online_vs_parent", replicate=rep,
                          seed=(21_100_001 if smoke else 21_200_001)+10_000*rep,
                          pairs=2 if smoke else 128, sims=4 if smoke else 64))
    play(reports / "track18_online_games.json", roster, specs, smoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--arena", action="store_true")
    parser.add_argument("--rep", type=int, choices=range(3))
    args = parser.parse_args()
    run(args.smoke, args.arena, args.rep)
