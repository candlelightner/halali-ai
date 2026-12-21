"""Continue Track 15 after the paired teacher gate and four initial self-play rounds."""
import argparse
import gc
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts.run_track8_matched import configuration, initialize, save_resume, atomic_write, digest, PARENT
from scripts.run_track11_score import verify
from scripts.train_track15 import ARCH, save_json, match_config, run_matches


def train(deadline):
    source = "checkpoints/track15_selfplay.pt"
    base = json.loads(Path("experiments/track15_selfplay.json").read_text())
    gate = json.loads(Path("experiments/track15_gate.json").read_text())
    match = gate["matches"]["student_vs_teacher"]
    assert gate["complete"] and match["estimates"]["natural"]["overall"]["score_ci95"][0] > .5
    assert gate["checkpoints"]["teacher"]["sha256"] == digest(PARENT)
    assert gate["checkpoints"]["student"]["sha256"] == digest("checkpoints/track15_distilled.pt")
    assert base["complete"] and len(base["history"]) == 4 and base["sha256"] == digest(source)
    cfg = configuration("full", False)
    cfg.update(num_iters=40, games_per_iter=192, train_steps_per_iter=160)
    cfg["params"].update(arch=ARCH, init_checkpoint=source, num_parallel_games=192,
                         full_sims=512, fast_sims=64, lr=1e-5, eta_min=5e-6,
                         league_fraction=0., replay_size=250000, seed=15_800_001)
    cfg["sources"][source] = digest(source)
    output = Path("checkpoints/track15_extended.pt")
    resume = Path("checkpoints/track15_extended_resume.pt")
    report = Path("experiments/track15_extended.json")
    random.seed(cfg["params"]["seed"])
    np.random.seed(cfg["params"]["seed"])
    torch.manual_seed(cfg["params"]["seed"])
    trainer, sched, history = initialize(cfg, resume)
    for it in range(len(history)+1, cfg["num_iters"]+1):
        if history:
            recent = [r["seconds"] for r in history[-3:]]
            expected = max(np.median(recent), recent[-1]*.90)
            if deadline-time.time() < expected + 185:
                break
        print("Starting P512 self-play", it, "remaining", int(deadline-time.time()))
        start = time.monotonic()
        stats = trainer.collect(15004+it, cfg["games_per_iter"])
        played = time.monotonic()-start
        lr = trainer.optimizer.param_groups[0]["lr"]
        losses = trainer.train_steps(cfg["train_steps_per_iter"])
        assert trainer.optimizer.state and all(np.isfinite(v) for v in losses.values())
        sched.step()
        row = dict(iteration=it, total_games=trainer.total_games, replay_len=len(trainer.replay),
                   lr=lr, play_seconds=round(played,1), seconds=round(time.monotonic()-start,1),
                   **stats, **losses)
        history.append(row)
        save_resume(resume, trainer, sched, cfg, history)
        atomic_write(output, lambda f: torch.save(dict(arch=ARCH, model_state_dict=trainer.model.state_dict()), f))
        obs = torch.from_numpy(np.stack([s.obs for s in list(trainer.replay.buf)[:8]])).float().cuda()
        verify(output, obs, trainer.model)
        save_json(report, dict(config=cfg, history=history, sha256=digest(output),
                              resume_sha256=digest(resume)))
        print("Stage saved", it, trainer.total_games, row["seconds"], losses["total_loss"])
    return output


def evaluate(output, deadline):
    # Choose the budget by available time only, before seeing any evaluation results.
    remaining = deadline-time.time()
    if remaining < 120:
        print("No time for a separate match")
        return
    sims = 256 if remaining >= 1100 else 128 if remaining >= 565 else 64 if remaining >= 260 else 32
    cfg = match_config(False)
    cfg.update(seed=15_900_001, networks=dict(extended="extended", teacher="teacher"))
    cfg["schedule"]["base"] = sims
    print("New paired evaluation", sims, "remaining", int(remaining))
    run_matches(cfg, Path("experiments/track15_extended_eval.json"), [("extended","teacher")], [],
                checkpoints=dict(extended=output.name, teacher=Path(PARENT).name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until", type=int, required=True, help="Unix timestamp for the end of the run")
    deadline = parser.parse_args().until
    os.chdir(ROOT)
    os.environ["HALALI_CHANCE_MODE"] = "baseline"
    if time.time()+900 >= deadline:
        raise ValueError("Insufficient time to start a new round")
    output = train(deadline)
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(output, deadline)
    print("Stage finished")
