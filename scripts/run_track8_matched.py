"""Matched Track 6 continuations. Re-run the same command to resume an interrupted arm.

python scripts/run_track8_matched.py --arm capped
python scripts/run_track8_matched.py --arm full
python scripts/run_track8_matched.py --arm full --smoke
"""

import argparse
from contextlib import contextmanager
from dataclasses import fields
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from agents.fast_neural_mcts import FastBatchedChanceMCTS, load_fast_mcts_lib
from scripts.search_replay import SearchReplay
from training.az_trainer import ReplaySample
from training.pfsp_az_trainer import PFSPAlphaZeroTrainer


PARENT = "checkpoints/hybrid_large_a100_best.pt"
RIVAL = "checkpoints/pfsp_league_s5a_best.pt"
SEED = 80803
CAP = 320
GUARD = 10_000
LEAGUE_FIELDS = ("games_as_blue", "games_as_brown", "learner_wr_as_blue", "learner_wr_as_brown")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configuration(arm, smoke):
    opp_sims = 1 if smoke else 96
    params = dict(
        arch="hybrid_attn_se_large", algorithm="puct", device="cuda",
        num_parallel_games=384, full_sims=200, fast_sims=48, full_search_prob=0.45,
        c_puct=1.5, lr=4e-5, eta_min=1e-5, weight_decay=1e-4, batch_size=512,
        replay_size=450_000, seed=SEED, init_checkpoint=PARENT,
        temp_drop_ply=12, temp_early=0.60, temp_late=0.10, dirichlet_eps=0.14,
        value_blend=0.25, fate_loss_weight=0.25, policy_prune_eps=0.015,
        draw_contempt=0.25, league_fraction=0.45, league_blue_fraction=0.50,
        league_specs=[["Track6", PARENT, opp_sims], ["PFSP-5A", RIVAL, opp_sims]],
        rand_open_prob=0.15, snapshot_every=0,
    )
    if smoke:
        params.update(num_parallel_games=4, full_sims=2, fast_sims=1, batch_size=16)
    return dict(
        version=1, arm=arm, smoke=smoke, chance_mode="baseline", params=params,
        sources={path: digest(path) for path in (PARENT, RIVAL)},
        num_iters=2 if smoke else 6, games_per_iter=4 if smoke else 384,
        train_steps_per_iter=3 if smoke else 240, ply_cap=CAP if arm == "capped" else None,
        safety_guard=GUARD,
    )


class MatchedLeague(PFSPAlphaZeroTrainer):
    def __init__(self, config):
        super().__init__(**config["params"])
        if len(self.league) != 2 or not isinstance(self.searcher, FastBatchedChanceMCTS):
            raise RuntimeError("Both frozen opponents and the C++ search backend are required")
        self.capped = config["arm"] == "capped"

    def _new_game(self, seed):
        env = super()._new_game(seed)
        self.boards[self.source].append(seed)
        self.seeds[env] = seed
        return env

    def _finish_game(self, env):
        ply = env.ply_count
        if ply >= GUARD:
            raise AssertionError(f"Reached the {GUARD}-ply guard on board {self.seeds[env]}")
        if ply == CAP and not env.done:
            blue, brown = env.scores
            self.live[env] = dict(source=self.source, board_seed=self.seeds[env],
                                  scores_at_320=[blue, brown], winner_at_320=(blue > brown) - (blue < brown))
        if not env.done and not (self.capped and ply == CAP):
            return False
        if env in self.live:
            self.live[env].update(plies=ply, final_scores=env.scores, final_winner=env.winner)
        return True

    def _generate_league_games(self, num_games):
        # A long self-play tail must never move the next set of starting boards.
        self.source = "league"
        self.rng = np.random.default_rng(self.streams["league"])
        # 173 league games per iteration. Give each side 519 in total and
        # alternate the extra seat across the three meetings with each rival.
        return super()._generate_league_games(
            num_games, opponent_index=(self.iteration - 1) % 2, extra_blue=self.iteration % 4 in (2, 3)
        )

    @contextmanager
    def frozen_search(self):
        # Search reads separate frozen weights. Refresh once after each optimizer phase.
        rival = self.league[(self.iteration - 1) % 2]
        self.model.eval()
        if not hasattr(self, "learner_replay"):
            self.learner_replay = SearchReplay(self.model, self.device, self.searcher.score_weight)
        else:
            self.learner_replay.refresh()
        if not hasattr(rival.searcher, "puct_evaluator"):
            rival.searcher.puct_evaluator = SearchReplay(rival.model, self.device, rival.searcher.score_weight)
        self.searcher.puct_evaluator = self.learner_replay
        try:
            yield
        finally:
            self.searcher.puct_evaluator = None

    def collect(self, iteration, num_games):
        self.iteration = iteration
        self.streams = {key: SEED + 10 * iteration + offset
                        for offset, key in enumerate(("selfplay", "league", "training"))}
        self.seeds, self.live = {}, {}
        self.boards = {"selfplay": [], "league": []}
        self.source = "selfplay"
        self.rng = np.random.default_rng(self.streams["selfplay"])
        with self.frozen_search():
            samples, stats = self.generate_self_play_games(num_games)
        if len(self.seeds) != num_games or len(self.boards["selfplay"]) > self.num_parallel_games:
            raise AssertionError("Matched boards require one self-play batch and one league batch")
        records = list(self.live.values())
        stopped = sum(r["final_winner"] is None for r in records)
        if stopped != (len(records) if self.capped else 0):
            raise AssertionError("Unexpected unfinished games")
        stats.update(
            streams=self.streams, board_seeds=self.boards,
            board_seed_sha256=hashlib.sha256(json.dumps(self.boards, sort_keys=True).encode()).hexdigest(),
            live_at_320=len(records), ply_cap_games=stopped, cap_records=records,
            changed_after_320=None if self.capped else sum(
                r["winner_at_320"] != r["final_winner"] for r in records),
            blue_policy_samples=sum(1 for s in samples if s.train_policy and s.obs[17, 0, 0]),
            brown_policy_samples=sum(1 for s in samples if s.train_policy and not s.obs[17, 0, 0]),
        )
        self.replay.extend(samples)
        self.rng = np.random.default_rng(self.streams["training"])
        return stats


def pack_replay(replay):
    # Preserve insertion order, native array dtypes and full Python float precision.
    # The distillation exporter limits sample count and rounds scalar labels.
    stream = io.BytesIO()
    np.savez_compressed(stream, **{
        f.name: np.asarray([getattr(s, f.name) for s in replay.buf]) for f in fields(ReplaySample)
    })
    return stream.getvalue()


def restore_replay(replay, payload):
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        columns = [archive[f.name] for f in fields(ReplaySample)]
    if len({len(c) for c in columns}) != 1 or len(columns[0]) > replay.buf.maxlen:
        raise ValueError("Invalid replay lengths")
    for obs, mask, policy, wdl, score, root, fate, train in zip(*columns):
        replay.buf.append(ReplaySample(obs, mask, policy, int(wdl), float(score), float(root), fate, bool(train)))


def atomic_write(path, write):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def save_resume(path, trainer, scheduler, config, history):
    state = dict(
        config=config, iter=len(history), history=history, total_games=trainer.total_games,
        total_samples=trainer.total_samples, model_state_dict=trainer.model.state_dict(),
        optimizer=trainer.optimizer.state_dict(), scheduler=scheduler.state_dict(),
        scaler=trainer.scaler.state_dict(), replay_npz=pack_replay(trainer.replay),
        league={m.name: {k: getattr(m, k) for k in LEAGUE_FIELDS} for m in trainer.league},
        generator=trainer.rng.bit_generator.state, numpy_rng=np.random.get_state(),
        python_rng=random.getstate(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
    )
    # Protocol 4 stores the compressed byte string directly.
    atomic_write(path, lambda f: torch.save(state, f, pickle_protocol=4))


def initialize(config, resume):
    trainer = MatchedLeague(config)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        trainer.optimizer, T_max=config["num_iters"], eta_min=trainer.eta_min)
    if not resume.exists():
        return trainer, scheduler, []
    saved = torch.load(resume, map_location="cpu", weights_only=False)
    history = saved["history"]
    if (saved["config"] != config or not 1 <= len(history) <= config["num_iters"]
            or saved["iter"] != len(history) or saved["total_games"] != len(history) * config["games_per_iter"]):
        raise ValueError("Incompatible continuation, arm or source checkpoint")
    trainer.model.load_state_dict(saved["model_state_dict"])
    trainer.optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    trainer.scaler.load_state_dict(saved["scaler"])
    trainer.total_games, trainer.total_samples = saved["total_games"], saved["total_samples"]
    for member in trainer.league:
        for key in LEAGUE_FIELDS:
            setattr(member, key, saved["league"][member.name][key])
    restore_replay(trainer.replay, saved["replay_npz"])
    if len(trainer.replay) != history[-1]["replay_len"] or scheduler.last_epoch != len(history):
        raise ValueError("Checkpoint iteration mismatch")
    trainer.rng.bit_generator.state = saved["generator"]
    np.random.set_state(saved["numpy_rng"])
    random.setstate(saved["python_rng"])
    torch.set_rng_state(saved["torch_rng"])
    torch.cuda.set_rng_state(saved["cuda_rng"])
    print(f"Restored iteration {len(history)}, replay={len(trainer.replay)}", flush=True)
    return trainer, scheduler, history


def run(config, output):
    name = "track8_" + config["arm"]
    resume = output / "checkpoints" / f"{name}_resume.pt"
    child = output / "checkpoints" / f"{name}.pt"
    report = output / "experiments" / f"{name}.json"
    for folder in (child.parent, report.parent):
        folder.mkdir(parents=True, exist_ok=True)
    if not resume.exists() and (report.exists() or child.exists()):
        raise FileExistsError("Existing output without its matching resume checkpoint")
    trainer, scheduler, history = initialize(config, resume)

    def publish():
        complete = len(history) == config["num_iters"]
        data = dict(**config, run_name=name, arch=trainer.arch, algorithm="pfsp_puct",
                    total_games=trainer.total_games, total_samples=trainer.total_samples,
                    history=history, complete=complete, checkpoint=str(child.relative_to(output)),
                    resume_bytes=resume.stat().st_size)
        if complete:
            light = dict(arch=trainer.arch, algorithm="pfsp_puct", run_name=name,
                         iter=len(history), model_state_dict=trainer.model.state_dict(),
                         total_games=trainer.total_games)
            atomic_write(child, lambda f: torch.save(light, f))
            data["candidate_sha256"] = digest(child)
        payload = json.dumps(data, indent=2, allow_nan=False).encode()
        atomic_write(report, lambda f: f.write(payload))

    if history:
        # An interruption may have landed between publishing the resume file and JSON.
        publish()
    for it in range(len(history) + 1, config["num_iters"] + 1):
        start = time.monotonic()
        print(f"[{name}] starting {it}/{config['num_iters']}", flush=True)
        stats = trainer.collect(it, config["games_per_iter"])
        after_play = time.monotonic()
        lr = trainer.optimizer.param_groups[0]["lr"]
        losses = trainer.train_steps(config["train_steps_per_iter"])
        if not trainer.optimizer.state or not all(np.isfinite(v) for v in losses.values()):
            raise RuntimeError("Training failed to update or produced non-finite losses")
        scheduler.step()
        row = dict(iter=it, total_games=trainer.total_games, replay_len=len(trainer.replay),
                   sp_sec=round(after_play - start, 1), tr_sec=round(time.monotonic() - after_play, 1),
                   lr=lr, **stats, **losses)
        history.append(row)
        save_resume(resume, trainer, scheduler, config, history)
        publish()
        print(f"[{name} {it}/{config['num_iters']}] games={trainer.total_games} "
              f"opponent={row['lg_opp']} blue={row['lg_blue_n']} brown={row['lg_brown_n']} "
              f"live320={row['live_at_320']} capped={row['ply_cap_games']} changed={row['changed_after_320']} "
              f"loss={losses['total_loss']:.4f} seconds={time.monotonic()-start:.1f} "
              f"resume={resume.stat().st_size / 1e6:.1f}MB", flush=True)
        if config["smoke"] and it == 1:
            old = trainer
            trainer, scheduler, history = initialize(config, resume)
            for component in ("model", "optimizer", "scaler"):
                torch.testing.assert_close(getattr(old, component).state_dict(),
                                           getattr(trainer, component).state_dict(), rtol=0, atol=0)
            if pack_replay(old.replay) != pack_replay(trainer.replay):
                raise AssertionError("Replay changed on restart")
            del old
            print("Smoke restart verified", flush=True)
    print(f"Complete: {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("capped", "full"), required=True)
    parser.add_argument("--smoke", action="store_true", help="Run two small iterations with a real restart in /tmp")
    args = parser.parse_args()
    os.chdir(ROOT)
    if not torch.cuda.is_available():
        raise RuntimeError("Track 8 requires the Colab GPU")
    os.environ["HALALI_CHANCE_MODE"] = "baseline"
    if load_fast_mcts_lib().mcts_chance_mode() != 0:
        raise RuntimeError("Baseline search required")
    random.seed(SEED)
    np.random.seed(SEED)
    output = Path(tempfile.mkdtemp(prefix="track8_", dir="/tmp")) if args.smoke else ROOT
    run(configuration(args.arm, args.smoke), output)


if __name__ == "__main__":
    main()
