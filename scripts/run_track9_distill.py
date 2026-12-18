"""Distill frozen Track 6 PUCT-512 visits into its policy head for PUCT-64 play.

Run python scripts/run_track9_distill.py again after interruption. Back up
data/track9_distill.npz after collection and each teacher shard, then
checkpoints/track9_distill_resume.pt after each epoch. The selected model is
checkpoints/track9_distill.pt and the report is experiments/track9_distill.json.
Use --smoke for a short isolated run with both restart paths exercised.
"""

import argparse
import copy
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from agents.fast_neural_mcts import FastBatchedChanceMCTS, load_fast_mcts_lib
from halali.constants import ACTION_SPACE_SIZE
from halali.engine import transform_obs_batch, transform_policy_batch
from halali.fast_engine import CHalaliState, FastHalaliEngine
from models.networks import build_model
from scripts.search_replay import SearchReplay


PARENT = ROOT / "checkpoints/hybrid_large_a100_best.pt"
STATE_BYTES = ctypes.sizeof(CHalaliState)
DEVICE = torch.device("cuda")
NAME = "track9_distill"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, write):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def configuration(smoke):
    return dict(
        version=1, seed=90903, smoke=smoke, parent=PARENT.name, parent_sha256=digest(PARENT),
        chance_mode="baseline", games=8 if smoke else 400, validation_games=2 if smoke else 40,
        position_cap=4 if smoke else 100, collect_plies=12 if smoke else 350,
        selfplay_sims=64, teacher_sims=512, teacher_batch=16 if smoke else 400,
        batches_per_shard=1 if smoke else 4, epochs=2 if smoke else 10,
        batch_size=8 if smoke else 256, lr=3e-4, trainable="heads.policy_head",
        selection="minimum held-out PUCT-512 policy cross-entropy, including epoch zero",
    )


def collect(search, cfg):
    """Uniform reservoir over non-forced decisions in each game, independent of play RNG."""
    rng = np.random.default_rng(cfg["seed"])
    sample_rng = np.random.default_rng(cfg["seed"] + 1)
    games = [FastHalaliEngine(seed=int(rng.integers(2**62))) for _ in range(cfg["games"])]
    reservoirs = [[] for _ in games]
    seen = [0] * len(games)
    active = list(range(len(games)))
    for ply in range(cfg["collect_plies"]):
        if not active:
            break
        public = [games[i].to_belief_state() for i in active]
        policies, _ = search.search_puct_batch(public, cfg["selfplay_sims"], rng, add_noise=True)
        for i, state, policy in zip(active, public, policies):
            legal = state.get_legal_actions()
            # Skip common opening prefixes and forced actions. Only the simulator
            # sees the hidden board. No winner or artificial cutoff label is used.
            if ply >= 6 and len(legal) > 1:
                seen[i] += 1
                k = seen[i] - 1 if seen[i] <= cfg["position_cap"] else int(sample_rng.integers(seen[i]))
                if k < cfg["position_cap"]:
                    if not state.belief_mode or state.hidden_board.any():
                        raise AssertionError("Private state in collection")
                    row = np.frombuffer(bytes(state._state), dtype=np.uint8)
                    if k == len(reservoirs[i]):
                        reservoirs[i].append(row)
                    else:
                        reservoirs[i][k] = row
            temp = 0.75 if ply < 16 else 0.20
            weights = policy[legal].astype(np.float64) ** (1 / temp)
            games[i].step(int(rng.choice(legal, p=weights / weights.sum())))
        active = [i for i in active if not games[i].done]
        if (ply + 1) % 50 == 0:
            print(f"Self-play ply {ply + 1}, active games {len(active)}", flush=True)

    ids = np.repeat(np.arange(len(games), dtype=np.int32), [len(r) for r in reservoirs])
    states = np.stack([s for r in reservoirs for s in r])
    order = sample_rng.permutation(len(ids))
    return ids[order], states[order]


def restore_state(row):
    if row.shape != (STATE_BYTES,) or row.dtype != np.uint8 or not row.flags.c_contiguous:
        raise ValueError("Incompatible engine state")
    env = FastHalaliEngine(belief_mode=True)
    ctypes.memmove(env._ptr, row.ctypes.data, STATE_BYTES)
    if not env.belief_mode or env.hidden_board.any() or env.done:
        raise ValueError("Expected a live public belief state")
    return env


def reanalyse(parent, cfg, archive, report, pause):
    start = time.monotonic()
    search = FastBatchedChanceMCTS(parent, DEVICE, dirichlet_eps=0.14)
    search.puct_evaluator = SearchReplay(parent, DEVICE, search.score_weight)
    if archive.exists():
        with np.load(archive, allow_pickle=False) as data:
            if json.loads(data["config"].item()) != cfg:
                raise ValueError("Archive source or settings changed")
            states, ids, counts = data["states"], data["game_ids"], data["counts"]
        if (len(ids) != len(states) or len(counts) > len(ids) or counts.dtype != np.uint16
                or counts.shape != (len(counts), ACTION_SPACE_SIZE)
                or not np.all(counts.sum(axis=1) == cfg["teacher_sims"])):
            raise ValueError("Inconsistent archive dimensions or teacher visits")
        print(f"Restored {len(counts)}/{len(ids)} teacher labels", flush=True)
    else:
        ids, states = collect(search, cfg)
        counts = np.empty((0, ACTION_SPACE_SIZE), dtype=np.uint16)

    def save():
        # A single atomic archive binds the exact shuffled state order to the
        # completed prefix of visit counts. A partial write cannot move the cursor.
        atomic(archive, lambda f: np.savez_compressed(
            f, config=json.dumps(cfg), game_ids=ids, states=states, counts=counts))
        report(positions=len(ids), labelled=len(counts))
        print(f"Teacher {len(counts)}/{len(ids)}, elapsed {time.monotonic()-start:.1f}s", flush=True)

    if not archive.exists():
        save()
    batch = cfg["teacher_batch"]
    shard = batch * cfg["batches_per_shard"]
    for first in range(len(counts), len(states), shard):
        end = min(first + shard, len(states))
        parts = []
        for offset in range(first, end, batch):
            public = [restore_state(row) for row in states[offset:min(offset + batch, end)]]
            rng = np.random.default_rng(cfg["seed"] + 2 + offset)
            policy, _ = search.search_puct_batch(public, cfg["teacher_sims"], rng, add_noise=False)
            visits = np.rint(np.stack(policy) * cfg["teacher_sims"]).astype(np.uint16)
            if not np.all(visits.sum(axis=1) == cfg["teacher_sims"]):
                raise AssertionError("Teacher visit count mismatch")
            parts.append(visits)
        counts = np.concatenate([counts, *parts])
        save()
        if pause:
            return None

    public = [restore_state(row) for row in states]
    obs = np.stack([s.encode_obs() for s in public])
    mask = np.stack([s.get_legal_mask() for s in public])
    if np.any(counts[~mask]) or not np.array_equal(np.unique(ids), np.arange(cfg["games"])):
        raise ValueError("Illegal targets or missing games")
    # Split by game before augmentation. Each game has a distinct randomly
    # generated board, so held-out positions share no trajectory with training.
    valid = np.flatnonzero(ids < cfg["validation_games"])
    train = np.flatnonzero(ids >= cfg["validation_games"])
    return obs, mask, counts.astype(np.float32) / cfg["teacher_sims"], train, valid


def minibatches(data, indices, batch_size, rng=None):
    obs, masks, targets = data[:3]
    if rng is not None:
        indices = rng.permutation(indices)
    for start in range(0, len(indices), batch_size):
        ix = indices[start:start + batch_size]
        x, mask, pi = obs[ix], masks[ix], targets[ix]
        if rng is not None:
            sym = rng.integers(8, size=len(ix))
            x = transform_obs_batch(x, sym)
            mask = transform_policy_batch(mask, sym)
            pi = transform_policy_batch(pi, sym)
        yield tuple(torch.from_numpy(a).to(DEVICE) for a in (x, mask, pi))


def log_policy(model, x, mask):
    with torch.amp.autocast("cuda"):
        logits = model(x)["policy_logits"]
    return F.log_softmax(logits.float().masked_fill(~mask, -1e9), dim=1)


@torch.no_grad()
def validate(model, data, cfg):
    totals = torch.zeros(4, device=DEVICE, dtype=torch.float64)
    for x, mask, pi in minibatches(data, data[4], cfg["batch_size"]):
        logp = log_policy(model, x, mask)
        top = pi.gather(1, logp.argmax(1, keepdim=True)).squeeze(1)
        totals[0] -= (pi * logp).sum()
        totals[1] += (top == pi.amax(1)).sum()
        totals[2] += top.sum()
        totals[3] -= (pi * pi.clamp_min(1e-12).log()).sum()
    ce, agreement, mass, entropy = (totals / len(data[4])).tolist()
    if not np.isfinite(ce):
        raise ValueError("Non-finite validation loss")
    return dict(val_ce=ce, val_kl=ce-entropy, top1_agreement=agreement, teacher_mass_at_top1=mass)


def fit(parent, arch, cfg, data, archive, output, report, pause):
    resume = output / "checkpoints" / f"{NAME}_resume.pt"
    child = output / "checkpoints" / f"{NAME}.pt"
    fingerprint = digest(archive)
    # Keep all batch-normalization statistics fixed, including in the policy
    # branch. Autograd only tracks the policy head. WDL and margin cannot drift.
    student = copy.deepcopy(parent).eval()
    head = student.heads.policy_head.requires_grad_(True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["epochs"], eta_min=2e-5)
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if saved["config"] != cfg or saved["archive_sha256"] != fingerprint:
            raise ValueError("Epoch checkpoint and teacher archive do not match")
        head.load_state_dict(saved["head"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        scheduler.load_state_dict(saved["scheduler"])
        best, history = saved["best"], saved["history"]
        print(f"Restored epoch {len(history)-1}", flush=True)
    else:
        history = [dict(epoch=0, **validate(student, data, cfg))]
        best = copy.deepcopy(head.state_dict())
        print(history[0], flush=True)

    def publish():
        chosen = min(history, key=lambda row: row["val_ce"])["epoch"]
        weights = parent.state_dict()
        weights.update({f"heads.policy_head.{key}": value for key, value in best.items()})
        checkpoint = dict(arch=arch, algorithm="puct_distill", run_name=NAME, epoch=chosen,
                          parent_sha256=cfg["parent_sha256"], model_state_dict=weights)
        atomic(child, lambda f: torch.save(checkpoint, f))
        report(positions=len(data[0]), labelled=len(data[0]), train_positions=len(data[3]),
               validation_positions=len(data[4]), archive_sha256=fingerprint, history=history,
               best_epoch=chosen, candidate_sha256=digest(child), complete=len(history) == cfg["epochs"]+1)

    publish()
    for epoch in range(len(history), cfg["epochs"]+1):
        rng = np.random.default_rng(cfg["seed"] + 100_000 + epoch)
        train_loss = 0.0
        for x, mask, pi in minibatches(data, data[3], cfg["batch_size"], rng):
            optimizer.zero_grad(set_to_none=True)
            loss = -(pi * log_policy(student, x, mask)).sum(1).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * len(x)
        if not optimizer.state or not np.isfinite(train_loss):
            raise ValueError("No valid policy updates")
        row = dict(epoch=epoch, train_ce=train_loss / len(data[3]), lr=optimizer.param_groups[0]["lr"],
                   **validate(student, data, cfg))
        scheduler.step()
        if row["val_ce"] < min(r["val_ce"] for r in history):
            best = copy.deepcopy(head.state_dict())
        history.append(row)
        state = dict(config=cfg, archive_sha256=fingerprint, history=history, best=best,
                     head=head.state_dict(), optimizer=optimizer.state_dict(),
                     scaler=scaler.state_dict(), scheduler=scheduler.state_dict())
        atomic(resume, lambda f: torch.save(state, f))
        publish()
        print(row, flush=True)
        if pause:
            return


def run(output, cfg, pause=None):
    archive = output / "data" / f"{NAME}.npz"
    results = output / "experiments" / f"{NAME}.json"
    for folder in (archive.parent, results.parent, output / "checkpoints"):
        folder.mkdir(parents=True, exist_ok=True)

    def report(**stats):
        payload = json.dumps(dict(config=cfg, **stats), indent=2, allow_nan=False).encode()
        atomic(results, lambda f: f.write(payload))

    checkpoint = torch.load(PARENT, map_location="cpu", weights_only=False)
    parent = build_model(checkpoint["arch"])
    parent.load_state_dict(checkpoint["model_state_dict"])
    parent.to(DEVICE).eval().requires_grad_(False)
    data = reanalyse(parent, cfg, archive, report, pause == "shard")
    if data is not None:
        torch.cuda.empty_cache()
        fit(parent, checkpoint["arch"], cfg, data, archive, output, report, pause == "epoch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Track 9 requires the Colab GPU")
    os.environ["HALALI_CHANCE_MODE"] = "baseline"
    if load_fast_mcts_lib().mcts_chance_mode() != 0:
        raise RuntimeError("Baseline search required")
    cfg = configuration(args.smoke)
    torch.manual_seed(cfg["seed"])
    output = Path(tempfile.mkdtemp(prefix="track9_", dir="/tmp")) if args.smoke else ROOT
    if args.smoke:
        run(output, cfg, pause="shard")
        run(output, cfg, pause="epoch")
    run(output, cfg)
    print(f"Complete: {output / 'experiments' / (NAME + '.json')}", flush=True)


if __name__ == "__main__":
    main()
