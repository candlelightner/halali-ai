"""Fixed online self-play RL pipeline for Track 18 (v2).

Incorporates all Helium audit fixes while remaining weight-compatible with
Track 15 extended (`checkpoints/track15_extended.pt`, arch
`hybrid_attn_se_large_probabilities` with 49-square `fate_head`):

  1. Rolling active-game queue keeping `active_games` slots full (no straggler tail).
  2. Retain ALL eligible non-forced full-search positions from `ply >= min_ply`
     (no 45% P128 discard), with high safety cap + per-game weighting.
  3. Exact 49-square tile-fate labels (az_trainer convention), D4-equivariant
     augmentation, restoring `fate_loss_weight=0.25`.
  4. Consistent `draw_contempt=0.25` applied to both WDL soft targets and `term_v`
     in value-blend loss (matching az_trainer.py), plus `--value-mode blend|td`.
     Both `root` and `td` returns are stored in every generation archive.
  5. Restored exploration & search quality (all CLI-configurable):
     full_sims=256, fast_sims=48, full_prob=0.45, dirichlet_eps=0.14,
     dirichlet_alpha=0.3, rand_open_prob=0.15 (4-8 legal plies),
     policy_prune_eps=0.015, chance_mode=baseline, fpu=0.15.
  6. Compact replay window (`capacity=220_000`, CPU RAM by default -> ~1.7 GB),
     `batch_size=512`, cosine lr `1e-5 -> 5e-6`, `updates_per_gen=256`,
     recency-weighted sampling (`recency_frac=0.35`), optional `--refresh-npz`.
  7. Periodic paired arena progress gate vs Track 15 extended (`--eval-every 2`)
     and final paired arena eval (`--arena`, optional `--arena-p128`).
  8. Strict artifact naming matching `colab_finish_verified.py` ARTIFACT regex.
  9. Symmetry-aware exclusion of Track 18 tuning/test board D4 orbits.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
from hashlib import blake2b, sha256
import json
import math
import os
import re
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARCH = "hybrid_attn_se_large_probabilities"
PARENT = ROOT / "checkpoints/track15_extended.pt"
ENV_KEY = "HALALI_CHANCE_MODE"
MODE_IDS = {"baseline": 0, "grouped": 1, "randomized": 2, "mixed": 3}

BOARD_SIZE = 7
NUM_SQUARES = 49
CENTER_SQ = 24
ACTION_SPACE_SIZE = 1421
PLAYER_BLUE = 0
DR = (-1, 0, 1, 0)
DC = (0, 1, 0, -1)
SAFETY_LIMIT = 10_000

# Disjoint seed blocks (earlier Track 18 studies use 18M..22.9M; chance eval uses 23M).
TUNE_EVAL_SEED_BASE = 24_000_001
FINAL_EVAL_P64_SEED_BASE = 24_500_001
FINAL_EVAL_P128_SEED_BASE = 24_600_001
SELFPLAY_SEED_BASE = 25_000_001
SELFPLAY_REP_STRIDE = 100_000
SELFPLAY_GEN_STRIDE = 1_000


TAG_RE = re.compile(r"^[A-Za-z0-9_.-]+$", re.ASCII)


def validate_tag(tag: str) -> str:
    if not TAG_RE.fullmatch(tag):
        raise ValueError(f"Invalid --tag {tag!r}: must match ^[A-Za-z0-9_.-]+$")
    return tag


def tag_seed_offset(tag: str) -> int:
    """Return 0 for 'v2' (backward compatible) and a disjoint >=1M block for other tags."""
    validate_tag(tag)
    if tag == "v2":
        return 0
    # Deterministic offset in [1M, 99M] so non-v2 tags never overlap v2 or earlier 18M..24M studies.
    h = int.from_bytes(blake2b(tag.encode("utf-8"), digest_size=4).digest(), "little")
    return 1_000_000 * (1 + (h % 99))


def generation_seed(rep: int, gen: int, tag: str = "v2") -> int:
    return SELFPLAY_SEED_BASE + tag_seed_offset(tag) + SELFPLAY_REP_STRIDE * rep + SELFPLAY_GEN_STRIDE * gen


def tune_eval_seed(rep: int, gen: int) -> int:
    return TUNE_EVAL_SEED_BASE + 10_000 * rep + 1_000 * gen


def final_eval_seed(rep: int, sims: int) -> int:
    base = FINAL_EVAL_P128_SEED_BASE if sims >= 128 else FINAL_EVAL_P64_SEED_BASE
    return base + 10_000 * rep


def output_paths(rep: int, smoke: bool = False, generations: int = 8, tag: str = "v2") -> Dict[str, Any]:
    """Return all artifact paths matching colab_finish_verified.py's ARTIFACT regex."""
    validate_tag(tag)
    ckpt_dir = ROOT / ("logs" if smoke else "checkpoints")
    data_dir = ROOT / ("logs" if smoke else "data")
    exp_dir = ROOT / ("logs" if smoke else "experiments")
    stem = f"track18_{tag}_{rep}"
    return {
        "model": ckpt_dir / f"{stem}.pt",
        "resume": ckpt_dir / f"{stem}_resume.pt",
        "report": exp_dir / f"{stem}.json",
        "arena": exp_dir / f"track18_{tag}_games.json",
        "generations": [data_dir / f"{stem}_{gen}.npz" for gen in range(generations)],
    }


def _digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write(path: Path, writer: Callable[[Any], None]) -> None:
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            writer(tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    os.replace(tmp_path, path)


def _save_json(path: Path, payload: dict) -> None:
    _atomic_write(path, lambda f: f.write(json.dumps(payload, indent=2, allow_nan=False).encode()))


# ---------------------------------------------------------------------------
# Pure helpers (importable & unit-testable without GPU / torch)
# ---------------------------------------------------------------------------

def build_grid_sym_tables():
    """Precompute (8, 49) gather index tables matching halali.engine D4 symmetries."""
    import numpy as np

    base = np.arange(NUM_SQUARES, dtype=np.int64).reshape(BOARD_SIZE, BOARD_SIZE)
    tables = np.empty((8, NUM_SQUARES), dtype=np.int64)
    for sym in range(8):
        if sym < 4:
            g = np.rot90(base, k=sym)
        else:
            g = np.rot90(np.flip(base, axis=-1), k=sym - 4)
        tables[sym] = g.reshape(-1)
    return tables


def transform_fate_batch(grids, syms):
    """Apply D4 symmetry `syms[i]` to `(B, 7, 7)` tile-fate grids."""
    import numpy as np

    tables = build_grid_sym_tables()
    b = grids.shape[0]
    flat = grids.reshape(b, NUM_SQUARES)
    out = np.take_along_axis(flat, tables[syms], axis=1)
    return out.reshape(b, BOARD_SIZE, BOARD_SIZE)


def td_returns(roots, terminal_blue: float, lam: float, start_player: int = 0):
    """Undiscounted mover-perspective TD(lambda) starting from `start_player` (0=Blue, 1=Brown)."""
    import numpy as np

    n = len(roots)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    roots_arr = np.asarray(roots, dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    last_player = (start_player + n - 1) % 2
    out[-1] = terminal_blue if last_player == PLAYER_BLUE else -terminal_blue
    for t in range(n - 2, -1, -1):
        out[t] = -((1.0 - lam) * roots_arr[t + 1] + lam * out[t + 1])
    return out


def prune_policy(pol, legal, eps: float):
    """KataGo-style visit-policy noise pruning matching az_trainer._prune_policy."""
    import numpy as np

    if eps <= 0.0:
        return pol.astype(np.float32, copy=True)
    p = np.zeros_like(pol, dtype=np.float32)
    p_leg = pol[legal].astype(np.float32, copy=True)
    if len(p_leg) == 0:
        return p
    max_p = float(np.max(p_leg))
    thresh = min(float(eps), max_p * 0.5)
    p_leg = np.where(p_leg >= thresh, p_leg, 0.0)
    total = float(np.sum(p_leg))
    if total > 1e-12:
        p[legal] = p_leg / total
    else:
        p[legal] = pol[legal].astype(np.float32) / max(float(pol[legal].sum()), 1e-12)
    return p


def init_tile_tracker():
    """Initialize unique tile ID tracker (0..47, center=-1) matching az_trainer.py."""
    import numpy as np

    tb = np.full(NUM_SQUARES, -1, dtype=np.int8)
    tid = 0
    for sq in range(NUM_SQUARES):
        if sq != CENTER_SQ:
            tb[sq] = tid
            tid += 1
    tf = np.zeros(48, dtype=np.uint8)
    return tb, tf


def update_tile_tracker(tb, tf, action: int, player: int) -> None:
    """Update tile-fate tracker for one legal action (matches az_trainer.py)."""
    from halali.constants import decode_action

    is_flip, r, c, d, dist = decode_action(int(action))
    if is_flip:
        return
    src_sq = r * BOARD_SIZE + c
    mover_tid = int(tb[src_sq])
    nr, nc = r + DR[d] * dist, c + DC[d] * dist
    tb[src_sq] = -1
    if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
        if mover_tid >= 0:
            tf[mover_tid] = 3  # exited
    else:
        dst_sq = nr * BOARD_SIZE + nc
        victim_tid = int(tb[dst_sq])
        if victim_tid >= 0:
            tf[victim_tid] = 1 if player == PLAYER_BLUE else 2
        tb[dst_sq] = mover_tid


def build_fate_grid(tb_snap, tf_blue, player: int):
    """Project Blue-perspective tile fates onto a `(7, 7)` uint8 mover-view grid."""
    import numpy as np

    if player == PLAYER_BLUE:
        lut = tf_blue
    else:
        lut = np.where(tf_blue == 1, 2, np.where(tf_blue == 2, 1, tf_blue)).astype(np.uint8)
    fg = np.zeros(NUM_SQUARES, dtype=np.uint8)
    occ = tb_snap >= 0
    fg[occ] = lut[tb_snap[occ]]
    return fg.reshape(BOARD_SIZE, BOARD_SIZE)


def draw_contempt_targets_np(wdl_cls, draw_contempt: float):
    """Compute consistent (wdl_soft, term_v) targets matching az_trainer.py."""
    import numpy as np

    cls = np.asarray(wdl_cls, dtype=np.int64)
    n = len(cls)
    wdl_soft = np.zeros((n, 3), dtype=np.float32)
    wdl_soft[np.arange(n), cls] = 1.0
    term_v = (cls - 1).astype(np.float32)
    c = float(draw_contempt)
    if c > 0.0:
        is_draw = cls == 1
        if is_draw.any():
            wdl_soft[is_draw, 0] = c
            wdl_soft[is_draw, 1] = 1.0 - c
            wdl_soft[is_draw, 2] = 0.0
            term_v[is_draw] = -c
    return wdl_soft, term_v


def compute_game_weights(game_ids, mode: str = "inv_sqrt", target_rows: float = 64.0):
    """Compute per-row weights preventing long straggler games from hijacking gradients."""
    import numpy as np

    ids = np.asarray(game_ids, dtype=np.int64)
    n = len(ids)
    if n == 0:
        return np.empty(0, dtype=np.float32)
    if mode == "none":
        return np.ones(n, dtype=np.float32)
    _, inv, counts = np.unique(ids, return_inverse=True, return_counts=True)
    row_counts = counts[inv].astype(np.float64)
    if mode == "inv_sqrt":
        w = 1.0 / np.sqrt(row_counts)
    elif mode == "cap":
        w = np.minimum(1.0, float(target_rows) / row_counts)
    else:
        raise ValueError(f"Unknown game_weight_mode: {mode}")
    w *= len(w) / max(float(w.sum()), 1e-12)
    return w.astype(np.float32)


def plan_batch_counts(
    batch_size: int,
    n_new: int,
    n_old: int,
    n_refresh: int,
    recency_frac: float,
    refresh_frac: float,
) -> Tuple[int, int, int]:
    """Return `(k_new, k_old, k_refresh)` summing strictly to `batch_size`."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if not (0.0 <= recency_frac <= 1.0 and 0.0 <= refresh_frac <= 1.0):
        raise ValueError("Fractions must be in [0, 1]")
    if n_new + n_old + n_refresh <= 0:
        raise ValueError("Cannot sample from empty pools")

    k_refresh = int(round(batch_size * refresh_frac)) if n_refresh > 0 else 0
    k_refresh = min(k_refresh, batch_size)
    rem = batch_size - k_refresh

    if n_new > 0 and n_old > 0:
        k_new = int(round(rem * recency_frac))
        k_old = rem - k_new
    elif n_new > 0:
        k_new, k_old = rem, 0
    elif n_old > 0:
        k_new, k_old = 0, rem
    else:
        k_new, k_old, k_refresh = 0, 0, batch_size

    assert k_new + k_old + k_refresh == batch_size
    return k_new, k_old, k_refresh


def sample_recency_indices(
    rng,
    new_pool,
    old_pool,
    refresh_pool,
    batch_size: int,
    recency_frac: float,
    refresh_frac: float,
):
    """Draw one minibatch index vector across (new, old, refresh) pools."""
    import numpy as np

    k_new, k_old, k_refresh = plan_batch_counts(
        batch_size, len(new_pool), len(old_pool), len(refresh_pool), recency_frac, refresh_frac
    )
    parts = []
    if k_new > 0:
        parts.append(new_pool[rng.integers(len(new_pool), size=k_new)])
    if k_old > 0:
        parts.append(old_pool[rng.integers(len(old_pool), size=k_old)])
    if k_refresh > 0:
        parts.append(refresh_pool[rng.integers(len(refresh_pool), size=k_refresh)])
    return np.concatenate(parts)


class RollingGameQueue:
    """Deterministic ordered queue keeping `active_slots` occupied until exhausted."""

    def __init__(self, num_games: int, active_slots: int, seed_start: int):
        if num_games < 1 or active_slots < 1:
            raise ValueError("num_games and active_slots must be >= 1")
        self.num_games = int(num_games)
        self.active_slots = min(int(active_slots), int(num_games))
        self.seed_start = int(seed_start)
        self._next_id = 0
        self.active: List[Tuple[int, int]] = []  # (game_id, game_seed)
        self.completed: List[int] = []
        self.fill()

    def fill(self) -> List[Tuple[int, int]]:
        spawned: List[Tuple[int, int]] = []
        while len(self.active) < self.active_slots and self._next_id < self.num_games:
            item = (self._next_id, self.seed_start + self._next_id)
            self._next_id += 1
            self.active.append(item)
            spawned.append(item)
        return spawned

    def finish(self, finished_game_ids: Sequence[int]) -> List[Tuple[int, int]]:
        done_set = set(finished_game_ids)
        if not done_set:
            return []
        new_active = []
        for item in self.active:
            if item[0] in done_set:
                self.completed.append(item[0])
                done_set.remove(item[0])
            else:
                new_active.append(item)
        if done_set:
            raise ValueError(f"Finished unknown/inactive game ids: {sorted(done_set)}")
        self.active = new_active
        return self.fill()

    @property
    def done(self) -> bool:
        return not self.active and self._next_id >= self.num_games

    @property
    def started_count(self) -> int:
        return self._next_id


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class RunConfig:
    version: int = 2
    tag: str = "v2"
    smoke: bool = False
    parent_sha256: str = ""
    generations: int = 8
    games_per_gen: int = 512
    active_games: int = 384
    full_sims: int = 256
    fast_sims: int = 48
    full_prob: float = 0.45
    dirichlet_eps: float = 0.14
    dirichlet_alpha: float = 0.3
    forced_playout_k: float = 0.0
    rand_open_prob: float = 0.15
    rand_open_min: int = 4
    rand_open_max: int = 8
    policy_prune_eps: float = 0.015
    temp_drop_ply: int = 12
    temp_early: float = 0.60
    temp_late: float = 0.10
    chance_mode: str = "baseline"
    fpu: float = 0.15
    c_puct: float = 1.5
    score_weight: float = 0.08
    min_ply: int = 6
    cap_per_game: int = 256
    game_weight_mode: str = "inv_sqrt"
    draw_contempt: float = 0.25
    value_mode: str = "blend"
    value_blend: float = 0.25
    td_lambda: float = 0.7
    fate_loss_weight: float = 0.25
    batch_size: int = 512
    updates_per_gen: int = 256
    capacity: int = 220_000
    recency_frac: float = 0.35
    refresh_npz: str = ""
    refresh_sha256: str = ""
    refresh_frac: float = 0.0
    lr: float = 2.5e-5
    lr_min: float = 5e-6
    warmup_steps: int = 32
    weight_decay: float = 1e-4
    grad_clip: float = 1.5
    eval_every: int = 2
    eval_pairs: int = 64
    eval_sims: int = 64
    eval_holdout: bool = False
    replay_device: str = "cpu"
    exclusions_enabled: bool = True
    seed: int = 25_000_001


def _obs_fingerprint(obs_f16) -> bytes:
    return sha256(obs_f16.tobytes()).digest()


def load_excluded_fingerprints(source_dir: Path, smoke: bool, enabled: bool) -> Tuple[set, int]:
    """Load D4-orbit FP16 observation hashes of Track 18 tuning/test games."""
    if not enabled:
        return set(), 0
    import numpy as np
    from halali.engine import transform_obs_batch
    from scripts.run_track9_distill import restore_state

    excluded: set = set()
    ref_positions = 0
    found = 0
    for rep in range(3):
        path = source_dir / f"track18_fresh_{rep}.npz"
        if not path.exists():
            if smoke:
                continue
            raise FileNotFoundError(
                f"Missing exclusion archive {path}. Pass --no-exclusions only for standalone runs."
            )
        found += 1
        with np.load(path, allow_pickle=False) as archive:
            cfg = json.loads(archive["config"].item())
            hold = int(cfg["holdout"])
            ids = archive["ids"]
            held_idx = np.flatnonzero(ids < 2 * hold)
            states = archive["states"][held_idx]
        ref_positions += len(states)
        for i in range(0, len(states), 512):
            obs = np.stack([restore_state(row).encode_obs() for row in states[i : i + 512]]).astype(np.float16)
            for sym in range(8):
                transformed = transform_obs_batch(obs, np.full(len(obs), sym))
                excluded.update(map(_obs_fingerprint, transformed))
    if found == 0 and smoke:
        print("[warn] Smoke mode: no track18_fresh_*.npz found in logs/, using empty exclusion set", flush=True)
    return excluded, ref_positions


# ---------------------------------------------------------------------------
# Rolling self-play collection
# ---------------------------------------------------------------------------

def _finalize_game(
    slot: dict,
    cfg: RunConfig,
    seen_global: set,
    excluded: set,
) -> Tuple[List[dict], dict]:
    """Extract TD returns, tile-fate grids, and retained positions for one finished game."""
    import numpy as np

    env = slot["env"]
    gid = slot["game_id"]
    traj = slot["traj"]
    truncated = not env.done
    if env.done:
        winner = int(env.winner)
    else:
        b, br = int(env.scores[0]), int(env.scores[1])
        winner = 1 if b > br else (-1 if br > b else 0)
    margin_blue = int(env.scores[0]) - int(env.scores[1])
    outcome_blue = float(winner)
    terminal_blue = (1.0 - cfg.score_weight) * outcome_blue + cfg.score_weight * math.tanh(margin_blue / 30.0)

    roots = [row["root"] for row in traj]
    start_player = traj[0]["player"] if traj else 0
    td_vals = td_returns(roots, terminal_blue, cfg.td_lambda, start_player=start_player)
    tf_blue = slot["tf"]

    # Deterministic reservoir sampling only if a straggler exceeds `cap_per_game`.
    res_rng = np.random.default_rng(np.random.SeedSequence([slot["gen_seed"], gid, 99]))
    pool: List[dict] = []
    seen_game = set()
    eligible = 0
    kept_seen = 0
    dups_removed = 0
    excluded_count = 0

    for t, row in enumerate(traj):
        if not row["eligible"]:
            continue
        eligible += 1
        key = blake2b(row["obs"].tobytes(), digest_size=16).digest()
        if key in seen_game:
            dups_removed += 1
            continue
        seen_game.add(key)
        fp = _obs_fingerprint(row["obs"])
        if fp in excluded:
            excluded_count += 1
            continue
        if fp in seen_global:
            dups_removed += 1
            continue
        seen_global.add(fp)
        kept_seen += 1

        p = row["player"]
        sign = 1 if p == PLAYER_BLUE else -1
        result_cls = int(winner * sign + 1)  # 0=Loss, 1=Draw, 2=Win
        margin_norm = float(margin_blue * sign) / 30.0
        fate_grid = build_fate_grid(row["tb"], tf_blue, p)
        sample = {
            "obs": row["obs"],
            "mask": row["mask"],
            "pi": row["pi"],
            "fate": fate_grid,
            "result": result_cls,
            "margin": margin_norm,
            "root": float(row["root"]),
            "td": float(td_vals[t]),
            "game_id": gid,
            "ply": row["ply"],
        }
        if len(pool) < cfg.cap_per_game:
            pool.append(sample)
        else:
            # Exact Algorithm R reservoir sampling over kept_seen eligible unique rows.
            j = int(res_rng.integers(kept_seen))
            if j < cfg.cap_per_game:
                pool[j] = sample

    stats = dict(
        plies=int(env.ply_count),
        winner=winner,
        truncated=int(truncated),
        eligible=eligible,
        retained=len(pool),
        capped=int(eligible > cfg.cap_per_game),
        dups_removed=dups_removed,
        excluded=excluded_count,
        rand_open_plies=slot["rand_open_plies"],
        searched_full=sum(1 for r in traj if r["is_full"]),
        searched_fast=sum(1 for r in traj if not r["is_full"]),
    )
    return pool, stats


def collect_generation(
    search,
    cfg: RunConfig,
    rep: int,
    gen: int,
    excluded: set,
) -> Tuple[Dict[str, Any], dict]:
    """Run rolling active-game self-play for one generation with exact tile-fate labels."""
    import numpy as np
    from halali.fast_engine import FastHalaliEngine

    start = time.monotonic()
    gen_seed = generation_seed(rep, gen, tag=cfg.tag)
    step_rng = np.random.default_rng(np.random.SeedSequence([gen_seed, 101]))
    search_rng = np.random.default_rng(np.random.SeedSequence([gen_seed, 777]))
    shuffle_rng = np.random.default_rng(np.random.SeedSequence([gen_seed, 999]))

    queue = RollingGameQueue(cfg.games_per_gen, cfg.active_games, gen_seed)
    slots: Dict[int, dict] = {}
    seen_global: set = set()

    def make_slot(gid: int, gseed: int) -> dict:
        g_rng = np.random.default_rng(np.random.SeedSequence([gen_seed, gid, 11]))
        env = FastHalaliEngine(seed=gseed)
        tb, tf = init_tile_tracker()
        n_rand = 0
        if cfg.rand_open_prob > 0.0 and g_rng.random() < cfg.rand_open_prob:
            target = int(g_rng.integers(cfg.rand_open_min, cfg.rand_open_max + 1))
            for _ in range(target):
                if env.done:
                    break
                legal = env.get_legal_actions()
                if len(legal) == 0:
                    break
                act = int(g_rng.choice(legal))
                update_tile_tracker(tb, tf, act, env.current_player)
                env.step(act)
                n_rand += 1
        return {
            "game_id": gid,
            "game_seed": gseed,
            "gen_seed": gen_seed,
            "env": env,
            "tb": tb,
            "tf": tf,
            "rng": g_rng,
            "traj": [],
            "rand_open_plies": n_rand,
        }

    for gid, gseed in queue.active:
        slots[gid] = make_slot(gid, gseed)

    all_rows: List[dict] = []
    agg = dict(
        full_steps=0,
        fast_steps=0,
        full_roots=0,
        fast_roots=0,
        eligible_roots=0,
        dups_removed=0,
        excluded_rows=0,
        capped_games=0,
        truncated_games=0,
        rand_open_games=0,
        blue_wins=0,
        brown_wins=0,
        draws=0,
        total_plies=0,
        max_plies=0,
        batch_calls=0,
        total_active_sum=0,
    )

    prev_env = os.environ.get(ENV_KEY)
    try:
        os.environ[ENV_KEY] = cfg.chance_mode
        if int(search.lib.mcts_chance_mode()) != MODE_IDS[cfg.chance_mode]:
            raise RuntimeError(f"Expected chance mode {cfg.chance_mode}")

        while not queue.done:
            # Immediately finalize any game that ended during random opening (defensive).
            pre_done = [gid for gid, _ in queue.active if slots[gid]["env"].done]
            if pre_done:
                for gid in pre_done:
                    slot = slots.pop(gid)
                    rows, st = _finalize_game(slot, cfg, seen_global, excluded)
                    all_rows.extend(rows)
                    _accumulate(agg, st)
                for gid, gseed in queue.finish(pre_done):
                    slots[gid] = make_slot(gid, gseed)
                continue

            active_ids = [gid for gid, _ in queue.active]
            agg["batch_calls"] += 1
            agg["total_active_sum"] += len(active_ids)

            is_full = bool(step_rng.random() < cfg.full_prob)
            sims = cfg.full_sims if is_full else cfg.fast_sims
            if is_full:
                agg["full_steps"] += 1
                agg["full_roots"] += len(active_ids)
            else:
                agg["fast_steps"] += 1
                agg["fast_roots"] += len(active_ids)

            public = [slots[gid]["env"].to_belief_state() for gid in active_ids]
            policies, roots = search.search_puct_batch(
                public,
                sims,
                search_rng,
                add_noise=is_full,
                return_pruned=(cfg.forced_playout_k > 0.0),
            )

            finished: List[int] = []
            for j, gid in enumerate(active_ids):
                slot = slots[gid]
                env = slot["env"]
                state = public[j]
                p = env.current_player
                ply = env.ply_count
                legal = state.get_legal_actions()
                pol = policies[j]
                p_legal = pol[legal].astype(np.float64)
                p_sum = float(p_legal.sum())
                if p_sum <= 1e-12:
                    action = int(slot["rng"].choice(legal))
                else:
                    temp = cfg.temp_early if ply < cfg.temp_drop_ply else cfg.temp_late
                    if temp <= 1e-3:
                        action = int(legal[int(np.argmax(p_legal))])
                    else:
                        probs = np.power(np.clip(p_legal / p_sum, 1e-12, 1.0), 1.0 / temp)
                        probs /= probs.sum()
                        action = int(slot["rng"].choice(legal, p=probs))

                eligible = bool(is_full and ply >= cfg.min_ply and len(legal) > 1)
                if eligible and cfg.forced_playout_k <= 0.0:
                    pi_store = prune_policy(pol, legal, cfg.policy_prune_eps)
                else:
                    pi_store = pol.astype(np.float32)

                slot["traj"].append(
                    {
                        "obs": state.encode_obs().astype(np.float16),
                        "mask": state.get_legal_mask().astype(np.bool_),
                        "pi": pi_store.astype(np.float16),
                        "player": p,
                        "root": float(roots[j]),
                        "tb": slot["tb"].copy(),
                        "ply": ply,
                        "is_full": is_full,
                        "eligible": eligible,
                    }
                )
                update_tile_tracker(slot["tb"], slot["tf"], action, p)
                env.step(action)

                if env.done or env.ply_count >= SAFETY_LIMIT:
                    finished.append(gid)

            if finished:
                for gid in finished:
                    slot = slots.pop(gid)
                    rows, st = _finalize_game(slot, cfg, seen_global, excluded)
                    all_rows.extend(rows)
                    _accumulate(agg, st)
                for gid, gseed in queue.finish(finished):
                    slots[gid] = make_slot(gid, gseed)

            if agg["batch_calls"] % 100 == 0:
                print(
                    f"[gen {rep}.{gen}] done={len(queue.completed)}/{cfg.games_per_gen} "
                    f"active={len(queue.active)} rows={len(all_rows)} "
                    f"s={time.monotonic() - start:.1f}",
                    flush=True,
                )
    finally:
        if prev_env is None:
            os.environ.pop(ENV_KEY, None)
        else:
            os.environ[ENV_KEY] = prev_env

    if len(queue.completed) != cfg.games_per_gen or len(set(queue.completed)) != cfg.games_per_gen:
        raise RuntimeError("Rolling queue did not complete exact requested games")
    if not all_rows:
        raise RuntimeError("No eligible positions retained in generation")

    n = len(all_rows)
    order = shuffle_rng.permutation(n)
    game_ids = np.array([all_rows[i]["game_id"] for i in order], dtype=np.int32)
    weights = compute_game_weights(game_ids, mode=cfg.game_weight_mode)
    data = {
        "obs": np.stack([all_rows[i]["obs"] for i in order], axis=0).astype(np.float16),
        "mask": np.stack([all_rows[i]["mask"] for i in order], axis=0).astype(np.bool_),
        "pi": np.stack([all_rows[i]["pi"] for i in order], axis=0).astype(np.float16),
        "fate": np.stack([all_rows[i]["fate"] for i in order], axis=0).astype(np.uint8),
        "has_fate": np.ones(n, dtype=np.bool_),
        "result": np.array([all_rows[i]["result"] for i in order], dtype=np.int8),
        "margin": np.array([all_rows[i]["margin"] for i in order], dtype=np.float32),
        "root": np.array([all_rows[i]["root"] for i in order], dtype=np.float32),
        "td": np.array([all_rows[i]["td"] for i in order], dtype=np.float32),
        "row_weight": weights,
        "game_id": game_ids,
        "ply": np.array([all_rows[i]["ply"] for i in order], dtype=np.int32),
    }

    mean_active = agg["total_active_sum"] / max(1, agg["batch_calls"])
    stats = dict(
        rep=rep,
        gen=gen,
        gen_seed=gen_seed,
        games=cfg.games_per_gen,
        games_sampled=int(len(np.unique(game_ids))),
        searched_roots=agg["full_roots"] + agg["fast_roots"],
        full_roots=agg["full_roots"],
        fast_roots=agg["fast_roots"],
        full_steps=agg["full_steps"],
        fast_steps=agg["fast_steps"],
        eligible_roots=agg["eligible_roots"],
        retained_rows=n,
        retain_rate=round(n / max(1, agg["eligible_roots"]), 4),
        dups_removed=agg["dups_removed"],
        excluded_rows=agg["excluded_rows"],
        capped_games=agg["capped_games"],
        truncated_games=agg["truncated_games"],
        rand_open_games=agg["rand_open_games"],
        blue_wr=round(agg["blue_wins"] / cfg.games_per_gen, 4),
        brown_wr=round(agg["brown_wins"] / cfg.games_per_gen, 4),
        draw_r=round(agg["draws"] / cfg.games_per_gen, 4),
        mean_plies=round(agg["total_plies"] / cfg.games_per_gen, 2),
        max_plies=agg["max_plies"],
        mean_active=round(mean_active, 2),
        td_min=float(data["td"].min()),
        td_max=float(data["td"].max()),
        root_min=float(data["root"].min()),
        root_max=float(data["root"].max()),
        collection_seconds=round(time.monotonic() - start, 3),
    )
    return data, stats


def _accumulate(agg: dict, st: dict) -> None:
    agg["eligible_roots"] += st["eligible"]
    agg["dups_removed"] += st["dups_removed"]
    agg["excluded_rows"] += st["excluded"]
    agg["capped_games"] += st["capped"]
    agg["truncated_games"] += st["truncated"]
    agg["rand_open_games"] += int(st["rand_open_plies"] > 0)
    agg["total_plies"] += st["plies"]
    agg["max_plies"] = max(agg["max_plies"], st["plies"])
    if st["winner"] == 1:
        agg["blue_wins"] += 1
    elif st["winner"] == -1:
        agg["brown_wins"] += 1
    else:
        agg["draws"] += 1


# ---------------------------------------------------------------------------
# Compact replay buffer & refresh loader
# ---------------------------------------------------------------------------

REPLAY_KEYS = (
    "obs", "mask", "pi", "fate", "has_fate",
    "result", "margin", "root", "td", "row_weight", "gen",
)


def load_refresh_archive(path: Path, excluded: set) -> Tuple[Dict[str, Any], int]:
    """Load an optional refresh archive (`track18_reanalysis.npz` or `track18_v2_*.npz`)."""
    import numpy as np

    with np.load(path, allow_pickle=False) as src:
        keys = set(src.files)
        if "fate" in keys and "pi" in keys:
            # Native online_track18_v2 format
            obs = src["obs"].astype(np.float16)
            keep = np.array([_obs_fingerprint(row) not in excluded for row in obs], dtype=np.bool_)
            data = {
                "obs": obs[keep],
                "mask": src["mask"][keep].astype(np.bool_),
                "pi": src["pi"][keep].astype(np.float16),
                "fate": src["fate"][keep].astype(np.uint8),
                "has_fate": src["has_fate"][keep].astype(np.bool_) if "has_fate" in keys else np.ones(int(keep.sum()), dtype=np.bool_),
                "result": src["result"][keep].astype(np.int8),
                "margin": src["margin"][keep].astype(np.float32),
                "root": src["root"][keep].astype(np.float32),
                "td": src["td"][keep].astype(np.float32),
                "row_weight": src["row_weight"][keep].astype(np.float32) if "row_weight" in keys else np.ones(int(keep.sum()), dtype=np.float32),
                "gen": np.full(int(keep.sum()), -1, dtype=np.int32),
            }
        elif "counts" in keys and "targets" in keys and "obs" in keys:
            # track18_reanalysis.npz format (no fate labels -> has_fate=False)
            cfg = json.loads(src["config"].item())
            obs = src["obs"].astype(np.float16)
            keep = np.array([_obs_fingerprint(row) not in excluded for row in obs], dtype=np.bool_)
            n = int(keep.sum())
            pi = (src["counts"][keep].astype(np.float32) / float(cfg["teacher_sims"])).astype(np.float32)
            root = (pi * src["targets"][keep].astype(np.float32)).sum(axis=1).astype(np.float32)
            result = src["result"][keep].astype(np.int8)
            margin = src["margin"][keep].astype(np.float32)
            data = {
                "obs": obs[keep],
                "mask": src["mask"][keep].astype(np.bool_),
                "pi": pi.astype(np.float16),
                "fate": np.zeros((n, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8),
                "has_fate": np.zeros(n, dtype=np.bool_),
                "result": result,
                "margin": margin,
                "root": root,
                "td": np.zeros(n, dtype=np.float32),
                "row_weight": np.ones(n, dtype=np.float32),
                "gen": np.full(n, -1, dtype=np.int32),
            }
        else:
            raise ValueError(f"Unsupported refresh archive format in {path}: {sorted(keys)}")
    return data, int((~keep).sum())


class CompactReplay:
    """Compact replay window (CPU RAM or CUDA) with generation tracking."""

    def __init__(self, capacity: int, device: str = "cpu"):
        self.capacity = int(capacity)
        self.device = device
        self.data: Optional[Dict[str, Any]] = None

    def __len__(self) -> int:
        return 0 if self.data is None else len(self.data["obs"])

    def append(self, chunk: Dict[str, Any], gen_id: int) -> None:
        import numpy as np
        import torch

        n = len(chunk["obs"])
        tagged = {k: chunk[k] for k in REPLAY_KEYS if k != "gen"}
        tagged["gen"] = np.full(n, gen_id, dtype=np.int32)
        if self.device == "cuda":
            tensors = {k: torch.from_numpy(v).cuda() for k, v in tagged.items()}
            if self.data is None:
                self.data = tensors
            else:
                for k in REPLAY_KEYS:
                    self.data[k] = torch.cat((self.data[k], tensors[k]), dim=0)[-self.capacity :]
        else:
            if self.data is None:
                self.data = {k: v.copy() for k, v in tagged.items()}
            else:
                for k in REPLAY_KEYS:
                    self.data[k] = np.concatenate((self.data[k], tagged[k]), axis=0)[-self.capacity :]

    def pool_indices(self, latest_gen: int):
        import numpy as np

        if self.data is None:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        gen = self.data["gen"].cpu().numpy() if self.device == "cuda" else self.data["gen"]
        return np.flatnonzero(gen == latest_gen), np.flatnonzero(gen != latest_gen)

    def gather(self, ix, target_device):
        import torch

        if self.device == "cuda":
            t_ix = torch.as_tensor(ix, device=target_device, dtype=torch.long)
            return {k: self.data[k][t_ix] for k in REPLAY_KEYS}
        return {
            k: torch.from_numpy(self.data[k][ix]).to(target_device, non_blocking=True)
            for k in REPLAY_KEYS
        }


# ---------------------------------------------------------------------------
# Loss & training step
# ---------------------------------------------------------------------------

def compute_v2_loss(
    net,
    batch: Dict[str, Any],
    sym,
    obs_map,
    act_map,
    grid_map,
    cfg: RunConfig,
):
    """Compute Track 15-matched policy + WDL + value + margin + fate loss."""
    import torch
    import torch.nn.functional as F
    from agents.neural_mcts import _combined_value
    from models.networks import value_from_wdl

    obs = batch["obs"].float()
    b = obs.shape[0]
    obs = obs.flatten(1).gather(1, obs_map[sym]).view_as(obs)
    actions = act_map[sym]
    mask = batch["mask"].gather(1, actions)
    pi = batch["pi"].float().gather(1, actions)
    fate = batch["fate"].long().reshape(b, NUM_SQUARES).gather(1, grid_map[sym]).reshape(b, BOARD_SIZE, BOARD_SIZE)
    has_fate = batch["has_fate"].bool()
    result = batch["result"].long()
    margin = batch["margin"].float()
    root_v = batch["root"].float()
    td_v = batch["td"].float()
    w = batch["row_weight"].float()
    w_denom = w.sum().clamp_min(1e-8)

    use_amp = obs.device.type == "cuda"
    with torch.autocast(device_type=obs.device.type, dtype=torch.bfloat16, enabled=use_amp):
        out = net(obs)
        masked_logits = out["policy_logits"].float().masked_fill(~mask, -1e9)
        log_p = F.log_softmax(masked_logits, dim=-1)
        pi_per = -(pi * log_p.masked_fill(~mask, 0.0)).sum(dim=-1)
        wdl_logits = out["wdl_logits"].float()
        score_pred = out["score_diff"].float()

        c = float(cfg.draw_contempt)
        if c > 0.0:
            wdl_soft = F.one_hot(result, num_classes=3).float()
            is_draw = result == 1
            if is_draw.any():
                wdl_soft[is_draw, 0] = c
                wdl_soft[is_draw, 1] = 1.0 - c
                wdl_soft[is_draw, 2] = 0.0
            wdl_per = -(wdl_soft * F.log_softmax(wdl_logits, dim=-1)).sum(dim=-1)
            term_v = torch.where(is_draw, torch.full_like(root_v, -c), result.float() - 1.0)
        else:
            wdl_per = F.cross_entropy(wdl_logits, result, reduction="none")
            term_v = result.float() - 1.0

        if cfg.value_mode == "blend":
            target_v = (1.0 - cfg.value_blend) * term_v + cfg.value_blend * root_v
            pred_v = value_from_wdl(wdl_logits)
        elif cfg.value_mode == "td":
            target_v = td_v
            pred_v = _combined_value(wdl_logits, score_pred, cfg.score_weight)
        else:
            raise ValueError(f"Unknown value_mode: {cfg.value_mode}")

        vb_per = F.smooth_l1_loss(pred_v, target_v, reduction="none")
        sc_per = F.smooth_l1_loss(score_pred, margin, reduction="none")

        pi_loss = (pi_per * w).sum() / w_denom
        wdl_loss = (wdl_per * w).sum() / w_denom
        vb_loss = (vb_per * w).sum() / w_denom
        sc_loss = (sc_per * w).sum() / w_denom
        total = pi_loss + 0.8 * wdl_loss + 0.6 * vb_loss + 0.5 * sc_loss

        if "fate_logits" in out and cfg.fate_loss_weight > 0.0 and has_fate.any():
            fate_per = F.cross_entropy(out["fate_logits"].float(), fate, reduction="none").mean(dim=(1, 2))
            fw = w[has_fate]
            fate_loss = (fate_per[has_fate] * fw).sum() / fw.sum().clamp_min(1e-8)
            total = total + cfg.fate_loss_weight * fate_loss
        else:
            fate_loss = torch.tensor(0.0, device=obs.device)

    metrics = {
        "pi": float(pi_loss.detach().item()),
        "wdl": float(wdl_loss.detach().item()),
        "vb": float(vb_loss.detach().item()),
        "sc": float(sc_loss.detach().item()),
        "fate": float(fate_loss.detach().item()),
        "total": float(total.detach().item()),
    }
    return total, metrics


def _periodic_eval(net, parent_path: Path, rep: int, gen: int, cfg: RunConfig, device) -> dict:
    """Quick paired arena progress gate vs Track 15 extended on disjoint tuning-eval seeds."""
    from agents.fast_neural_mcts import FastBatchedChanceMCTS
    from eval.batched_arena import play_batched_duplicate_match
    from scripts.arena_track18 import compare
    from scripts.collect_track15 import BucketedReplay
    from scripts.eval_track8_matched import board_values, load_model, record_match
    from scripts.eval_track13 import Player

    seed = tune_eval_seed(rep, gen)
    eval_cfg = dict(seed=seed, pairs=cfg.eval_pairs, schedule=dict(base=cfg.eval_sims))
    net.eval()
    parent_net = load_model(parent_path, device)
    cand_search = FastBatchedChanceMCTS(net, device, fpu_reduction=cfg.fpu, score_weight=cfg.score_weight)
    par_search = FastBatchedChanceMCTS(parent_net, device, fpu_reduction=0.15, score_weight=cfg.score_weight)
    if device.type == "cuda":
        cand_search.puct_evaluator = BucketedReplay(net, device, cfg.score_weight)
        par_search.puct_evaluator = BucketedReplay(parent_net, device, cfg.score_weight)
    a = Player(f"{cfg.tag}_{rep}_g{gen}", cand_search, eval_cfg)
    b = Player("parent", par_search, eval_cfg)
    a.adaptive = False
    b.adaptive = False

    prev_env = os.environ.get(ENV_KEY)
    snapshots = {}
    t0 = time.monotonic()
    try:
        os.environ[ENV_KEY] = "baseline"
        if int(cand_search.lib.mcts_chance_mode()) != 0:
            raise RuntimeError("Periodic gate expected baseline chance mode")
        summary, games = play_batched_duplicate_match(
            a, b, paired_boards=cfg.eval_pairs, seed_offset=seed,
            max_plies_safety=SAFETY_LIMIT, scores_at_350=snapshots,
        )
    finally:
        if prev_env is None:
            os.environ.pop(ENV_KEY, None)
        else:
            os.environ[ENV_KEY] = prev_env

    full = record_match(summary, games, snapshots)
    values = board_values(full, a.name, b.name, seed, cfg.eval_pairs)[:, :, 0, :]
    spec = dict(a=a.name, b=b.name, seed=seed, pairs=cfg.eval_pairs, sims=cfg.eval_sims,
                group="gate", replicate=rep)
    compact = dict(
        spec=spec,
        seconds=round(time.monotonic() - t0, 3),
        compute={p.name: p.report(full["records"]) for p in (a, b)},
        summary={k: v for k, v in full["summary"].items() if k != "telemetry"},
        scores=__import__("numpy").concatenate((values[:, :, 0], values[:, :, 1]), axis=1).tolist(),
    )
    stats = compare(dict(config=dict(specs=[spec]), matches=[compact]), "gate")
    del parent_net, cand_search, par_search
    return dict(
        seed=seed,
        pairs=cfg.eval_pairs,
        sims=cfg.eval_sims,
        seconds=compact["seconds"],
        overall=stats["overall"],
        blue=stats["blue"],
        brown=stats["brown"],
    )


def _load_holdout_splits(source_dir: Path, smoke: bool):
    """Load Track 18's 3 held-out test splits once for live per-generation diagnostics."""
    reports_dir = ROOT / ("logs" if smoke else "experiments")
    baseline_path = reports_dir / "track18_training.json"
    if not baseline_path.is_file():
        raise FileNotFoundError(
            f"Missing {baseline_path} required for --eval-holdout."
        )
    baseline = json.loads(baseline_path.read_text())
    from scripts.schedule_track18 import dataset
    from scripts.train_track18 import evaluate

    data, splits, _ = dataset(source_dir, baseline, smoke=smoke)
    return data, splits, evaluate


def _archive_is_valid(path: Path, expected_cfg: dict) -> Tuple[bool, Optional[dict]]:
    import numpy as np

    if not path.exists():
        return False, None
    with np.load(path, allow_pickle=False) as src:
        cfg_saved = json.loads(src["config"].item())
        stats = json.loads(src["stats"].item())
        if cfg_saved != expected_cfg:
            raise ValueError(f"Incompatible archived generation {path}")
        return True, stats


def train_replicate(rep: int, cfg: RunConfig, parent_path: Path, source_dir: Path) -> None:
    import numpy as np
    import torch
    from agents.fast_neural_mcts import FastBatchedChanceMCTS
    from halali.engine import SYM_ACT_MAP, SYM_OBS_MAP
    from scripts.collect_track15 import BucketedReplay
    from scripts.eval_track8_matched import load_model

    if cfg.value_mode == "td" and cfg.draw_contempt > 0.0:
        print(
            "[warn] value_mode=td with draw_contempt > 0: WDL soft targets penalize draws "
            "asymmetrically while TD returns are antisymmetric zero-sum.",
            flush=True,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = output_paths(rep, smoke=cfg.smoke, generations=cfg.generations, tag=cfg.tag)
    model_path: Path = paths["model"]
    resume_path: Path = paths["resume"]
    report_path: Path = paths["report"]
    gen_paths: List[Path] = paths["generations"]

    holdout_ctx = _load_holdout_splits(source_dir, cfg.smoke) if cfg.eval_holdout else None
    excluded, excluded_ref = load_excluded_fingerprints(source_dir, cfg.smoke, cfg.exclusions_enabled)
    refresh_data = None
    refresh_excluded = 0
    if cfg.refresh_npz:
        refresh_data, refresh_excluded = load_refresh_archive(Path(cfg.refresh_npz), excluded)
        print(f"[refresh] loaded {len(refresh_data['obs'])} rows ({refresh_excluded} excluded)", flush=True)

    torch.manual_seed(cfg.seed + rep)
    net = load_model(parent_path, device).requires_grad_(True)
    fused_ok = device.type == "cuda"
    optim = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=fused_ok)
    total_updates = max(1, cfg.generations * cfg.updates_per_gen)
    warmup = min(max(0, int(cfg.warmup_steps)), max(0, total_updates - 1))
    min_ratio = float(cfg.lr_min) / max(float(cfg.lr), 1e-12)

    def _lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return max(0.05, float(step + 1) / float(warmup))
        denom = max(1, total_updates - warmup)
        progress = min(1.0, max(0.0, float(step - warmup) / float(denom)))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda=_lr_lambda)

    cfg_dict = asdict(cfg)
    history: List[dict] = []
    if resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if saved["config"] != cfg_dict or saved["rep"] != rep:
            raise ValueError(f"Incompatible resume checkpoint {resume_path}")
        net.load_state_dict(saved["model_state_dict"])
        optim.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history = saved["history"]
        if scheduler.last_epoch != len(history) * cfg.updates_per_gen:
            raise ValueError("Optimizer step mismatch on resume")
        print(f"[resume] rep={rep} restored {len(history)}/{cfg.generations} generations", flush=True)
        del saved

    obs_map = torch.as_tensor(SYM_OBS_MAP, device=device, dtype=torch.long)
    act_map = torch.as_tensor(SYM_ACT_MAP, device=device, dtype=torch.long)
    grid_map = torch.as_tensor(build_grid_sym_tables(), device=device, dtype=torch.long)
    # Sanity-check exact equivariance of 49-square grid table vs obs plane 0.
    torch.testing.assert_close(grid_map, obs_map[:, :NUM_SQUARES])

    replay_dev = cfg.replay_device if device.type == "cuda" else "cpu"
    replay = CompactReplay(cfg.capacity, device=replay_dev)
    refresh_replay: Optional[CompactReplay] = None
    refresh_pool = np.empty(0, dtype=np.int64)
    if refresh_data is not None and len(refresh_data["obs"]) > 0:
        # Keep refresh archive in its own non-evicting buffer so FIFO window rollover never drops it.
        refresh_replay = CompactReplay(len(refresh_data["obs"]), device=replay_dev)
        refresh_replay.append(refresh_data, gen_id=-1)
        refresh_pool = np.arange(len(refresh_data["obs"]), dtype=np.int64)

    search = None

    def publish():
        net.eval()
        if not model_path.exists() or _digest(model_path) != history[-1]["model_sha256"]:
            _atomic_write(model_path, lambda f: torch.save(dict(arch=ARCH, model_state_dict=net.state_dict()), f))
            if _digest(model_path) != history[-1]["model_sha256"]:
                raise ValueError("Restored model weights differ from recorded history")
        _save_json(
            report_path,
            dict(
                config=cfg_dict,
                rep=rep,
                excluded_ref_positions=excluded_ref,
                refresh_rows=0 if refresh_data is None else len(refresh_data["obs"]),
                refresh_excluded=refresh_excluded,
                history=history,
                sha256=_digest(model_path),
                resume_sha256=_digest(resume_path),
                complete=len(history) == cfg.generations,
            ),
        )

    for gen in range(cfg.generations):
        t_gen = time.monotonic()
        parent_sha = history[gen - 1]["model_sha256"] if gen > 0 else cfg.parent_sha256
        gen_path = gen_paths[gen]
        gen_meta = dict(
            tag=cfg.tag,
            rep=rep,
            gen=gen,
            seed=generation_seed(rep, gen, tag=cfg.tag),
            parent_sha256=parent_sha,
            smoke=cfg.smoke,
            games_per_gen=cfg.games_per_gen,
            full_sims=cfg.full_sims,
            fast_sims=cfg.fast_sims,
            full_prob=cfg.full_prob,
            dirichlet_eps=cfg.dirichlet_eps,
            dirichlet_alpha=cfg.dirichlet_alpha,
            forced_playout_k=cfg.forced_playout_k,
            rand_open_prob=cfg.rand_open_prob,
            policy_prune_eps=cfg.policy_prune_eps,
            chance_mode=cfg.chance_mode,
            fpu=cfg.fpu,
        )

        if gen < len(history):
            if history[gen]["archive_sha256"] != _digest(gen_path):
                raise ValueError(f"Modified archived generation {gen_path}")
            with np.load(gen_path, allow_pickle=False) as archive:
                chunk = {k: archive[k] for k in REPLAY_KEYS if k != "gen"}
            replay.append(chunk, gen_id=gen)
            del chunk
            continue

        valid, stats = _archive_is_valid(gen_path, gen_meta)
        if not valid:
            net.eval()
            if search is None:
                search = FastBatchedChanceMCTS(
                    net,
                    device,
                    c_puct=cfg.c_puct,
                    fpu_reduction=cfg.fpu,
                    score_weight=cfg.score_weight,
                    dirichlet_alpha=cfg.dirichlet_alpha,
                    dirichlet_eps=cfg.dirichlet_eps,
                    forced_playout_k=cfg.forced_playout_k,
                )
                if device.type == "cuda":
                    search.puct_evaluator = BucketedReplay(net, device, cfg.score_weight)
            elif getattr(search, "puct_evaluator", None) is not None:
                search.puct_evaluator.refresh()
            print(f"[start] rep={rep} gen={gen} seed={gen_meta['seed']}", flush=True)
            data, stats = collect_generation(search, cfg, rep, gen, excluded)
            _atomic_write(
                gen_path,
                lambda f: np.savez_compressed(
                    f,
                    config=json.dumps(gen_meta),
                    stats=json.dumps(stats, allow_nan=False),
                    **data,
                ),
            )
            replay.append(data, gen_id=gen)
            del data
        else:
            with np.load(gen_path, allow_pickle=False) as archive:
                chunk = {k: archive[k] for k in REPLAY_KEYS if k != "gen"}
            replay.append(chunk, gen_id=gen)
            del chunk

        new_pool, old_pool = replay.pool_indices(gen)
        t_train = time.monotonic()
        rng = np.random.default_rng(np.random.SeedSequence([gen_meta["seed"], 500]))
        net.train()
        loss_acc = {k: 0.0 for k in ("pi", "wdl", "vb", "sc", "fate", "total")}
        k_new, k_old, k_ref = plan_batch_counts(
            cfg.batch_size, len(new_pool), len(old_pool), len(refresh_pool),
            cfg.recency_frac, cfg.refresh_frac,
        )
        for _ in range(cfg.updates_per_gen):
            parts_batch = []
            if k_new > 0:
                parts_batch.append(replay.gather(new_pool[rng.integers(len(new_pool), size=k_new)], device))
            if k_old > 0:
                parts_batch.append(replay.gather(old_pool[rng.integers(len(old_pool), size=k_old)], device))
            if k_ref > 0 and refresh_replay is not None:
                parts_batch.append(refresh_replay.gather(refresh_pool[rng.integers(len(refresh_pool), size=k_ref)], device))
            batch = (
                parts_batch[0]
                if len(parts_batch) == 1
                else {k: torch.cat([p[k] for p in parts_batch], dim=0) for k in REPLAY_KEYS}
            )
            sym = torch.as_tensor(rng.integers(8, size=cfg.batch_size), device=device, dtype=torch.long)
            optim.zero_grad(set_to_none=True)
            loss_val, metrics = compute_v2_loss(net, batch, sym, obs_map, act_map, grid_map, cfg)
            loss_val.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip, error_if_nonfinite=True)
            optim.step()
            scheduler.step()
            for k in loss_acc:
                loss_acc[k] += metrics[k]
        for k in loss_acc:
            loss_acc[k] /= max(1, cfg.updates_per_gen)
        train_sec = time.monotonic() - t_train

        net.eval()
        _atomic_write(model_path, lambda f: torch.save(dict(arch=ARCH, model_state_dict=net.state_dict()), f))

        holdout_metrics = None
        if holdout_ctx is not None:
            holdout_data, holdout_splits, eval_fn = holdout_ctx
            per_rep = [eval_fn(net, holdout_data, sp["test"]) for sp in holdout_splits]
            holdout_metrics = {k: sum(r[k] for r in per_rep) / len(per_rep) for k in per_rep[0]}
            holdout_metrics["per_rep"] = per_rep

        periodic_eval = None
        if cfg.eval_every > 0 and ((gen + 1) % cfg.eval_every == 0 or gen + 1 == cfg.generations):
            periodic_eval = _periodic_eval(net, parent_path, rep, gen, cfg, device)
            print(
                f"[gate] rep={rep} gen={gen} score={periodic_eval['overall']['score']:.4f} "
                f"ci95={periodic_eval['overall']['score_ci95']} margin={periodic_eval['overall']['margin']:+.2f}",
                flush=True,
            )

        history.append(
            dict(
                generation=gen,
                gen_seed=gen_meta["seed"],
                new_games=(gen + 1) * cfg.games_per_gen,
                window=len(replay),
                batch_split=dict(new=k_new, old=k_old, refresh=k_ref),
                lr=float(scheduler.get_last_lr()[0]),
                losses={k: round(v, 5) for k, v in loss_acc.items()},
                collection=stats,
                holdout=holdout_metrics,
                periodic_eval=periodic_eval,
                training_seconds=round(train_sec, 3),
                seconds=round(time.monotonic() - t_gen, 3),
                archive_sha256=_digest(gen_path),
                model_sha256=_digest(model_path),
            )
        )
        _atomic_write(
            resume_path,
            lambda f: torch.save(
                dict(
                    config=cfg_dict,
                    rep=rep,
                    history=history,
                    model_state_dict=net.state_dict(),
                    optimizer=optim.state_dict(),
                    scheduler=scheduler.state_dict(),
                ),
                f,
            ),
        )
        publish()
        ho_str = ""
        if holdout_metrics is not None:
            ho_str = (
                f" ho_ce={holdout_metrics['policy_ce']:.4f}"
                f" ho_agree={holdout_metrics['agreement']*100:.2f}%"
                f" ho_brier={holdout_metrics['brier']:.4f}"
                f" ho_mae={holdout_metrics['margin_mae_points']:.2f}"
            )
        print(
            f"[saved] rep={rep} gen={gen} window={len(replay)} "
            f"retained={stats['retained_rows']}/{stats['eligible_roots']} "
            f"pi={loss_acc['pi']:.4f} fate={loss_acc['fate']:.4f}{ho_str} "
            f"train={train_sec:.1f}s total={history[-1]['seconds']:.1f}s",
            flush=True,
        )
    publish()


def run_arena(rep_ids: List[int], cfg: RunConfig, parent_path: Path, pairs: int, include_p128: bool) -> dict:
    from scripts.arena_track18 import play

    roster = {"parent": parent_path}
    specs = []
    budgets = [4] if cfg.smoke else ([64, 128] if include_p128 else [64])
    for rep in rep_ids:
        paths = output_paths(rep, smoke=cfg.smoke, generations=cfg.generations, tag=cfg.tag)
        report = json.loads(paths["report"].read_text())
        if not report["complete"] or _digest(paths["model"]) != report["sha256"]:
            raise ValueError(f"Unverified or incomplete model for rep={rep}")
        name = f"{cfg.tag}_{rep}"
        roster[name] = paths["model"]
        for sims in budgets:
            specs.append(
                dict(
                    a=name,
                    b="parent",
                    group=f"{cfg.tag}_vs_parent_p{sims}",
                    replicate=rep,
                    seed=final_eval_seed(rep, sims),
                    pairs=2 if cfg.smoke else pairs,
                    sims=sims,
                )
            )
    arena_path = output_paths(rep_ids[0], smoke=cfg.smoke, tag=cfg.tag)["arena"]
    return play(arena_path, roster, specs, smoke=cfg.smoke)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", type=str, default="v2", help="Artifact tag (e.g. v2, v3); non-v2 uses disjoint self-play seeds")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--arena", action="store_true")
    p.add_argument("--arena-pairs", type=int, default=128)
    p.add_argument("--arena-p128", action="store_true")
    p.add_argument("--rep-ids", type=str, default="0", help="Comma-separated replicate IDs (e.g. 0 or 0,1,2)")
    p.add_argument("--parent", type=Path, default=PARENT)
    p.add_argument("--generations", type=int, default=8)
    p.add_argument("--games-per-gen", type=int, default=512)
    p.add_argument("--active-games", type=int, default=384)
    p.add_argument("--full-sims", type=int, default=256)
    p.add_argument("--fast-sims", type=int, default=48)
    p.add_argument("--full-prob", type=float, default=0.45)
    p.add_argument("--dirichlet-eps", type=float, default=0.14)
    p.add_argument("--dirichlet-alpha", type=float, default=0.3,
                   help="Positive for fixed alpha; negative (e.g. -10.83) for KataGo max(0.03, (-alpha)/n_legal)")
    p.add_argument("--forced-playout-k", type=float, default=0.0,
                   help="KataGo forced playouts + policy target pruning constant (0=disabled, typical=2.0)")
    p.add_argument("--rand-open-prob", type=float, default=0.15)
    p.add_argument("--rand-open-min", type=int, default=4)
    p.add_argument("--rand-open-max", type=int, default=8)
    p.add_argument("--policy-prune-eps", type=float, default=0.015)
    p.add_argument("--temp-drop-ply", type=int, default=12)
    p.add_argument("--temp-early", type=float, default=0.60)
    p.add_argument("--temp-late", type=float, default=0.10)
    p.add_argument("--chance-mode", type=str, default="baseline", choices=sorted(MODE_IDS))
    p.add_argument("--fpu", type=float, default=0.15)
    p.add_argument("--c-puct", type=float, default=1.5)
    p.add_argument("--score-weight", type=float, default=0.08)
    p.add_argument("--min-ply", type=int, default=6)
    p.add_argument("--cap-per-game", type=int, default=256)
    p.add_argument("--game-weight-mode", type=str, default="inv_sqrt", choices=("none", "inv_sqrt", "cap"))
    p.add_argument("--draw-contempt", type=float, default=0.25)
    p.add_argument("--value-mode", type=str, default="blend", choices=("blend", "td"))
    p.add_argument("--value-blend", type=float, default=0.25)
    p.add_argument("--td-lambda", type=float, default=0.7)
    p.add_argument("--fate-loss-weight", type=float, default=0.25)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--updates-per-gen", type=int, default=256)
    p.add_argument("--capacity", type=int, default=220_000)
    p.add_argument("--recency-frac", type=float, default=0.35)
    p.add_argument("--refresh-npz", type=str, default="")
    p.add_argument("--refresh-frac", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=2.5e-5)
    p.add_argument("--lr-min", type=float, default=5e-6)
    p.add_argument("--warmup-steps", type=int, default=32)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.5)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--eval-pairs", type=int, default=64)
    p.add_argument("--eval-sims", type=int, default=64)
    p.add_argument("--eval-holdout", action="store_true",
                   help="Evaluate net on Track 18 held-out test splits after each generation")
    p.add_argument("--replay-device", type=str, default="cpu", choices=("cpu", "cuda"))
    p.add_argument("--no-exclusions", action="store_true")
    p.add_argument("--seed", type=int, default=SELFPLAY_SEED_BASE)
    return p


def main():
    args = build_parser().parse_args()
    rep_ids = [int(x.strip()) for x in args.rep_ids.split(",") if x.strip() != ""]
    if not rep_ids or len(set(rep_ids)) != len(rep_ids) or any(r < 0 for r in rep_ids):
        raise ValueError(f"Invalid --rep-ids: {args.rep_ids}")

    parent_path = args.parent.resolve()
    if not parent_path.is_file():
        raise FileNotFoundError(f"Parent checkpoint not found: {parent_path}")
    refresh_sha = _digest(Path(args.refresh_npz)) if args.refresh_npz else ""

    tag = validate_tag(args.tag)
    base_seed = args.seed
    if tag != "v2" and args.seed == SELFPLAY_SEED_BASE:
        base_seed = SELFPLAY_SEED_BASE + tag_seed_offset(tag)

    if args.smoke:
        cfg = RunConfig(
            tag=tag,
            smoke=True,
            parent_sha256=_digest(parent_path),
            generations=2,
            games_per_gen=12,
            active_games=6,
            full_sims=8,
            fast_sims=4,
            full_prob=0.50,
            dirichlet_eps=args.dirichlet_eps,
            dirichlet_alpha=args.dirichlet_alpha,
            forced_playout_k=args.forced_playout_k,
            rand_open_prob=args.rand_open_prob,
            rand_open_min=args.rand_open_min,
            rand_open_max=args.rand_open_max,
            policy_prune_eps=args.policy_prune_eps,
            chance_mode=args.chance_mode,
            fpu=args.fpu,
            min_ply=2,
            cap_per_game=16,
            game_weight_mode=args.game_weight_mode,
            draw_contempt=args.draw_contempt,
            value_mode=args.value_mode,
            value_blend=args.value_blend,
            td_lambda=args.td_lambda,
            fate_loss_weight=args.fate_loss_weight,
            batch_size=8,
            updates_per_gen=3,
            capacity=1000,
            recency_frac=args.recency_frac,
            refresh_npz=args.refresh_npz,
            refresh_sha256=refresh_sha,
            refresh_frac=args.refresh_frac if args.refresh_npz else 0.0,
            lr=args.lr,
            lr_min=args.lr_min,
            warmup_steps=min(args.warmup_steps, 2),
            eval_every=1,
            eval_pairs=2,
            eval_sims=4,
            eval_holdout=args.eval_holdout,
            replay_device=args.replay_device,
            exclusions_enabled=not args.no_exclusions,
            seed=base_seed,
        )
    else:
        cfg = RunConfig(
            tag=tag,
            smoke=False,
            parent_sha256=_digest(parent_path),
            generations=args.generations,
            games_per_gen=args.games_per_gen,
            active_games=args.active_games,
            full_sims=args.full_sims,
            fast_sims=args.fast_sims,
            full_prob=args.full_prob,
            dirichlet_eps=args.dirichlet_eps,
            dirichlet_alpha=args.dirichlet_alpha,
            forced_playout_k=args.forced_playout_k,
            rand_open_prob=args.rand_open_prob,
            rand_open_min=args.rand_open_min,
            rand_open_max=args.rand_open_max,
            policy_prune_eps=args.policy_prune_eps,
            temp_drop_ply=args.temp_drop_ply,
            temp_early=args.temp_early,
            temp_late=args.temp_late,
            chance_mode=args.chance_mode,
            fpu=args.fpu,
            c_puct=args.c_puct,
            score_weight=args.score_weight,
            min_ply=args.min_ply,
            cap_per_game=args.cap_per_game,
            game_weight_mode=args.game_weight_mode,
            draw_contempt=args.draw_contempt,
            value_mode=args.value_mode,
            value_blend=args.value_blend,
            td_lambda=args.td_lambda,
            fate_loss_weight=args.fate_loss_weight,
            batch_size=args.batch_size,
            updates_per_gen=args.updates_per_gen,
            capacity=args.capacity,
            recency_frac=args.recency_frac,
            refresh_npz=args.refresh_npz,
            refresh_sha256=refresh_sha,
            refresh_frac=args.refresh_frac if args.refresh_npz else 0.0,
            lr=args.lr,
            lr_min=args.lr_min,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            eval_every=args.eval_every,
            eval_pairs=args.eval_pairs,
            eval_sims=args.eval_sims,
            eval_holdout=args.eval_holdout,
            replay_device=args.replay_device,
            exclusions_enabled=not args.no_exclusions,
            seed=base_seed,
        )

    source_dir = ROOT / ("logs" if cfg.smoke else "data")
    if args.arena:
        run_arena(rep_ids, cfg, parent_path, args.arena_pairs, args.arena_p128)
        return

    import torch

    for rep in rep_ids:
        train_replicate(rep, cfg, parent_path, source_dir)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
