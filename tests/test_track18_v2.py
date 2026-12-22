"""Unit tests for Track 18 chance-mode evaluation and online_track18_v2 pipeline.

Run on Colab (or any env with numpy/torch/pytest):
    pytest tests/test_track18_v2.py -v
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import eval_chance_track18 as ec
from scripts import online_track18_v2 as v2

# Extract ARTIFACT regex from colab_finish_verified.py when present locally, else use exact copy.
import ast as _ast
_FINISH_PATH = ROOT / "scripts/colab_finish_verified.py"
if _FINISH_PATH.is_file():
    _FINISH_SRC = _FINISH_PATH.read_text()
    _ARTIFACT_MATCH = re.search(r"ARTIFACT = re\.compile\(\s*(.*?),\s*re\.ASCII\s*\)", _FINISH_SRC, re.S)
    assert _ARTIFACT_MATCH is not None
    ARTIFACT_RE = re.compile(_ast.literal_eval("(" + _ARTIFACT_MATCH.group(1) + ")"), re.ASCII)
else:
    ARTIFACT_RE = re.compile(
        r"(checkpoints/track18_[\w.-]+\.pt|data/track18_[\w.-]+\.npz|"
        r"experiments/track18_[\w.-]+\.json)", re.ASCII
    )


# ---------------------------------------------------------------------------
# eval_chance_track18 tests
# ---------------------------------------------------------------------------

class _FakeLib:
    def __init__(self):
        self.calls = []

    def mcts_chance_mode(self):
        mode = os.environ.get(ec.ENV_KEY, "baseline")
        val = ec.MODE_IDS.get(mode, 0)
        self.calls.append((mode, val))
        return val


class _FakeSearch:
    def __init__(self, fpu_reduction: float, fail: bool = False):
        self.lib = _FakeLib()
        self.fpu_reduction = fpu_reduction
        self.fail = fail
        self.observed_modes = []

    def search_puct_batch(self, *args, **kwargs):
        self.observed_modes.append(self.lib.mcts_chance_mode())
        if self.fail:
            raise RuntimeError("boom")
        return ["ok"], [0.0]


def test_chance_mode_search_switches_and_restores(monkeypatch):
    monkeypatch.delenv(ec.ENV_KEY, raising=False)
    a = ec.ChanceModeSearch(_FakeSearch(0.15), "mixed", 0.15)
    b = ec.ChanceModeSearch(_FakeSearch(0.15), "randomized", 0.15)
    c = ec.ChanceModeSearch(_FakeSearch(0.075), "baseline", 0.075)

    assert a.search_puct_batch() == (["ok"], [0.0])
    assert ec.ENV_KEY not in os.environ
    assert b.search_puct_batch() == (["ok"], [0.0])
    assert ec.ENV_KEY not in os.environ
    assert c.search_puct_batch() == (["ok"], [0.0])
    assert ec.ENV_KEY not in os.environ

    assert a.base.observed_modes == [ec.MODE_IDS["mixed"]]
    assert b.base.observed_modes == [ec.MODE_IDS["randomized"]]
    assert c.base.observed_modes == [ec.MODE_IDS["baseline"]]

    # Restores prior value even on exception.
    monkeypatch.setenv(ec.ENV_KEY, "grouped")
    failing = ec.ChanceModeSearch(_FakeSearch(0.15, fail=True), "mixed", 0.15)
    with pytest.raises(RuntimeError, match="boom"):
        failing.search_puct_batch()
    assert os.environ[ec.ENV_KEY] == "grouped"


def test_chance_mode_search_rejects_fpu_or_mode_mismatch(monkeypatch):
    with pytest.raises(RuntimeError, match="fpu_reduction"):
        ec.ChanceModeSearch(_FakeSearch(0.15), "baseline", 0.075).search_puct_batch()

    bad = _FakeSearch(0.15)
    bad.lib.mcts_chance_mode = lambda: 99
    with pytest.raises(RuntimeError, match="mapped to 99"):
        ec.ChanceModeSearch(bad, "mixed", 0.15).search_puct_batch()


def test_eval_chance_specs_and_seed_hygiene():
    prod = ec.build_specs(smoke=False)
    assert len(prod) == 6
    by_budget = {}
    for s in prod:
        by_budget.setdefault(s["sims"], []).append(s)
    assert set(by_budget) == {64, 128}
    assert {s["seed"] for s in by_budget[64]} == {23_100_001}
    assert {s["seed"] for s in by_budget[128]} == {23_200_001}
    for sims, rows in by_budget.items():
        assert len(rows) == 3
        assert {r["pairs"] for r in rows} == {128}
        assert {r["a_mode"] for r in rows} == {"mixed", "randomized", "baseline"}
        assert {r["b_mode"] for r in rows} == {"baseline"}
        assert {r["b_fpu"] for r in rows} == {0.15}
        assert any(r["a_fpu"] == 0.075 for r in rows)

    smoke = ec.build_specs(smoke=True)
    assert len(smoke) == 3
    assert {s["pairs"] for s in smoke} == {2}
    assert {s["sims"] for s in smoke} == {4}

    with pytest.raises(ValueError, match="overlaps earlier Track 18"):
        ec.validate_seed_ranges([
            dict(a="x", b="y", seed=20_000_001, pairs=10, sims=64, group="g", replicate=0)
        ])


def test_eval_chance_live_cpp_switching_if_built(monkeypatch):
    so = ROOT / "halali/libfast_mcts.so"
    if not so.exists():
        pytest.skip("halali/libfast_mcts.so not compiled locally")
    from agents.fast_neural_mcts import load_fast_mcts_lib

    lib = ec.configure_chance_mode_lib(load_fast_mcts_lib())
    monkeypatch.delenv(ec.ENV_KEY, raising=False)
    for mode, expected in ec.MODE_IDS.items():
        monkeypatch.setenv(ec.ENV_KEY, mode)
        assert int(lib.mcts_chance_mode()) == expected


# ---------------------------------------------------------------------------
# online_track18_v2 tests
# ---------------------------------------------------------------------------

def test_rolling_game_queue_straggler_and_exactness():
    rng = np.random.default_rng(123)
    num_games = 50
    active_slots = 8
    lengths = rng.integers(5, 40, size=num_games).tolist()
    lengths[0] = 1000  # extreme straggler in slot 0

    q = v2.RollingGameQueue(num_games=num_games, active_slots=active_slots, seed_start=25_000_001)
    remaining = {gid: lengths[gid] for gid, _ in q.active}
    seen_seeds = {gid: seed for gid, seed in q.active}
    max_active = len(q.active)
    assert len(q.active) == active_slots

    steps = 0
    while not q.done:
        assert len(q.active) <= active_slots
        if q.started_count < num_games:
            assert len(q.active) == active_slots
        finished = []
        for gid, _ in q.active:
            remaining[gid] -= 1
            if remaining[gid] == 0:
                finished.append(gid)
        spawned = q.finish(finished)
        for gid, seed in spawned:
            assert gid not in seen_seeds
            assert seed == 25_000_001 + gid
            seen_seeds[gid] = seed
            remaining[gid] = lengths[gid]
        max_active = max(max_active, len(q.active))
        steps += 1
        assert steps <= 1200

    assert max_active == active_slots
    assert len(q.completed) == num_games
    assert set(q.completed) == set(range(num_games))
    assert len(set(seen_seeds.values())) == num_games
    # Straggler should NOT block the other 49 games from completing earlier.
    assert q.completed[-1] == 0


def test_tile_fate_matches_az_trainer_semantics():
    from halali.constants import BOARD_SIZE, CENTER_SQ, DC, DR, NUM_SQUARES, PLAYER_BLUE, decode_action
    from halali.fast_engine import FastHalaliEngine

    rng = np.random.default_rng(7)
    for seed in (101, 202, 303):
        env = FastHalaliEngine(seed=seed)
        tb, tf = v2.init_tile_tracker()
        tb_ref = np.full(NUM_SQUARES, -1, dtype=np.int8)
        tid = 0
        for sq in range(NUM_SQUARES):
            if sq != CENTER_SQ:
                tb_ref[sq] = tid
                tid += 1
        tf_ref = np.zeros(48, dtype=np.uint8)
        snaps = []

        while not env.done and env.ply_count < 250:
            legal = env.get_legal_actions()
            act = int(rng.choice(legal))
            p = env.current_player
            snaps.append((p, tb.copy(), tb_ref.copy()))

            v2.update_tile_tracker(tb, tf, act, p)
            is_flip, r, c, d, dist = decode_action(act)
            if not is_flip:
                src_sq = r * BOARD_SIZE + c
                mover_tid = int(tb_ref[src_sq])
                nr, nc = r + DR[d] * dist, c + DC[d] * dist
                tb_ref[src_sq] = -1
                if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
                    if mover_tid >= 0:
                        tf_ref[mover_tid] = 3
                else:
                    dst_sq = nr * BOARD_SIZE + nc
                    victim_tid = int(tb_ref[dst_sq])
                    if victim_tid >= 0:
                        tf_ref[victim_tid] = 1 if p == PLAYER_BLUE else 2
                    tb_ref[dst_sq] = mover_tid

            np.testing.assert_array_equal(tb, tb_ref)
            np.testing.assert_array_equal(tf, tf_ref)
            env.step(act)

        fates_brown_ref = np.where(tf_ref == 1, 2, np.where(tf_ref == 2, 1, tf_ref)).astype(np.uint8)
        for p, s_tb, s_tb_ref in snaps:
            fg = v2.build_fate_grid(s_tb, tf, p)
            lut = tf_ref if p == PLAYER_BLUE else fates_brown_ref
            fg_ref = np.zeros(NUM_SQUARES, dtype=np.uint8)
            occ = s_tb_ref >= 0
            fg_ref[occ] = lut[s_tb_ref[occ]]
            np.testing.assert_array_equal(fg, fg_ref.reshape(BOARD_SIZE, BOARD_SIZE))
            assert set(np.unique(fg)).issubset({0, 1, 2, 3})


def test_d4_symmetry_equivariance_obs_policy_fate():
    from halali.engine import (
        SYM_ACT_MAP,
        SYM_OBS_MAP,
        _spatial_transform_2d,
        transform_obs_batch,
        transform_policy_batch,
    )
    from halali.fast_engine import FastHalaliEngine
    from training.az_trainer import transform_grid_batch

    grid_map_np = v2.build_grid_sym_tables()
    np.testing.assert_array_equal(grid_map_np, SYM_OBS_MAP[:, :49])

    # Test on synthetic non-symmetric 49-square fate grid + real engine obs/mask across ALL 8 symmetries.
    rng = np.random.default_rng(42)
    env = FastHalaliEngine(seed=555)
    for _ in range(18):
        legal = env.get_legal_actions()
        env.step(int(rng.choice(legal)))
    obs = env.to_belief_state().encode_obs()[None]  # (1, 36, 7, 7)
    mask = env.to_belief_state().get_legal_mask()[None]
    fate = rng.integers(0, 4, size=(1, 7, 7), dtype=np.uint8)
    # Place unique sentinel marker on each square via obs plane 0 comparison
    marker = np.arange(49, dtype=np.float32).reshape(7, 7)

    obs_map_t = torch.as_tensor(SYM_OBS_MAP, dtype=torch.long)
    act_map_t = torch.as_tensor(SYM_ACT_MAP, dtype=torch.long)
    grid_map_t = torch.as_tensor(grid_map_np, dtype=torch.long)

    for sym in range(8):
        syms = np.array([sym], dtype=np.int64)
        obs_np = transform_obs_batch(obs, syms)
        mask_np = transform_policy_batch(mask, syms)
        fate_v2 = v2.transform_fate_batch(fate, syms)
        fate_az = transform_grid_batch(fate, syms)
        fate_ref = _spatial_transform_2d(fate[0], sym)[None]
        marker_t = _spatial_transform_2d(marker, sym)

        np.testing.assert_array_equal(fate_v2, fate_az)
        np.testing.assert_array_equal(fate_v2, fate_ref)

        # Torch gather parity (exact code path used inside compute_v2_loss).
        sym_t = torch.tensor([sym], dtype=torch.long)
        obs_torch = torch.from_numpy(obs).flatten(1).gather(1, obs_map_t[sym_t]).view(1, 36, 7, 7)
        mask_torch = torch.from_numpy(mask).gather(1, act_map_t[sym_t])
        fate_torch = torch.from_numpy(fate).long().reshape(1, 49).gather(1, grid_map_t[sym_t]).reshape(1, 7, 7)
        marker_torch = torch.from_numpy(marker).reshape(1, 49).gather(1, grid_map_t[sym_t]).reshape(7, 7)

        np.testing.assert_array_equal(obs_torch.numpy(), obs_np)
        np.testing.assert_array_equal(mask_torch.numpy(), mask_np)
        np.testing.assert_array_equal(fate_torch.numpy(), fate_ref)
        np.testing.assert_array_equal(marker_torch.numpy(), marker_t)


def test_draw_contempt_consistency():
    wdl_soft, term_v = v2.draw_contempt_targets_np([0, 1, 2], draw_contempt=0.25)
    # P(Win) - P(Loss) under soft WDL target MUST equal term_v for all outcomes!
    expected_v = wdl_soft[:, 2] - wdl_soft[:, 0]
    np.testing.assert_allclose(expected_v, term_v, atol=1e-7)
    np.testing.assert_allclose(wdl_soft[1], [0.25, 0.75, 0.0], atol=1e-7)
    assert term_v[1] == pytest.approx(-0.25)


def test_td_returns_sign_alternation_and_odd_random_opening():
    roots = np.array([0.2, -0.4, 0.6, 0.1], dtype=np.float64)
    terminal_blue = 0.8

    for start_player in (0, 1):
        signs = np.where((np.arange(len(roots)) + start_player) % 2 == 0, 1.0, -1.0)
        # lambda = 1 -> pure alternating terminal return
        np.testing.assert_allclose(
            v2.td_returns(roots, terminal_blue, 1.0, start_player=start_player),
            signs * terminal_blue,
        )
        # lambda = 0 -> 1-step negated next root, terminal at last ply
        expected_0 = np.append(-roots[1:], signs[-1] * terminal_blue)
        np.testing.assert_allclose(
            v2.td_returns(roots, terminal_blue, 0.0, start_player=start_player),
            expected_0,
        )
        # lambda = 0.7 -> strict recursive check
        td = v2.td_returns(roots, terminal_blue, 0.7, start_player=start_player)
        for t in range(len(roots) - 1):
            assert td[t] == pytest.approx(-(0.3 * roots[t + 1] + 0.7 * td[t + 1]))


def test_prune_policy_and_game_weights():
    pol = np.zeros(v2.ACTION_SPACE_SIZE, dtype=np.float32)
    legal = np.array([0, 5, 10, 20], dtype=np.int64)
    pol[legal] = [0.70, 0.28, 0.015, 0.005]
    pruned = v2.prune_policy(pol, legal, eps=0.015)
    assert pruned[20] == 0.0
    assert pruned.sum() == pytest.approx(1.0)
    assert pruned[~np.isin(np.arange(len(pol)), legal)].sum() == 0.0

    # Straggler weighting
    ids = np.r_[np.zeros(256, dtype=np.int32), np.ones(64, dtype=np.int32)]
    w = v2.compute_game_weights(ids, mode="inv_sqrt")
    assert float(w.mean()) == pytest.approx(1.0, abs=1e-6)
    ratio = w[:256].sum() / w[256:].sum()
    assert ratio == pytest.approx(np.sqrt(256 / 64), abs=1e-5)


def test_recency_batch_sampler_math():
    assert v2.plan_batch_counts(512, 1000, 0, 0, 0.35, 0.0) == (512, 0, 0)
    assert v2.plan_batch_counts(512, 1000, 5000, 0, 0.35, 0.0) == (179, 333, 0)
    assert v2.plan_batch_counts(512, 1000, 5000, 2000, 0.35, 0.20) == (144, 266, 102)
    assert v2.plan_batch_counts(512, 1000, 0, 2000, 0.35, 0.25) == (384, 0, 128)
    assert v2.plan_batch_counts(512, 1000, 5000, 0, 0.0, 0.0) == (0, 512, 0)
    assert v2.plan_batch_counts(512, 1000, 5000, 0, 1.0, 0.0) == (512, 0, 0)

    rng = np.random.default_rng(11)
    new_pool = np.arange(0, 100)
    old_pool = np.arange(100, 600)
    ref_pool = np.arange(600, 900)
    ix = v2.sample_recency_indices(rng, new_pool, old_pool, ref_pool, 512, 0.35, 0.20)
    assert len(ix) == 512
    assert int((ix < 100).sum()) == 144
    assert int(((ix >= 100) & (ix < 600)).sum()) == 266
    assert int((ix >= 600).sum()) == 102


def test_artifact_regex_matches_all_outputs_and_seeds_disjoint():
    paths = v2.output_paths(rep=0, smoke=False, generations=8)
    rel_paths = [
        paths["model"].relative_to(ROOT).as_posix(),
        paths["resume"].relative_to(ROOT).as_posix(),
        paths["report"].relative_to(ROOT).as_posix(),
        paths["arena"].relative_to(ROOT).as_posix(),
        *[p.relative_to(ROOT).as_posix() for p in paths["generations"]],
        ec.output_path(smoke=False).relative_to(ROOT).as_posix(),
    ]
    for rel in rel_paths:
        assert ARTIFACT_RE.fullmatch(rel), f"Artifact does not match colab_finish_verified.ARTIFACT: {rel}"

    # Verify disjoint seed blocks across all Track 18 phases.
    blocks = [
        (18_000_000, 22_999_999),  # earlier Track 18
        (23_100_001, 23_200_128),  # eval_chance_track18
        (v2.TUNE_EVAL_SEED_BASE, v2.TUNE_EVAL_SEED_BASE + 99_999),
        (v2.FINAL_EVAL_P64_SEED_BASE, v2.FINAL_EVAL_P64_SEED_BASE + 99_999),
        (v2.FINAL_EVAL_P128_SEED_BASE, v2.FINAL_EVAL_P128_SEED_BASE + 99_999),
        (v2.SELFPLAY_SEED_BASE, v2.SELFPLAY_SEED_BASE + 999_999),
    ]
    for i in range(len(blocks)):
        for j in range(i + 1, len(blocks)):
            a0, a1 = blocks[i]
            b0, b1 = blocks[j]
            assert a1 < b0 or b1 < a0, f"Seed block overlap: {blocks[i]} vs {blocks[j]}"
