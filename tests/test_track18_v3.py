"""Unit tests for KataGo forced playouts, policy target pruning, scaled Dirichlet noise, and v3 tags."""
from __future__ import annotations

import ctypes
import inspect
import os
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from halali.constants import ACTION_SPACE_SIZE, OBS_SHAPE
from halali.fast_engine import CHalaliState
from colab_finish_verified import ARTIFACT
from scripts.online_track18_v2 import (
    SELFPLAY_SEED_BASE,
    build_parser,
    generation_seed,
    output_paths,
    tag_seed_offset,
    validate_tag,
)


def _find_mcts_so() -> Path:
    env_so = os.environ.get("FAST_MCTS_SO")
    if env_so:
        return Path(env_so)
    tmp_so = Path("/tmp/libfast_mcts_test.so")
    if tmp_so.is_file():
        return tmp_so
    return ROOT / "halali" / "libfast_mcts.so"


def _load_lib():
    so_path = _find_mcts_so()
    if not so_path.is_file():
        raise unittest.SkipTest(f"No compiled fast_mcts shared library found at {so_path}")
    lib = ctypes.CDLL(str(so_path))
    vp = ctypes.c_void_p
    sp = ctypes.POINTER(CHalaliState)
    fp = ctypes.POINTER(ctypes.c_float)
    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int32)

    lib.halali_state_size.argtypes = []
    lib.halali_state_size.restype = ctypes.c_int
    assert lib.halali_state_size() == ctypes.sizeof(CHalaliState)

    lib.halali_reset_belief.argtypes = [sp]
    lib.halali_reset_belief.restype = None

    lib.halali_reset.argtypes = [sp, ctypes.c_uint64]
    lib.halali_reset.restype = None

    lib.halali_step.argtypes = [sp, ctypes.c_int32]
    lib.halali_step.restype = ctypes.c_int

    lib.halali_get_legal_actions.argtypes = [sp, ip]
    lib.halali_get_legal_actions.restype = ctypes.c_int

    lib.mcts_batch_create.argtypes = [sp, ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_float]
    lib.mcts_batch_create.restype = vp
    lib.mcts_batch_destroy.argtypes = [vp]
    lib.mcts_batch_destroy.restype = None
    lib.mcts_batch_set_forced_playouts.argtypes = [vp, ctypes.c_float]
    lib.mcts_batch_set_forced_playouts.restype = None
    lib.mcts_batch_get_root_obs.argtypes = [vp, fp, ip]
    lib.mcts_batch_get_root_obs.restype = ctypes.c_int32
    lib.mcts_batch_expand_roots.argtypes = [
        vp, ip, ctypes.c_int32, fp, fp,
        ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_uint64,
    ]
    lib.mcts_batch_expand_roots.restype = None
    lib.mcts_batch_select_leaves.argtypes = [vp, ip, fp, ip]
    lib.mcts_batch_select_leaves.restype = ctypes.c_int32
    lib.mcts_batch_expand_and_backprop.argtypes = [vp, fp, fp]
    lib.mcts_batch_expand_and_backprop.restype = None
    lib.mcts_batch_get_results.argtypes = [vp, fp, fp]
    lib.mcts_batch_get_results.restype = None
    lib.mcts_batch_get_pruned_results.argtypes = [vp, fp, fp]
    lib.mcts_batch_get_pruned_results.restype = None
    lib.mcts_batch_get_root_stats.argtypes = [vp, ctypes.c_int32, ip, fp, fp, ip, dp, fp]
    lib.mcts_batch_get_root_stats.restype = ctypes.c_int32
    return lib


def _entropy(p: np.ndarray) -> float:
    q = p[p > 0.0].astype(np.float64)
    return float(-(q * np.log(q)).sum())


def _get_root_stats(lib, handle, tid=0):
    legal = np.empty(ACTION_SPACE_SIZE, dtype=np.int32)
    logits = np.empty(ACTION_SPACE_SIZE, dtype=np.float32)
    priors = np.empty(ACTION_SPACE_SIZE, dtype=np.float32)
    visits = np.empty(ACTION_SPACE_SIZE, dtype=np.int32)
    vsums = np.empty(ACTION_SPACE_SIZE, dtype=np.float64)
    raw_v = ctypes.c_float(0.0)
    n = int(
        lib.mcts_batch_get_root_stats(
            handle,
            tid,
            legal.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            priors.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            visits.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            vsums.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.byref(raw_v),
        )
    )
    return legal[:n], logits[:n], priors[:n], visits[:n], vsums[:n], float(raw_v.value)


def _run_single_search(
    lib,
    state: CHalaliState,
    num_sims: int,
    root_logits: np.ndarray,
    leaf_value_fn,
    *,
    forced_k: float = 0.0,
    call_set_forced: bool = False,
    add_noise: bool = True,
    dir_alpha: float = 0.3,
    dir_eps: float = 0.25,
    seed: int = 12345,
    c_puct: float = 1.5,
    fpu: float = 0.15,
):
    states = (CHalaliState * 1)(state)
    handle = lib.mcts_batch_create(states, 1, c_puct, fpu, 0.08)
    try:
        if call_set_forced or forced_k > 0.0:
            lib.mcts_batch_set_forced_playouts(handle, float(forced_k))
        obs = np.empty((1, *OBS_SHAPE), dtype=np.float32)
        ids = np.empty(1, dtype=np.int32)
        fp_obs = obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ip_ids = ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        n_active = int(lib.mcts_batch_get_root_obs(handle, fp_obs, ip_ids))
        assert n_active == 1

        p_root = np.ascontiguousarray(root_logits.reshape(1, ACTION_SPACE_SIZE), dtype=np.float32)
        v_root = np.array([0.0], dtype=np.float32)
        lib.mcts_batch_expand_roots(
            handle,
            ip_ids,
            1,
            p_root.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            v_root.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1 if add_noise else 0,
            float(dir_alpha),
            float(dir_eps),
            ctypes.c_uint64(seed),
        )
        root_legal, _, root_priors, _, _, _ = _get_root_stats(lib, handle, 0)
        root_action_set = {int(a): idx for idx, a in enumerate(root_legal)}

        null_ip = ctypes.POINTER(ctypes.c_int32)()
        uniform_logits = np.zeros((1, ACTION_SPACE_SIZE), dtype=np.float32)
        prev_visits = np.zeros(len(root_legal), dtype=np.int32)
        for _ in range(num_sims):
            m = int(lib.mcts_batch_select_leaves(handle, null_ip, fp_obs, ip_ids))
            if m > 0:
                # Inspect which root child was just selected by comparing visits after backprop?
                # Instead, read the root action via a quick child-value hook keyed by observation or sim.
                v_leaf = np.array([float(leaf_value_fn(obs[0], root_legal, root_priors, prev_visits, root_action_set))], dtype=np.float32)
                lib.mcts_batch_expand_and_backprop(
                    handle,
                    uniform_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    v_leaf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
            _, _, _, prev_visits, _, _ = _get_root_stats(lib, handle, 0)

        raw_pol = np.empty((1, ACTION_SPACE_SIZE), dtype=np.float32)
        raw_val = np.empty(1, dtype=np.float32)
        lib.mcts_batch_get_results(
            handle,
            raw_pol.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            raw_val.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        pruned_pol = np.empty((1, ACTION_SPACE_SIZE), dtype=np.float32)
        pruned_val = np.empty(1, dtype=np.float32)
        lib.mcts_batch_get_pruned_results(
            handle,
            pruned_pol.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pruned_val.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        legal, _, priors, visits, vsums, _ = _get_root_stats(lib, handle, 0)
        return dict(
            raw_pol=raw_pol[0],
            raw_val=float(raw_val[0]),
            pruned_pol=pruned_pol[0],
            pruned_val=float(pruned_val[0]),
            legal=legal,
            priors=priors,
            visits=visits,
            vsums=vsums,
        )
    finally:
        lib.mcts_batch_destroy(handle)


def _run_controlled_root_test(
    lib,
    state: CHalaliState,
    root_logits: np.ndarray,
    child_leaf_values: np.ndarray,
    num_sims: int,
    *,
    forced_k: float,
    add_noise: bool = True,
    dir_alpha: float = 0.3,
    dir_eps: float = 0.25,
    seed: int = 12345,
):
    """Run depth-1 root search where each root child receives its exact configured leaf value."""
    states = (CHalaliState * 1)(state)
    handle = lib.mcts_batch_create(states, 1, 1.5, 0.15, 0.08)
    try:
        lib.mcts_batch_set_forced_playouts(handle, float(forced_k))
        obs = np.empty((1, *OBS_SHAPE), dtype=np.float32)
        ids = np.empty(1, dtype=np.int32)
        fp_obs = obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ip_ids = ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        assert int(lib.mcts_batch_get_root_obs(handle, fp_obs, ip_ids)) == 1
        p_root = np.ascontiguousarray(root_logits.reshape(1, ACTION_SPACE_SIZE), dtype=np.float32)
        v_root = np.array([0.0], dtype=np.float32)
        lib.mcts_batch_expand_roots(
            handle, ip_ids, 1,
            p_root.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            v_root.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            1 if add_noise else 0,
            float(dir_alpha), float(dir_eps), ctypes.c_uint64(seed),
        )
        legal, _, priors, _, _, _ = _get_root_stats(lib, handle, 0)
        n = len(legal)
        assert len(child_leaf_values) == n

        # First give every legal move 1 forced visit? No — use real PUCT selection by
        # measuring which child index PUCT itself chooses, matching C++ select_action_idx_puct.
        v_leaf_logits = np.zeros((1, ACTION_SPACE_SIZE), dtype=np.float32)
        visits = np.zeros(n, dtype=np.int32)
        vsums = np.zeros(n, dtype=np.float64)
        total_v = 0
        null_ip = ctypes.POINTER(ctypes.c_int32)()
        for _ in range(num_sims):
            # Predict which root child C++ select_action_idx_puct picks so we return that child's Q.
            parent_v = (vsums.sum() / total_v) if total_v > 0 else 0.0
            fpu = parent_v - 0.15
            sqrt_n = np.sqrt(total_v + 1.0)
            best_i = 0
            best_sc = -1e30
            for i in range(n):
                vi = int(visits[i])
                q = (vsums[i] / vi) if vi > 0 else fpu
                u = 1.5 * float(priors[i]) * (sqrt_n / (1.0 + vi))
                sc = q + u
                if add_noise and forced_k > 0.0 and vi > 0:
                    nf = int(np.floor(np.sqrt(forced_k * float(priors[i]) * float(total_v))))
                    if vi < nf:
                        sc += 1e9
                if sc > best_sc:
                    best_sc = sc
                    best_i = i
            m = int(lib.mcts_batch_select_leaves(handle, null_ip, fp_obs, ip_ids))
            if m > 0:
                # obs[0, 17, 0, 0] > 0 iff PLAYER_BLUE is to move; sign value from leaf player's perspective.
                leaf_is_root_player = (obs[0, 17, 0, 0] > 0.0) == (state.current_player == 0)
                lv = float(child_leaf_values[best_i] if leaf_is_root_player else -child_leaf_values[best_i])
                v_arr = np.array([lv], dtype=np.float32)
                lib.mcts_batch_expand_and_backprop(
                    handle,
                    v_leaf_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    v_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
            _, _, _, new_visits, new_vsums, _ = _get_root_stats(lib, handle, 0)
            delta = new_visits - visits
            if delta.sum() == 1:
                chosen = int(np.argmax(delta))
                # Sanity check prediction matches C++ only on first visit to each root child (depth=1).
                if visits[chosen] == 0:
                    assert chosen == best_i, f"Mismatch: pred={best_i} actual={chosen}"
            visits = new_visits
            vsums = new_vsums
            total_v = int(visits.sum())

        raw_pol = np.empty((1, ACTION_SPACE_SIZE), dtype=np.float32)
        raw_val = np.empty(1, dtype=np.float32)
        pruned_pol = np.empty((1, ACTION_SPACE_SIZE), dtype=np.float32)
        pruned_val = np.empty(1, dtype=np.float32)
        lib.mcts_batch_get_results(
            handle,
            raw_pol.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            raw_val.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        lib.mcts_batch_get_pruned_results(
            handle,
            pruned_pol.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pruned_val.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return dict(
            raw_pol=raw_pol[0],
            raw_val=float(raw_val[0]),
            pruned_pol=pruned_pol[0],
            pruned_val=float(pruned_val[0]),
            legal=legal,
            priors=priors,
            visits=visits,
            vsums=vsums,
        )
    finally:
        lib.mcts_batch_destroy(handle)


def _initial_belief_state(lib) -> CHalaliState:
    s = CHalaliState()
    lib.halali_reset_belief(ctypes.byref(s))
    return s


def _midgame_state(lib, seed: int = 42, plies: int = 20) -> CHalaliState:
    s = CHalaliState()
    lib.halali_reset(ctypes.byref(s), ctypes.c_uint64(seed))
    rng = np.random.default_rng(seed)
    buf = np.empty(ACTION_SPACE_SIZE, dtype=np.int32)
    for _ in range(plies):
        if s.done:
            break
        n = int(lib.halali_get_legal_actions(ctypes.byref(s), buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))))
        if n <= 0:
            break
        lib.halali_step(ctypes.byref(s), int(buf[int(rng.integers(n))]))
    return s


class TestKataGoForcedPlayouts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = _load_lib()

    def test_k0_pruned_matches_raw_bit_for_bit(self):
        s = _initial_belief_state(self.lib)
        logits = np.linspace(-1.0, 2.0, ACTION_SPACE_SIZE, dtype=np.float32)
        for call_set in (False, True):
            res = _run_single_search(
                self.lib, s, 64, logits, lambda *_: 0.0,
                forced_k=0.0, call_set_forced=call_set, add_noise=True, dir_alpha=0.3, dir_eps=0.25,
            )
            np.testing.assert_array_equal(res["pruned_pol"], res["raw_pol"])
            self.assertEqual(res["pruned_val"], res["raw_val"])

    def test_no_noise_disables_forced_playouts_and_pruning(self):
        s = _initial_belief_state(self.lib)
        logits = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
        logits[0] = 2.0
        res_k0 = _run_single_search(
            self.lib, s, 64, logits, lambda *_: -0.3,
            forced_k=0.0, add_noise=False, seed=7,
        )
        res_k2 = _run_single_search(
            self.lib, s, 64, logits, lambda *_: -0.3,
            forced_k=2.0, add_noise=False, seed=7,
        )
        np.testing.assert_array_equal(res_k0["raw_pol"], res_k2["raw_pol"])
        np.testing.assert_array_equal(res_k2["pruned_pol"], res_k2["raw_pol"])
        self.assertEqual(res_k0["raw_val"], res_k2["raw_val"])

    def test_forced_playouts_boost_and_pruning_removes_noise_visits(self):
        s = _initial_belief_state(self.lib)
        legal = np.empty(ACTION_SPACE_SIZE, dtype=np.int32)
        n = int(self.lib.halali_get_legal_actions(ctypes.byref(s), legal.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))))
        legal = legal[:n]
        self.assertGreater(n, 10)

        logits = np.full(ACTION_SPACE_SIZE, -2.0, dtype=np.float32)
        logits[legal[0]] = 3.0
        for idx in range(1, 6):
            logits[legal[idx]] = 0.2

        # Best move gets +0.5; all other moves are bad (-0.8).
        child_q = np.full(n, -0.8, dtype=np.float32)
        child_q[0] = 0.5

        res_k0 = _run_controlled_root_test(
            self.lib, s, logits, child_q, num_sims=128,
            forced_k=0.0, add_noise=True, dir_alpha=-10.83, dir_eps=0.25, seed=99,
        )
        res_k2 = _run_controlled_root_test(
            self.lib, s, logits, child_q, num_sims=128,
            forced_k=2.0, add_noise=True, dir_alpha=-10.83, dir_eps=0.25, seed=99,
        )
        # Same root priors (same seed + dir_alpha).
        np.testing.assert_array_equal(res_k0["priors"], res_k2["priors"])

        # Forced playouts must strictly boost visits on visited forced moves.
        total_v_k2 = float(res_k2["visits"].sum())
        forced_targets = np.floor(np.sqrt(2.0 * res_k2["priors"].astype(np.float64) * total_v_k2)).astype(np.int32)
        self.assertGreater(int(res_k2["visits"][1:6].sum()), int(res_k0["visits"][1:6].sum()))
        for j in range(1, n):
            if res_k2["visits"][j] > 0 and forced_targets[j] > 0:
                self.assertGreaterEqual(int(res_k2["visits"][j]), int(forced_targets[j]) - 1)

        # Pruning must strictly lower entropy and zero out bad low-Q forced moves.
        pruned = res_k2["pruned_pol"]
        raw = res_k2["raw_pol"]
        self.assertTrue(np.isfinite(pruned).all())
        self.assertTrue((pruned >= 0.0).all())
        self.assertAlmostEqual(float(pruned.sum()), 1.0, places=5)
        self.assertLess(_entropy(pruned), _entropy(raw))
        zeroed_bad = int((pruned[legal[1:]] == 0.0).sum())
        raw_nonzero_bad = int((raw[legal[1:]] > 0.0).sum())
        self.assertGreater(raw_nonzero_bad, 0)
        self.assertGreater(zeroed_bad, int((raw[legal[1:]] == 0.0).sum()))

        # Illegal moves stay strictly zero.
        mask = np.ones(ACTION_SPACE_SIZE, dtype=bool)
        mask[legal] = False
        self.assertEqual(float(pruned[mask].sum()), 0.0)

    def test_pruning_preserves_genuine_high_q_discovery(self):
        s = _initial_belief_state(self.lib)
        legal = np.empty(ACTION_SPACE_SIZE, dtype=np.int32)
        n = int(self.lib.halali_get_legal_actions(ctypes.byref(s), legal.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))))
        legal = legal[:n]

        logits = np.full(ACTION_SPACE_SIZE, -2.5, dtype=np.float32)
        logits[legal[0]] = 2.5   # strong prior, mediocre Q
        logits[legal[3]] = -0.2  # lower prior, genuinely winning Q

        child_q = np.full(n, -0.5, dtype=np.float32)
        child_q[0] = 0.05
        child_q[3] = 0.90

        res = _run_controlled_root_test(
            self.lib, s, logits, child_q, num_sims=128,
            forced_k=2.0, add_noise=True, dir_alpha=-10.83, dir_eps=0.25, seed=123,
        )
        # Move legal[3] must be discovered and NOT pruned (its pruned mass >= raw mass as noise visits drop).
        self.assertGreater(int(res["visits"][3]), 2)
        self.assertGreater(float(res["pruned_pol"][legal[3]]), 0.05)
        self.assertGreaterEqual(float(res["pruned_pol"][legal[3]]), float(res["raw_pol"][legal[3]]))
        # Bad moves must be pruned back relative to raw.
        self.assertLessEqual(float(res["pruned_pol"][legal[1]]), float(res["raw_pol"][legal[1]]) + 1e-6)

    def test_negative_dirichlet_alpha_scales_cleanly(self):
        for s in (_initial_belief_state(self.lib), _midgame_state(self.lib, seed=77, plies=24)):
            legal = np.empty(ACTION_SPACE_SIZE, dtype=np.int32)
            n = int(self.lib.halali_get_legal_actions(ctypes.byref(s), legal.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))))
            if n <= 1:
                continue
            logits = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
            res_neg = _run_single_search(
                self.lib, s, 4, logits, lambda *_: 0.0,
                add_noise=True, dir_alpha=-10.83, dir_eps=0.25, seed=555,
            )
            eff = max(0.03, 10.83 / float(n))
            res_pos = _run_single_search(
                self.lib, s, 4, logits, lambda *_: 0.0,
                add_noise=True, dir_alpha=eff, dir_eps=0.25, seed=555,
            )
            self.assertTrue(np.isfinite(res_neg["priors"]).all())
            self.assertTrue((res_neg["priors"] >= 0.0).all())
            self.assertAlmostEqual(float(res_neg["priors"].sum()), 1.0, places=5)
            np.testing.assert_allclose(res_neg["priors"], res_pos["priors"], rtol=0.0, atol=1e-7)

            # Tiny negative alpha must clamp to 0.03 cleanly without NaNs/zeros.
            res_clamp = _run_single_search(
                self.lib, s, 4, logits, lambda *_: 0.0,
                add_noise=True, dir_alpha=-0.01, dir_eps=0.25, seed=555,
            )
            res_003 = _run_single_search(
                self.lib, s, 4, logits, lambda *_: 0.0,
                add_noise=True, dir_alpha=0.03, dir_eps=0.25, seed=555,
            )
            self.assertTrue(np.isfinite(res_clamp["priors"]).all())
            self.assertAlmostEqual(float(res_clamp["priors"].sum()), 1.0, places=5)
            np.testing.assert_allclose(res_clamp["priors"], res_003["priors"], rtol=0.0, atol=1e-7)


class TestFastBatchedChanceMCTSApi(unittest.TestCase):
    def test_defaults_backward_compatible(self):
        try:
            from agents.fast_neural_mcts import FastBatchedChanceMCTS
        except ModuleNotFoundError as exc:
            self.skipTest(f"Optional dependency missing locally: {exc}")

        init_sig = inspect.signature(FastBatchedChanceMCTS.__init__)
        self.assertEqual(init_sig.parameters["forced_playout_k"].default, 0.0)
        search_sig = inspect.signature(FastBatchedChanceMCTS.search_puct_batch)
        self.assertIs(search_sig.parameters["return_pruned"].default, False)


class TestTrack18V3Pipeline(unittest.TestCase):
    def test_v3_paths_match_artifact_regex_and_v2_unchanged(self):
        v2_paths = output_paths(0, smoke=False, generations=8)
        self.assertEqual(v2_paths["model"].name, "track18_v2_0.pt")
        self.assertEqual(v2_paths["arena"].name, "track18_v2_games.json")
        self.assertEqual(generation_seed(0, 0), SELFPLAY_SEED_BASE)
        self.assertEqual(tag_seed_offset("v2"), 0)

        v3_paths = output_paths(0, smoke=False, generations=8, tag="v3")
        all_paths = [
            v3_paths["model"],
            v3_paths["resume"],
            v3_paths["report"],
            v3_paths["arena"],
            *v3_paths["generations"],
        ]
        self.assertEqual(v3_paths["model"].name, "track18_v3_0.pt")
        self.assertEqual(v3_paths["resume"].name, "track18_v3_0_resume.pt")
        self.assertEqual(v3_paths["report"].name, "track18_v3_0.json")
        self.assertEqual(v3_paths["arena"].name, "track18_v3_games.json")
        self.assertEqual(v3_paths["generations"][3].name, "track18_v3_0_3.npz")
        for p in all_paths:
            rel = p.relative_to(ROOT).as_posix()
            self.assertIsNotNone(ARTIFACT.fullmatch(rel), f"Path does not match ARTIFACT regex: {rel}")

    def test_v3_seeds_disjoint_from_v2(self):
        self.assertGreaterEqual(tag_seed_offset("v3"), 1_000_000)
        v2_seeds = {generation_seed(r, g, tag="v2") for r in range(3) for g in range(16)}
        v3_seeds = {generation_seed(r, g, tag="v3") for r in range(3) for g in range(16)}
        self.assertTrue(v2_seeds.isdisjoint(v3_seeds))
        self.assertEqual(generation_seed(0, 0, tag="v3"), generation_seed(0, 0, tag="v3"))

    def test_validate_tag_rejects_invalid(self):
        for bad in ("", "bad/tag", "a b", "../x"):
            with self.assertRaises(ValueError):
                validate_tag(bad)

    def test_parser_accepts_v3_flags(self):
        args = build_parser().parse_args([
            "--tag", "v3",
            "--forced-playout-k", "2.0",
            "--dirichlet-alpha", "-10.83",
            "--eval-holdout",
        ])
        self.assertEqual(args.tag, "v3")
        self.assertEqual(args.forced_playout_k, 2.0)
        self.assertAlmostEqual(args.dirichlet_alpha, -10.83)
        self.assertTrue(args.eval_holdout)


if __name__ == "__main__":
    unittest.main()
