"""Ultra-fast C++-backed Batched Chance-Node MCTS (PUCT + Gumbel AlphaZero) for GPU self-play & eval.

Drop-in compatible with `BatchedChanceMCTS` in `agents/neural_mcts.py`, executing
all tree traversal, ChanceNode selection, HalaliState stepping, obs encoding, and
backpropagation in `-O3` C++17 while batching leaf evaluations on the GPU in FP16.
"""

from __future__ import annotations

import ctypes
import math
import os
from typing import Callable, List, Optional, Tuple
import numpy as np
import torch

from agents.neural_mcts import _combined_value, _sigma_q
from halali.constants import ACTION_SPACE_SIZE, OBS_SHAPE
from halali.fast_engine import CHalaliState, FastHalaliEngine

_MCTS_LIB: Optional[ctypes.CDLL] = None
_DEFAULT_MCTS_SO = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "halali", "libfast_mcts.so"
)


def load_fast_mcts_lib(so_path: str = _DEFAULT_MCTS_SO) -> ctypes.CDLL:
    global _MCTS_LIB
    if _MCTS_LIB is not None and so_path == _DEFAULT_MCTS_SO:
        return _MCTS_LIB
    if not os.path.exists(so_path):
        raise FileNotFoundError(
            f"libfast_mcts.so not found at {so_path}. "
            "Compile with: g++ -O3 -std=c++17 -shared -fPIC halali/fast_mcts.cpp -o halali/libfast_mcts.so"
        )
    lib = ctypes.CDLL(so_path)
    vp = ctypes.c_void_p
    sp = ctypes.POINTER(CHalaliState)
    fp = ctypes.POINTER(ctypes.c_float)
    dp = ctypes.POINTER(ctypes.c_double)
    ip = ctypes.POINTER(ctypes.c_int32)

    lib.mcts_batch_create.argtypes = [sp, ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_float]
    lib.mcts_batch_create.restype = vp

    lib.mcts_batch_destroy.argtypes = [vp]
    lib.mcts_batch_destroy.restype = None

    lib.mcts_batch_get_root_obs.argtypes = [vp, fp, ip]
    lib.mcts_batch_get_root_obs.restype = ctypes.c_int32

    lib.mcts_batch_expand_roots.argtypes = [
        vp, ip, ctypes.c_int32, fp, fp,
        ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_uint64,
    ]
    lib.mcts_batch_expand_roots.restype = None

    lib.mcts_batch_select_leaves.argtypes = [vp, ip, fp, ip]
    lib.mcts_batch_select_leaves.restype = ctypes.c_int32
    if hasattr(lib, "mcts_batch_select_leaves_budgeted"):
        lib.mcts_batch_select_leaves_budgeted.argtypes = [vp, ip, ctypes.c_int32, fp, ip]
        lib.mcts_batch_select_leaves_budgeted.restype = ctypes.c_int32

    lib.mcts_batch_expand_and_backprop.argtypes = [vp, fp, fp]
    lib.mcts_batch_expand_and_backprop.restype = None

    lib.mcts_batch_get_results.argtypes = [vp, fp, fp]
    lib.mcts_batch_get_results.restype = None

    if hasattr(lib, "mcts_batch_set_forced_playouts"):
        lib.mcts_batch_set_forced_playouts.argtypes = [vp, ctypes.c_float]
        lib.mcts_batch_set_forced_playouts.restype = None

    if hasattr(lib, "mcts_batch_get_pruned_results"):
        lib.mcts_batch_get_pruned_results.argtypes = [vp, fp, fp]
        lib.mcts_batch_get_pruned_results.restype = None

    lib.mcts_batch_get_root_stats.argtypes = [
        vp, ctypes.c_int32, ip, fp, fp, ip, dp, fp,
    ]
    lib.mcts_batch_get_root_stats.restype = ctypes.c_int32

    if so_path == _DEFAULT_MCTS_SO:
        _MCTS_LIB = lib
    return lib


class FastBatchedChanceMCTS:
    """C++17-accelerated Batched Chance-Node MCTS (PUCT + Gumbel Sequential Halving)."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        c_puct: float = 1.5,
        fpu_reduction: float = 0.15,
        score_weight: float = 0.08,
        dirichlet_alpha: float = 0.3,
        dirichlet_eps: float = 0.25,
        use_amp: bool = True,
        gumbel_m: int = 8,
        gumbel_c_visit: float = 50.0,
        gumbel_c_scale: float = 1.0,
        forced_playout_k: float = 0.0,
    ):
        self.lib = load_fast_mcts_lib()
        self.model = model
        self.device = device
        self.c_puct = float(c_puct)
        self.fpu_reduction = float(fpu_reduction)
        self.score_weight = float(score_weight)
        self.dirichlet_alpha = float(dirichlet_alpha)
        self.dirichlet_eps = float(dirichlet_eps)
        self.use_amp = use_amp and (device.type == "cuda")
        self.gumbel_m = int(gumbel_m)
        self.gumbel_c_visit = float(gumbel_c_visit)
        self.gumbel_c_scale = float(gumbel_c_scale)
        self.forced_playout_k = float(forced_playout_k)

    @torch.no_grad()
    def _eval_batch(self, obs_list: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        if not obs_list:
            return np.empty((0, ACTION_SPACE_SIZE), dtype=np.float32), np.empty(0, dtype=np.float32)
        return self._eval_array(np.stack(obs_list, axis=0))

    @torch.no_grad()
    def _eval_array(self, obs_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate (M, 36, 7, 7) contiguous float32 array on GPU (auto-augmenting tactical planes on CPU)."""
        tact_mode = getattr(self.model, "tactical_mode", 0)
        if tact_mode:
            from models.track17 import augment
            obs_arr = augment(obs_arr, tact_mode)
        x = torch.from_numpy(obs_arr).to(self.device, non_blocking=True)
        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
            out = self.model(x)
            val = _combined_value(out["wdl_logits"], out["score_diff"], self.score_weight)
        p = np.ascontiguousarray(out["policy_logits"].float().cpu().numpy(), dtype=np.float32)
        v = np.ascontiguousarray(val.float().cpu().numpy(), dtype=np.float32)
        return p, v

    def _pack_states(self, states: List[FastHalaliEngine]):
        b = len(states)
        arr = (CHalaliState * b)()
        for i, s in enumerate(states):
            arr[i] = s._state
        return arr

    def _get_root_stats(self, handle, tid: int):
        legal = np.empty(ACTION_SPACE_SIZE, dtype=np.int32)
        logits = np.empty(ACTION_SPACE_SIZE, dtype=np.float32)
        priors = np.empty(ACTION_SPACE_SIZE, dtype=np.float32)
        visits = np.empty(ACTION_SPACE_SIZE, dtype=np.int32)
        vsums = np.empty(ACTION_SPACE_SIZE, dtype=np.float64)
        raw_v = ctypes.c_float(0.0)
        n = int(
            self.lib.mcts_batch_get_root_stats(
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

    def search_puct_batch(
        self,
        states: List[FastHalaliEngine],
        num_sims: int,
        rng: np.random.Generator,
        add_noise: bool = True,
        *,
        root_snapshots: Optional[dict] = None,
        input_counts: Optional[np.ndarray] = None,
        tree_budgets: Optional[np.ndarray] = None,
        budget_step: Optional[int] = None,
        budget_callback: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        evaluation_observer: Optional[Callable[[np.ndarray, np.ndarray], None]] = None,
        return_pruned: bool = False,
    ) -> Tuple[List[np.ndarray], List[float]]:
        """Search up to num_sims, optionally stopping individual trees earlier.

        For mixed budgets num_sims is the largest budget. Later snapshots retain
        stopped trees at their final statistics. Neural input counts include roots.
        Alternatively, budget_callback receives the batch of root visit policies
        after budget_step and returns final limits in [budget_step, num_sims].
        evaluation_observer(tree_ids, observations) runs just before each neural
        evaluation, including roots. Treat both borrowed buffers as read-only
        and copy any data needed after that evaluation.
        """
        if root_snapshots is not None and any(not 1 <= k <= num_sims for k in root_snapshots):
            raise ValueError("Snapshot budgets must be inside the search")
        # A frozen serial evaluator can lend result buffers until the next call.
        evaluate = getattr(self, "puct_evaluator", None) or self._eval_array
        b = len(states)
        ip_budgets = None
        if budget_callback is not None or budget_step is not None:
            if (not callable(budget_callback) or tree_budgets is not None
                    or not isinstance(budget_step, (int, np.integer))
                    or not 1 <= budget_step <= num_sims <= np.iinfo(np.int32).max):
                raise ValueError("Provide a callback and valid budget step instead of fixed tree budgets")
            if not hasattr(self.lib, "mcts_batch_select_leaves_budgeted"):
                raise RuntimeError("Recompile halali/libfast_mcts.so for per-tree simulation budgets")
        if tree_budgets is not None:
            budgets = np.asarray(tree_budgets)
            if budgets.shape != (b,) or (b and (
                budgets.dtype.kind not in "iu" or not 1 <= num_sims <= np.iinfo(np.int32).max
                or budgets.min() < 1 or budgets.max() != num_sims
            )):
                raise ValueError("Expected one positive int32 budget per tree with max equal to num_sims")
            if not hasattr(self.lib, "mcts_batch_select_leaves_budgeted"):
                raise RuntimeError("Recompile halali/libfast_mcts.so for per-tree simulation budgets")
            # Private aligned storage also isolates the limits from writable output buffers.
            limits = np.array(budgets, dtype=np.int32, order="C", copy=True)
            ip_budgets = limits.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        if input_counts is not None:
            if input_counts.shape != (b,) or input_counts.dtype != np.int64:
                raise ValueError("Expected an int64 input counter per tree")
            input_counts.fill(0)
        if b == 0:
            return [], []
        c_states = self._pack_states(states)
        handle = self.lib.mcts_batch_create(
            c_states, b, self.c_puct, self.fpu_reduction, self.score_weight
        )
        try:
            use_forced = bool(add_noise and self.forced_playout_k > 0.0)
            if use_forced:
                if not hasattr(self.lib, "mcts_batch_set_forced_playouts"):
                    raise RuntimeError("Recompile halali/libfast_mcts.so for forced playouts")
                self.lib.mcts_batch_set_forced_playouts(handle, self.forced_playout_k)
            obs_buf = np.empty((b, *OBS_SHAPE), dtype=np.float32)
            ids_buf = np.empty(b, dtype=np.int32)
            fp_obs = obs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            ip_ids = ids_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

            n_active = int(self.lib.mcts_batch_get_root_obs(handle, fp_obs, ip_ids))
            if n_active > 0:
                if input_counts is not None:
                    input_counts[ids_buf[:n_active]] += 1
                if evaluation_observer is not None:
                    evaluation_observer(ids_buf[:n_active], obs_buf[:n_active])
                p_log, vals = evaluate(obs_buf[:n_active])
                seed = int(rng.integers(1, 2**62))
                self.lib.mcts_batch_expand_roots(
                    handle,
                    ip_ids,
                    n_active,
                    p_log.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    vals.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    1 if add_noise else 0,
                    self.dirichlet_alpha,
                    self.dirichlet_eps,
                    ctypes.c_uint64(seed),
                )

            null_ip = ctypes.POINTER(ctypes.c_int32)()
            last_sim = num_sims
            for sim in range(1, num_sims + 1):
                if ip_budgets is None:
                    m = int(self.lib.mcts_batch_select_leaves(handle, null_ip, fp_obs, ip_ids))
                else:
                    m = int(self.lib.mcts_batch_select_leaves_budgeted(
                        handle, ip_budgets, sim, fp_obs, ip_ids
                    ))
                if m > 0:
                    if input_counts is not None:
                        input_counts[ids_buf[:m]] += 1
                    if evaluation_observer is not None:
                        evaluation_observer(ids_buf[:m], obs_buf[:m])
                    lp, lv = evaluate(obs_buf[:m])
                    self.lib.mcts_batch_expand_and_backprop(
                        handle,
                        lp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        lv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    )

                if root_snapshots is not None and sim in root_snapshots:
                    root_snapshots[sim] = [self._get_root_stats(handle, i) for i in range(b)]

                if sim == budget_step:
                    interim = np.empty((b, ACTION_SPACE_SIZE), dtype=np.float32)
                    interim_values = np.empty(b, dtype=np.float32)
                    self.lib.mcts_batch_get_results(
                        handle,
                        interim.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        interim_values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    )
                    updated = np.asarray(budget_callback(interim))
                    if (updated.shape != (b,) or updated.dtype.kind not in "iu"
                            or updated.min() < sim or updated.max() > num_sims):
                        raise ValueError("Callback must return one integer limit per tree within remaining bounds")
                    limits = np.array(updated, dtype=np.int32, order="C", copy=True)
                    ip_budgets = limits.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                    last_sim = int(limits.max())
                if sim == last_sim:
                    if root_snapshots is not None:
                        for k in root_snapshots:
                            if k > sim:
                                root_snapshots[k] = [self._get_root_stats(handle, i) for i in range(b)]
                    break

            pol_out = np.empty((b, ACTION_SPACE_SIZE), dtype=np.float32)
            val_out = np.empty(b, dtype=np.float32)
            if return_pruned and use_forced:
                if not hasattr(self.lib, "mcts_batch_get_pruned_results"):
                    raise RuntimeError("Recompile halali/libfast_mcts.so for policy target pruning")
                self.lib.mcts_batch_get_pruned_results(
                    handle,
                    pol_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    val_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
            else:
                self.lib.mcts_batch_get_results(
                    handle,
                    pol_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    val_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
            return [pol_out[i].copy() for i in range(b)], [float(val_out[i]) for i in range(b)]
        finally:
            self.lib.mcts_batch_destroy(handle)

    def search_gumbel_batch(
        self,
        states: List[FastHalaliEngine],
        num_sims: int,
        rng: np.random.Generator,
        add_gumbel: bool = True,
        *,
        extra_candidates: Optional[List[Optional[int]]] = None,
    ) -> Tuple[List[int], List[np.ndarray], List[float]]:
        evaluate = getattr(self, "puct_evaluator", None) or self._eval_array
        b = len(states)
        if b == 0:
            return [], [], []
        c_states = self._pack_states(states)
        handle = self.lib.mcts_batch_create(
            c_states, b, self.c_puct, self.fpu_reduction, self.score_weight
        )
        try:
            obs_buf = np.empty((b, *OBS_SHAPE), dtype=np.float32)
            ids_buf = np.empty(b, dtype=np.int32)
            forced_buf = np.full(b, -1, dtype=np.int32)
            fp_obs = obs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            ip_ids = ids_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            ip_forced = forced_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

            n_active = int(self.lib.mcts_batch_get_root_obs(handle, fp_obs, ip_ids))
            if n_active > 0:
                p_log, vals = evaluate(obs_buf[:n_active])
                self.lib.mcts_batch_expand_roots(
                    handle,
                    ip_ids,
                    n_active,
                    p_log.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    vals.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    0,
                    0.0,
                    0.0,
                    ctypes.c_uint64(1),
                )

            gumbels: List[np.ndarray] = []
            candidates: List[List[int]] = []
            for i in range(b):
                legal, logits, priors, visits, vsums, raw_v = self._get_root_stats(handle, i)
                n_legal = len(legal)
                if n_legal == 0:
                    gumbels.append(np.empty(0, dtype=np.float64))
                    candidates.append([])
                    continue
                g = rng.gumbel(0.0, 1.0, size=n_legal) if add_gumbel else np.zeros(n_legal, dtype=np.float64)
                gumbels.append(g)
                m = min(self.gumbel_m, n_legal, max(1, num_sims))
                scores = g + logits.astype(np.float64)
                cands = np.argsort(-scores)[:m].tolist()
                if extra_candidates is not None and extra_candidates[i] is not None:
                    ext_act = int(extra_candidates[i])
                    matches = np.where(legal == ext_act)[0]
                    if len(matches) > 0:
                        ext_idx = int(matches[0])
                        if ext_idx not in cands:
                            if len(cands) >= m and m > 1:
                                cands[-1] = ext_idx
                            else:
                                cands.append(ext_idx)
                candidates.append(cands)

            max_m = max((len(c) for c in candidates), default=1)
            num_phases = 0 if (max_m <= 1 or num_sims <= 0) else max(1, int(math.ceil(math.log2(max_m))))
            sims_used = 0

            def _completed_q(logits, priors, visits, vsums, raw_v):
                visited = visits > 0
                if not np.any(visited):
                    return np.full(len(logits), raw_v, dtype=np.float64)
                sum_n = float(np.sum(visits))
                q_vis = np.zeros(len(logits), dtype=np.float64)
                q_vis[visited] = vsums[visited] / visits[visited]
                pi_vis_sum = float(np.sum(priors[visited]))
                weighted_q = float(np.sum(priors[visited] * q_vis[visited])) / pi_vis_sum if pi_vis_sum > 1e-8 else raw_v
                v_mix = (raw_v + sum_n * weighted_q) / (1.0 + sum_n)
                comp = np.full(len(logits), v_mix, dtype=np.float64)
                comp[visited] = q_vis[visited]
                return comp

            for phase in range(num_phases):
                rem_phases = num_phases - phase
                rem_sims = num_sims - sims_used
                if rem_sims <= 0:
                    break
                cur_max_k = max((len(c) for c in candidates), default=1)
                if cur_max_k <= 1:
                    break
                visits_per_cand = max(1, rem_sims // (rem_phases * cur_max_k))
                if sims_used + visits_per_cand * cur_max_k > num_sims:
                    visits_per_cand = max(1, (num_sims - sims_used) // max(1, cur_max_k))

                for _ in range(visits_per_cand):
                    for c_slot in range(cur_max_k):
                        if sims_used >= num_sims:
                            break
                        for i in range(b):
                            cands = candidates[i]
                            forced_buf[i] = cands[c_slot % len(cands)] if cands else -1
                        m = int(self.lib.mcts_batch_select_leaves(handle, ip_forced, fp_obs, ip_ids))
                        if m > 0:
                            lp, lv = evaluate(obs_buf[:m])
                            self.lib.mcts_batch_expand_and_backprop(
                                handle,
                                lp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                lv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            )
                        sims_used += 1

                for i in range(b):
                    cands = candidates[i]
                    if len(cands) <= 1:
                        continue
                    legal, logits, priors, visits, vsums, raw_v = self._get_root_stats(handle, i)
                    comp_q = _completed_q(logits, priors, visits, vsums, raw_v)
                    max_n = int(np.max(visits)) if len(visits) > 0 else 0
                    sig_q = _sigma_q(comp_q, max_n, self.gumbel_c_visit, self.gumbel_c_scale)
                    scored = [(gumbels[i][idx] + float(logits[idx]) + float(sig_q[idx]), idx) for idx in cands]
                    scored.sort(key=lambda t: t[0], reverse=True)
                    candidates[i] = [idx for _, idx in scored[: max(1, len(cands) // 2)]]

            while sims_used < num_sims:
                any_active = False
                for i in range(b):
                    cands = candidates[i]
                    if cands:
                        forced_buf[i] = cands[sims_used % len(cands)]
                        any_active = True
                    else:
                        forced_buf[i] = -1
                if not any_active:
                    break
                m = int(self.lib.mcts_batch_select_leaves(handle, ip_forced, fp_obs, ip_ids))
                if m > 0:
                    lp, lv = evaluate(obs_buf[:m])
                    self.lib.mcts_batch_expand_and_backprop(
                        handle,
                        lp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        lv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    )
                sims_used += 1

            selected_actions: List[int] = []
            improved_policies: List[np.ndarray] = []
            root_vals: List[float] = []
            for i in range(b):
                legal, logits, priors, visits, vsums, raw_v = self._get_root_stats(handle, i)
                pol = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
                if len(legal) == 0:
                    selected_actions.append(-1)
                    improved_policies.append(pol)
                    root_vals.append(raw_v)
                    continue
                comp_q = _completed_q(logits, priors, visits, vsums, raw_v)
                max_n = int(np.max(visits)) if len(visits) > 0 else 0
                sig_q = _sigma_q(comp_q, max_n, self.gumbel_c_visit, self.gumbel_c_scale)
                cands = candidates[i] if candidates[i] else list(range(len(legal)))
                best_idx = max(cands, key=lambda idx: gumbels[i][idx] + float(logits[idx]) + float(sig_q[idx]))
                selected_actions.append(int(legal[best_idx]))

                imp_logits = logits.astype(np.float64) + sig_q
                imp_logits -= np.max(imp_logits)
                probs = np.exp(imp_logits)
                probs /= np.sum(probs)
                pol[legal] = probs.astype(np.float32)
                improved_policies.append(pol)

                tot_v = int(np.sum(visits))
                root_vals.append(float(np.sum(vsums) / tot_v) if tot_v > 0 else raw_v)

            return selected_actions, improved_policies, root_vals
        finally:
            self.lib.mcts_batch_destroy(handle)
