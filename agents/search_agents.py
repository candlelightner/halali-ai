"""Python ctypes wrappers for C++17 search agents (Expecti-AB, Chance-MCTS, Det-MCTS)."""

from __future__ import annotations

import ctypes
import os
from typing import Optional
import numpy as np

from agents.base import Agent
from halali.fast_engine import CHalaliState, FastHalaliEngine

_SEARCH_LIB: Optional[ctypes.CDLL] = None
_DEFAULT_SEARCH_SO = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "halali", "libfast_search.so"
)


def load_search_lib(so_path: str = _DEFAULT_SEARCH_SO) -> ctypes.CDLL:
    """Load libfast_search.so and bind C function signatures."""
    global _SEARCH_LIB
    if _SEARCH_LIB is not None and so_path == _DEFAULT_SEARCH_SO:
        return _SEARCH_LIB

    if not os.path.exists(so_path):
        raise FileNotFoundError(
            f"Compiled search library not found at {so_path}. "
            "Compile with: g++ -O3 -std=c++17 -shared -fPIC halali/fast_search.cpp -o halali/libfast_search.so"
        )

    lib = ctypes.CDLL(so_path)
    state_ptr = ctypes.POINTER(CHalaliState)

    lib.halali_search_state_size.argtypes = []
    lib.halali_search_state_size.restype = ctypes.c_int

    actual_size = lib.halali_search_state_size()
    expected_size = ctypes.sizeof(CHalaliState)
    if actual_size != expected_size:
        raise RuntimeError(
            f"CHalaliState size mismatch in libfast_search.so: "
            f"C++ sizeof={actual_size}, ctypes sizeof={expected_size}"
        )

    lib.halali_expecti_ab_search.argtypes = [
        state_ptr,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint64,
    ]
    lib.halali_expecti_ab_search.restype = ctypes.c_int32

    lib.halali_chance_mcts_search.argtypes = [
        state_ptr,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.c_uint64,
    ]
    lib.halali_chance_mcts_search.restype = ctypes.c_int32

    lib.halali_det_mcts_search.argtypes = [
        state_ptr,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.c_uint64,
    ]
    lib.halali_det_mcts_search.restype = ctypes.c_int32

    if so_path == _DEFAULT_SEARCH_SO:
        _SEARCH_LIB = lib
    return lib


class ExpectiAlphaBetaAgent(Agent):
    """C++ Expectiminimax with Alpha-Beta pruning and exact flip Chance Nodes."""

    def __init__(
        self,
        depth: int = 2,
        max_flips_root: Optional[int] = None,
        name: Optional[str] = None,
    ) -> None:
        self.depth = int(depth)
        if max_flips_root is None:
            self.max_flips_root = 24 if self.depth <= 2 else 10
        else:
            self.max_flips_root = int(max_flips_root)
        self.name = name or f"ExpectiAB-d{self.depth}"
        self._lib = load_search_lib()

    def select_action(self, state: FastHalaliEngine, rng: np.random.Generator) -> int:
        seed = int(rng.integers(1, 2**63))
        action = int(
            self._lib.halali_expecti_ab_search(
                state._ptr,
                ctypes.c_int32(self.depth),
                ctypes.c_int32(self.max_flips_root),
                ctypes.c_uint64(seed),
            )
        )
        if action < 0:
            raise RuntimeError(f"{self.name} failed to find a legal action")
        return action


class PureChanceMCTSAgent(Agent):
    """C++ MCTS with explicit exact-posterior Chance Nodes after every flip."""

    def __init__(
        self,
        num_sims: int = 400,
        c_ucb: float = 1.4,
        rollout_plies: int = 12,
        name: Optional[str] = None,
    ) -> None:
        self.num_sims = int(num_sims)
        self.c_ucb = float(c_ucb)
        self.rollout_plies = int(rollout_plies)
        self.name = name or f"ChanceMCTS-{self.num_sims}"
        self._lib = load_search_lib()

    def select_action(self, state: FastHalaliEngine, rng: np.random.Generator) -> int:
        seed = int(rng.integers(1, 2**63))
        action = int(
            self._lib.halali_chance_mcts_search(
                state._ptr,
                ctypes.c_int32(self.num_sims),
                ctypes.c_float(self.c_ucb),
                ctypes.c_int32(self.rollout_plies),
                ctypes.c_uint64(seed),
            )
        )
        if action < 0:
            raise RuntimeError(f"{self.name} failed to find a legal action")
        return action


class DeterminizedMCTSAgent(Agent):
    """C++ Root-Determinized ISMCTS aggregating root visit counts over K shuffles."""

    def __init__(
        self,
        num_sims: int = 400,
        num_determinizations: int = 10,
        c_ucb: float = 1.4,
        rollout_plies: int = 12,
        name: Optional[str] = None,
    ) -> None:
        self.num_sims = int(num_sims)
        self.num_determinizations = int(num_determinizations)
        self.c_ucb = float(c_ucb)
        self.rollout_plies = int(rollout_plies)
        self.name = name or f"DetMCTS-{self.num_sims}"
        self._lib = load_search_lib()

    def select_action(self, state: FastHalaliEngine, rng: np.random.Generator) -> int:
        seed = int(rng.integers(1, 2**63))
        action = int(
            self._lib.halali_det_mcts_search(
                state._ptr,
                ctypes.c_int32(self.num_sims),
                ctypes.c_int32(self.num_determinizations),
                ctypes.c_float(self.c_ucb),
                ctypes.c_int32(self.rollout_plies),
                ctypes.c_uint64(seed),
            )
        )
        if action < 0:
            raise RuntimeError(f"{self.name} failed to find a legal action")
        return action
