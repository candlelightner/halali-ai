"""ctypes Python wrapper for the fast C++17 Halali engine (libfast_halali.so)."""

from __future__ import annotations

import ctypes
import os
from typing import List, Optional, Sequence, Tuple
import numpy as np

from halali.constants import (
    ACTION_SPACE_SIZE,
    CENTER_SQ,
    INITIAL_TILE_COUNTS,
    NUM_BASE_TILES,
    NUM_SQUARES,
    OBS_SHAPE,
    PLAYER_BLUE,
    TILE_TO_BASE,
    TileType,
)


class CHalaliState(ctypes.Structure):
    """Exact ctypes mirror of C++ HalaliState."""

    _fields_ = [
        ("board", ctypes.c_uint8 * 49),
        ("hidden_board", ctypes.c_uint8 * 49),
        ("current_player", ctypes.c_int8),
        ("done", ctypes.c_int8),
        ("winner", ctypes.c_int8),
        ("belief_mode", ctypes.c_int8),
        ("scores", ctypes.c_int16 * 2),
        ("face_down_count", ctypes.c_int8),
        ("unrevealed_counts", ctypes.c_int8 * 7),
        ("endgame_plies_left", ctypes.c_int8),
        ("no_progress_plies", ctypes.c_int8),
        ("frozen_bird_sq", ctypes.c_int8),
        ("pingpong_src", ctypes.c_int8 * 2),
        ("pingpong_dst", ctypes.c_int8 * 2),
        ("blue_own_count", ctypes.c_int8),
        ("brown_own_count", ctypes.c_int8),
        ("ply_count", ctypes.c_uint16),
    ]


_LIB: Optional[ctypes.CDLL] = None
_DEFAULT_SO_PATH = os.path.join(os.path.dirname(__file__), "libfast_halali.so")


def load_fast_lib(so_path: str = _DEFAULT_SO_PATH) -> ctypes.CDLL:
    """Load libfast_halali.so and bind C function signatures."""
    global _LIB
    if _LIB is not None and so_path == _DEFAULT_SO_PATH:
        return _LIB

    if not os.path.exists(so_path):
        raise FileNotFoundError(
            f"Compiled C++ library not found at {so_path}. "
            "Compile with: g++ -O3 -std=c++17 -shared -fPIC halali/fast_halali.cpp -o halali/libfast_halali.so"
        )

    lib = ctypes.CDLL(so_path)
    state_ptr = ctypes.POINTER(CHalaliState)
    u8_ptr = ctypes.POINTER(ctypes.c_uint8)
    i32_ptr = ctypes.POINTER(ctypes.c_int32)
    f32_ptr = ctypes.POINTER(ctypes.c_float)

    lib.halali_state_size.argtypes = []
    lib.halali_state_size.restype = ctypes.c_int

    actual_size = lib.halali_state_size()
    expected_size = ctypes.sizeof(CHalaliState)
    if actual_size != expected_size:
        raise RuntimeError(
            f"CHalaliState size mismatch: C++ sizeof={actual_size}, ctypes sizeof={expected_size}"
        )

    lib.halali_copy.argtypes = [state_ptr, state_ptr]
    lib.halali_copy.restype = None

    lib.halali_reset.argtypes = [state_ptr, ctypes.c_uint64]
    lib.halali_reset.restype = None

    lib.halali_reset_from_hidden.argtypes = [state_ptr, u8_ptr]
    lib.halali_reset_from_hidden.restype = None

    lib.halali_reset_belief.argtypes = [state_ptr]
    lib.halali_reset_belief.restype = None

    lib.halali_get_legal_actions.argtypes = [state_ptr, i32_ptr]
    lib.halali_get_legal_actions.restype = ctypes.c_int

    lib.halali_get_legal_mask.argtypes = [state_ptr, u8_ptr]
    lib.halali_get_legal_mask.restype = ctypes.c_int

    lib.halali_step.argtypes = [state_ptr, ctypes.c_int32]
    lib.halali_step.restype = ctypes.c_int

    lib.halali_apply_flip_outcome.argtypes = [state_ptr, ctypes.c_int32, ctypes.c_uint8]
    lib.halali_apply_flip_outcome.restype = ctypes.c_int

    lib.halali_get_flip_outcomes.argtypes = [state_ptr, u8_ptr, f32_ptr]
    lib.halali_get_flip_outcomes.restype = ctypes.c_int

    lib.halali_encode_obs.argtypes = [state_ptr, f32_ptr]
    lib.halali_encode_obs.restype = None

    lib.halali_random_rollout.argtypes = [state_ptr, ctypes.c_uint64, ctypes.c_int32]
    lib.halali_random_rollout.restype = ctypes.c_int

    lib.halali_batch_rollouts.argtypes = [state_ptr, ctypes.c_int32, ctypes.c_uint64, i32_ptr]
    lib.halali_batch_rollouts.restype = None

    if so_path == _DEFAULT_SO_PATH:
        _LIB = lib
    return lib


class FastHalaliEngine:
    """High-speed C++17-backed Halali engine matching HalaliEngine's API."""

    def __init__(
        self,
        seed: Optional[int] = None,
        belief_mode: bool = False,
        hidden_board: Optional[Sequence[int]] = None,
    ) -> None:
        self._lib = load_fast_lib()
        self._state = CHalaliState()
        self._ptr = ctypes.pointer(self._state)
        self.reset(seed=seed, belief_mode=belief_mode, hidden_board=hidden_board)

    def reset(
        self,
        seed: Optional[int] = None,
        belief_mode: bool = False,
        hidden_board: Optional[Sequence[int]] = None,
    ) -> "FastHalaliEngine":
        """Reset state to initial Halali position."""
        if belief_mode:
            self._lib.halali_reset_belief(self._ptr)
        elif hidden_board is not None:
            if len(hidden_board) != NUM_SQUARES:
                raise ValueError(f"hidden_board must have length {NUM_SQUARES}")
            hb = np.ascontiguousarray(hidden_board, dtype=np.uint8)
            if hb[CENTER_SQ] != TileType.EMPTY:
                raise ValueError("Center square (3, 3) must be EMPTY")
            counts = [0] * NUM_BASE_TILES
            for sq in range(NUM_SQUARES):
                if sq == CENTER_SQ:
                    continue
                t = int(hb[sq])
                if t < TileType.BEAR or t > TileType.TREE:
                    raise ValueError(f"Invalid hidden tile {t} at sq {sq}")
                counts[TILE_TO_BASE[TileType(t)]] += 1
            if tuple(counts) != INITIAL_TILE_COUNTS:
                raise ValueError(
                    f"Invalid tile counts {tuple(counts)}, expected {INITIAL_TILE_COUNTS}"
                )
            self._lib.halali_reset_from_hidden(
                self._ptr, hb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            )
        else:
            if seed is None:
                seed = int(np.random.default_rng().integers(0, 2**63))
            self._lib.halali_reset(self._ptr, ctypes.c_uint64(seed))
        return self

    def clone(self) -> "FastHalaliEngine":
        """Return an independent deep copy via C++ memcpy."""
        other = FastHalaliEngine.__new__(FastHalaliEngine)
        other._lib = self._lib
        other._state = CHalaliState()
        other._ptr = ctypes.pointer(other._state)
        self._lib.halali_copy(self._ptr, other._ptr)
        return other

    def to_belief_state(self) -> "FastHalaliEngine":
        """Return a cloned state stripped of hidden tiles (public belief mode)."""
        other = self.clone()
        other._state.belief_mode = 1
        ctypes.memset(other._state.hidden_board, 0, NUM_SQUARES)
        return other

    @property
    def board(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._state.board)

    @property
    def hidden_board(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._state.hidden_board)

    @property
    def current_player(self) -> int:
        return int(self._state.current_player)

    @property
    def done(self) -> bool:
        return bool(self._state.done)

    @property
    def winner(self) -> Optional[int]:
        if not self._state.done:
            return None
        return int(self._state.winner)

    @property
    def belief_mode(self) -> bool:
        return bool(self._state.belief_mode)

    @property
    def scores(self) -> List[int]:
        return [int(self._state.scores[0]), int(self._state.scores[1])]

    @property
    def face_down_count(self) -> int:
        return int(self._state.face_down_count)

    @property
    def unrevealed_counts(self) -> List[int]:
        return [int(self._state.unrevealed_counts[i]) for i in range(NUM_BASE_TILES)]

    @property
    def endgame_plies_left(self) -> int:
        return int(self._state.endgame_plies_left)

    @property
    def no_progress_plies(self) -> int:
        return int(self._state.no_progress_plies)

    @property
    def frozen_bird_sq(self) -> int:
        return int(self._state.frozen_bird_sq)

    @property
    def pingpong_src(self) -> List[int]:
        return [int(self._state.pingpong_src[0]), int(self._state.pingpong_src[1])]

    @property
    def pingpong_dst(self) -> List[int]:
        return [int(self._state.pingpong_dst[0]), int(self._state.pingpong_dst[1])]

    @property
    def blue_own_count(self) -> int:
        return int(self._state.blue_own_count)

    @property
    def brown_own_count(self) -> int:
        return int(self._state.brown_own_count)

    @property
    def ply_count(self) -> int:
        return int(self._state.ply_count)

    def outcome(self, player: int = PLAYER_BLUE) -> float:
        """Return +1.0 for win, -1.0 for loss, 0.0 for draw from `player`'s view."""
        if not self._state.done:
            raise RuntimeError("Game is not finished yet")
        w = int(self._state.winner)
        if w == 0:
            return 0.0
        return float(w if player == PLAYER_BLUE else -w)

    def get_legal_mask(self) -> np.ndarray:
        """Return bool array of shape (1421,) indicating all legal actions."""
        buf = np.empty(ACTION_SPACE_SIZE, dtype=np.uint8)
        self._lib.halali_get_legal_mask(
            self._ptr, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        )
        return buf.astype(bool)

    def legal_actions(self) -> List[int]:
        """Return sorted list of legal action IDs."""
        buf = np.empty(ACTION_SPACE_SIZE, dtype=np.int32)
        n = self._lib.halali_get_legal_actions(
            self._ptr, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        )
        return buf[:n].tolist()

    def get_legal_actions(self) -> np.ndarray:
        """Return sorted int32 numpy array of legal action IDs."""
        buf = np.empty(ACTION_SPACE_SIZE, dtype=np.int32)
        n = self._lib.halali_get_legal_actions(
            self._ptr, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        )
        return buf[:n].copy()

    def step(self, action_id: int) -> bool:
        """Execute `action_id` in 0..1420 and return whether the game is done."""
        rc = self._lib.halali_step(self._ptr, ctypes.c_int32(action_id))
        if rc != 0:
            raise ValueError(f"Illegal action {action_id} (or game already over)")
        return bool(self._state.done)

    def apply_flip_outcome(self, sq: int, tile_type: int) -> bool:
        """Apply a chance-node flip outcome at square `sq` revealing `tile_type`."""
        rc = self._lib.halali_apply_flip_outcome(
            self._ptr, ctypes.c_int32(sq), ctypes.c_uint8(tile_type)
        )
        if rc != 0:
            raise ValueError(f"Illegal flip outcome sq={sq}, tile_type={tile_type}")
        return bool(self._state.done)

    def get_flip_outcomes(self) -> List[Tuple[int, float]]:
        """Return [(tile_type, prob), ...] from exact remaining unrevealed counts."""
        tiles = np.empty(10, dtype=np.uint8)
        probs = np.empty(10, dtype=np.float32)
        n = self._lib.halali_get_flip_outcomes(
            self._ptr,
            tiles.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return [(int(tiles[i]), float(probs[i])) for i in range(n)]

    def encode_obs(self) -> np.ndarray:
        """Encode public state as float32 tensor of shape (36, 7, 7)."""
        obs = np.empty(OBS_SHAPE, dtype=np.float32)
        self._lib.halali_encode_obs(
            self._ptr, obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        return obs

    def random_rollout(self, seed: int = 1, max_plies: int = 0) -> int:
        """Run a single C++ random rollout from current state and return winner (+1/-1/0)."""
        return int(
            self._lib.halali_random_rollout(
                self._ptr, ctypes.c_uint64(seed), ctypes.c_int32(max_plies)
            )
        )

    def batch_rollouts(self, n_rollouts: int, seed: int = 1) -> np.ndarray:
        """Run `n_rollouts` random rollouts in pure C++ and return int32 outcomes."""
        out = np.empty(n_rollouts, dtype=np.int32)
        self._lib.halali_batch_rollouts(
            self._ptr,
            ctypes.c_int32(n_rollouts),
            ctypes.c_uint64(seed),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out
