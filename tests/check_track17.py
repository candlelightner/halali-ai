"""Cross-check Track 17 maps against legal transitions in the original game engine."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from halali.constants import (
    ACTION_SPACE_SIZE, BOARD_SIZE, DC, DR, NUM_SQUARES, TILE_OWNER, TILE_POINTS,
    TileType, decode_action, is_hunter,
)
from halali.engine import transform_obs_batch
from halali.fast_engine import FastHalaliEngine
from models.track17 import features
from scripts.track12_states import determinize


def destination(action):
    _, r, c, direction, length = decode_action(action)
    r += length * DR[direction]
    c += length * DC[direction]
    if 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE:
        return r * BOARD_SIZE + c
    return None


DEST = {a: destination(a) for a in range(NUM_SQUARES, ACTION_SPACE_SIZE)}


def moves(state):
    for action in state.legal_actions():
        if action >= NUM_SQUARES:
            yield action, action % NUM_SQUARES, DEST[action]


def reference(state, counts):
    maps = np.zeros((10, NUM_SQUARES), dtype=np.float64)
    mover = state.current_player
    opponent = state.clone()
    opponent._state.current_player = 1 - mover
    board = state.board
    for side, position in enumerate((state, opponent)):
        for action, source, target in moves(position):
            maps[side, source] += 1 / 16
            if target is not None:
                maps[2 + side, target] += 1 / 8
                if board[target] != TileType.EMPTY:
                    maps[4 + side, target] += 1 / 4
            if side:
                continue
            after = state.clone()
            after.step(action)
            counts["moves"] += 1
            counts["exits"] += int(target is None)
            counts["terminal_moves"] += int(after.done)
            if target is None or after.done or not any(dst == target for _, _, dst in moves(after)):
                maps[6, source] += 1 / 16

    outcomes = state.get_flip_outcomes()
    for sq in np.flatnonzero(board == TileType.FACE_DOWN).tolist():
        counts["hidden_squares"] += 1
        for tile, probability in outcomes:
            after = state.clone()
            after.apply_flip_outcome(sq, tile)
            counts["flip_outcomes"] += 1
            counts["hunter_outcomes"] += int(is_hunter(tile))
            if after.done:
                counts["terminal_flips"] += 1
                continue
            captured = threatens = False
            for _, source, target in moves(after):
                if target == sq:
                    captured = True
                if (source == sq and TILE_OWNER[tile] == 1 - mover and target is not None
                        and TILE_OWNER[board[target]] == mover):
                    threatens = True
            if captured:
                maps[7, sq] += probability
                maps[8, sq] += probability * TILE_POINTS[tile] / 10
            if threatens:
                maps[9, sq] += probability
    return maps.reshape(10, BOARD_SIZE, BOARD_SIZE)


def _maps(obs, mode):
    original = obs.copy()
    result = features(obs, mode=mode)
    np.testing.assert_array_equal(obs, original)
    if result.dtype != np.float32 or result.shape != (len(obs), 10, BOARD_SIZE, BOARD_SIZE):
        raise AssertionError(f"Unexpected mode {mode} result {result.dtype} {result.shape}")
    if not np.isfinite(result).all():
        raise AssertionError(f"Nonfinite values in mode {mode}")
    return result.copy()


def check(states):
    """Check public, nonterminal positions. Coverage counts are descriptive."""
    if not states:
        raise ValueError("Expected at least one position")
    counts = Counter(moves=0, exits=0, terminal_moves=0, hidden_squares=0, flip_outcomes=0,
                     hunter_outcomes=0, terminal_flips=0, frozen=0, pingpong=0, distinct_deals=0)
    rng = np.random.default_rng(17_101_337)
    for i, state in enumerate(states):
        if state.done or not state.belief_mode or state.hidden_board.any():
            raise ValueError(f"Expected a live public belief state at index {i}")
        counts["frozen"] += int(state.frozen_bird_sq >= 0)
        counts["pingpong"] += int(any(src >= 0 for src in state.pingpong_src))
    obs = np.stack([s.encode_obs() for s in states])
    expected = np.stack([reference(s, counts) for s in states])
    both = _maps(obs, 3)
    np.testing.assert_allclose(both, expected, rtol=0, atol=1e-6,
                               err_msg="Mismatch against legal engine transitions")
    for mode in (0, 1, 2):
        subset = both.copy()
        if not mode & 1:
            subset[:, :7] = 0
        if not mode & 2:
            subset[:, 7:] = 0
        np.testing.assert_array_equal(_maps(obs, mode), subset, err_msg=f"Mode {mode} masking")

    max_d4_error = 0.
    for sym in range(8):
        transformed = transform_obs_batch(obs, np.full(len(states), sym, dtype=np.int64))
        actual = _maps(transformed, 3)
        spatial = np.flip(both, axis=-1) if sym >= 4 else both
        spatial = np.rot90(spatial, sym % 4, axes=(-2, -1))
        np.testing.assert_allclose(actual, spatial, rtol=0, atol=1e-6, err_msg=f"D4 symmetry {sym}")
        max_d4_error = max(max_d4_error, float(np.max(np.abs(actual - spatial))))

    # Two independent completions have the same encoded public state and maps,
    # even when the underlying hidden tiles or hunter orientations differ.
    deals = []
    for state in states:
        a, b = determinize(state, rng), determinize(state, rng)
        counts["distinct_deals"] += int(not np.array_equal(a.hidden_board, b.hidden_board))
        deals.extend((a.encode_obs(), b.encode_obs()))
    private_obs = np.stack(deals)
    np.testing.assert_array_equal(private_obs, np.repeat(obs, 2, axis=0))
    np.testing.assert_array_equal(_maps(private_obs, 3), np.repeat(both, 2, axis=0))
    return dict(states=len(states), coverage=dict(counts), modes=[0, 1, 2, 3],
                symmetries=8, max_d4_error=max_d4_error,
                max_error_by_channel=np.max(np.abs(expected - both), axis=(0, 2, 3)).tolist(),
                private_deals_checked=len(deals))


if __name__ == "__main__":
    sample = []
    rng = np.random.default_rng(17_102_001)
    for seed in range(17_103_001, 17_103_005):
        game = FastHalaliEngine(seed=seed)
        while not game.done:
            if game.ply_count % 6 == 0 or game.face_down_count <= 1:
                sample.append(game.to_belief_state())
            legal = game.get_legal_actions()
            flips = legal[legal < NUM_SQUARES]
            pool = flips if len(flips) and game.ply_count % 3 else legal
            game.step(int(rng.choice(pool)))
    print(json.dumps(check(sample), indent=2))
