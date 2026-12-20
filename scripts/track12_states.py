"""Public Halali snapshots, conditional deals and static move annotations."""

from __future__ import annotations

import ctypes

import numpy as np

from halali.constants import (
    BOARD_SIZE, DC, DR, HUNTER_TILES, INITIAL_TILE_COUNTS, NUM_SQUARES,
    TILE_POINTS, TILE_TO_BASE, BaseTile, TileType, decode_action, is_neutral_bird,
)
from halali.fast_engine import CHalaliState, FastHalaliEngine


# Order follows BaseTile. Replace the hunter placeholder before shuffling.
_TILES = np.array([
    TileType.BEAR, TileType.FOX, TileType.LUMBERJACK, TileType.HUNTER_N,
    TileType.PHEASANT, TileType.DUCK, TileType.TREE,
], dtype=np.uint8)


def pack(env: FastHalaliEngine) -> str:
    """Encode the public state in the engine's native ABI, zeroing padding too."""
    clean = CHalaliState()
    for name, _ in CHalaliState._fields_:
        if name != "hidden_board":
            setattr(clean, name, getattr(env._state, name))
    clean.belief_mode = 1
    return bytes(clean).hex()


def _check_counts(env: FastHalaliEngine) -> None:
    counts = env.unrevealed_counts
    if (any(n < 0 or n > limit for n, limit in zip(counts, INITIAL_TILE_COUNTS))
            or sum(counts) != env.face_down_count
            or np.count_nonzero(env.board == TileType.FACE_DOWN) != env.face_down_count):
        raise ValueError("Inconsistent public tile counts")


def unpack(hex_string: str) -> FastHalaliEngine:
    """Restore a public snapshot produced by pack on a matching engine build."""
    data = bytes.fromhex(hex_string)
    if len(data) != ctypes.sizeof(CHalaliState):
        raise ValueError("Unexpected Halali snapshot size")
    env = FastHalaliEngine(belief_mode=True)
    ctypes.memmove(env._ptr, data, len(data))
    if env._state.belief_mode != 1 or env.hidden_board.any():
        raise ValueError("Snapshot contains a private deal")
    squares = [env.frozen_bird_sq, *env.pingpong_src, *env.pingpong_dst]
    if (env.current_player not in (0, 1) or np.any(env.board > TileType.FACE_DOWN)
            or any(sq < -1 or sq >= NUM_SQUARES for sq in squares)):
        raise ValueError("Invalid public state")
    _check_counts(env)
    return env


def determinize(public_env: FastHalaliEngine, rng: np.random.Generator) -> FastHalaliEngine:
    """Draw a fresh playable world conditional on public information alone."""
    _check_counts(public_env)
    world = public_env.to_belief_state()
    counts = world.unrevealed_counts
    tiles = np.repeat(_TILES, counts)
    # Each hunter has an independent uniform direction, even late in the game.
    tiles[tiles == TileType.HUNTER_N] = rng.choice(HUNTER_TILES, size=counts[BaseTile.HUNTER])
    rng.shuffle(tiles)
    world.hidden_board[world.board == TileType.FACE_DOWN] = tiles
    world._state.belief_mode = 0
    return world


def _destination(action: int) -> int | None:
    """Flat destination of a non-flip, or None for an exit."""
    _, r, c, direction, distance = decode_action(action)
    r += DR[direction] * distance
    c += DC[direction] * distance
    if 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE:
        return r * BOARD_SIZE + c
    return None


def describe(public_env: FastHalaliEngine, int_action: int) -> dict:
    """Describe public tactics without resolving flips.

    Safe means the moved tile cannot be taken on the next legal reply.
    max_reply_points includes exits and captures anywhere on the board.
    Both are unknown for flips. The engine has no legal pass, so -1 is
    only a sentinel for a missing action.
    """
    action = int(int_action)
    info = dict(kind="pass", piece=None, target=None, src=None, dst=None,
                legal=False, points=0, neutral_bird=False, safe=None, max_reply_points=None)
    if action == -1:
        return info
    is_flip, *_ = decode_action(action)
    info["legal"] = action in public_env.legal_actions()
    if is_flip:
        info.update(kind="flip", dst=action, target="face_down")
        return info

    src, dst = action % NUM_SQUARES, _destination(action)
    board = public_env.board
    piece = TileType(int(board[src]))
    target = TileType(int(board[dst])) if dst is not None else None
    kind = "exit" if dst is None else "move" if target == TileType.EMPTY else "capture"
    info.update(kind=kind, src=src, dst=dst, piece=piece.name.lower(),
                target=None if target is None else target.name.lower(),
                neutral_bird=is_neutral_bird(piece))
    if not info["legal"]:
        return info

    after = public_env.to_belief_state()
    after.step(action)
    board = after.board
    best, safe = 0, True
    for reply in after.legal_actions():
        if reply < NUM_SQUARES:
            continue
        dest = _destination(reply)
        if dest is not None and dest == dst:
            safe = False
        scoring_sq = reply % NUM_SQUARES if dest is None else dest
        best = max(best, TILE_POINTS[board[scoring_sq]])
    info.update(points=TILE_POINTS[piece if dst is None else target],
                safe=safe, max_reply_points=best)
    return info


def selftest() -> None:
    """Exercise public round trips, conditional sampling and legal transitions."""
    from halali.constants import DIR_E, DIR_N, encode_move

    public = FastHalaliEngine(belief_mode=True)
    assert pack(FastHalaliEngine(seed=1)) == pack(FastHalaliEngine(seed=2)) == pack(public)
    for sq, tile in enumerate((TileType.BEAR, TileType.LUMBERJACK, TileType.HUNTER_W, TileType.FOX)):
        public.apply_flip_outcome(sq, tile)
    capture = encode_move(0, 0, DIR_E, 1)
    info = describe(public, capture)
    assert info["kind"] == "capture" and info["points"] == 5
    assert info["safe"] is False and info["max_reply_points"] == 10

    snapshot = pack(public)
    restored = unpack(snapshot)
    assert restored.belief_mode and not restored.hidden_board.any()
    np.testing.assert_array_equal(restored.encode_obs(), public.encode_obs())
    rng = np.random.default_rng(42)
    mask = public.board == TileType.FACE_DOWN
    directions = set()
    for _ in range(16):
        world = determinize(restored, rng)
        assert not world.belief_mode and pack(world) == snapshot
        assert world.legal_actions() == public.legal_actions()
        assert not world.hidden_board[~mask].any()
        tiles = world.hidden_board[mask].tolist()
        counts = np.bincount([TILE_TO_BASE[t] for t in tiles], minlength=len(_TILES))
        np.testing.assert_array_equal(counts, public.unrevealed_counts)
        directions.update(set(tiles).intersection(HUNTER_TILES))
    assert directions == set(HUNTER_TILES)
    assert pack(restored) == snapshot and not restored.hidden_board.any()

    # With identical RNG inputs, a private deal cannot affect the new world.
    a = determinize(world, np.random.default_rng(11))
    b = determinize(public, np.random.default_rng(11))
    np.testing.assert_array_equal(a.hidden_board, b.hidden_board)
    for sq in np.flatnonzero(mask).tolist():
        public.apply_flip_outcome(sq, int(a.hidden_board[sq]))
        a.step(sq)
        assert pack(a) == pack(public)
    end = determinize(unpack(pack(public)), rng)
    assert not end.hidden_board.any() and end.face_down_count == 0
    exit_action = encode_move(0, 3, DIR_N, 1)
    assert describe(end, exit_action)["points"] == 5
