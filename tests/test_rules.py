"""Comprehensive 1:1 Brettspielnetz Halali rule tests & Python/C++ parity suite."""

from __future__ import annotations

import numpy as np
import pytest

from halali import (
    ACTION_SPACE_SIZE,
    BOARD_SIZE,
    BaseTile,
    CENTER_SQ,
    DIR_E,
    DIR_N,
    DIR_S,
    DIR_W,
    ENDGAME_TOTAL_PLIES,
    FastHalaliEngine,
    HUNTER_TILES,
    HalaliEngine,
    INITIAL_TILE_COUNTS,
    MAX_NO_PROGRESS_PLIES,
    NUM_SQUARES,
    OBS_SHAPE,
    PLAYER_BLUE,
    PLAYER_BROWN,
    SYM_DIR_PERM,
    TILE_TO_BASE,
    TOTAL_TILES,
    TileType,
    create_random_hidden_board,
    encode_flip,
    encode_move,
    transform_action,
    transform_obs_policy,
    untransform_policy,
)


def make_custom_hidden(placements: dict[tuple[int, int], TileType]) -> list[int]:
    """Build a valid 48-tile hidden_board placing specific tiles at requested coords."""
    needed = {
        TileType.BEAR: 2,
        TileType.FOX: 6,
        TileType.LUMBERJACK: 2,
        "HUNTER": 8,
        TileType.PHEASANT: 8,
        TileType.DUCK: 7,
        TileType.TREE: 15,
    }
    board = [int(TileType.EMPTY)] * NUM_SQUARES

    for (r, c), t in placements.items():
        sq = r * BOARD_SIZE + c
        assert sq != CENTER_SQ, "Cannot place tile on center square (3,3)"
        board[sq] = int(t)
        key = "HUNTER" if TileType.HUNTER_N <= t <= TileType.HUNTER_W else t
        needed[key] -= 1
        assert needed[key] >= 0, f"Too many tiles of type {t}"

    pool: list[int] = []
    for k, cnt in needed.items():
        t = TileType.HUNTER_N if k == "HUNTER" else k
        pool.extend([int(t)] * cnt)

    idx = 0
    for sq in range(NUM_SQUARES):
        if sq == CENTER_SQ or board[sq] != TileType.EMPTY:
            continue
        board[sq] = pool[idx]
        idx += 1
    assert idx == len(pool)
    return board


def make_open_board_state(
    pieces: dict[tuple[int, int], TileType],
    current_player: int = PLAYER_BLUE,
    face_down_count: int = 0,
    endgame_plies_left: int = 10,
    belief_mode: bool = False,
) -> HalaliEngine:
    """Create a state with mostly EMPTY squares for isolated rule/tactical tests."""
    eng = HalaliEngine(belief_mode=True)
    eng.board.fill(TileType.EMPTY)
    eng.face_down_count = face_down_count
    eng.unrevealed_counts = [0] * 7
    eng.endgame_plies_left = endgame_plies_left if face_down_count == 0 else 0
    eng.current_player = current_player
    eng.belief_mode = belief_mode

    blue_own = 0
    brown_own = 0
    fd = 0
    for (r, c), t in pieces.items():
        sq = r * BOARD_SIZE + c
        eng.board[sq] = int(t)
        if t in (TileType.BEAR, TileType.FOX):
            blue_own += 1
        elif t == TileType.LUMBERJACK or (TileType.HUNTER_N <= t <= TileType.HUNTER_W):
            brown_own += 1
        elif t == TileType.FACE_DOWN:
            fd += 1
    if face_down_count > 0:
        eng.face_down_count = face_down_count
        eng.unrevealed_counts[BaseTile.TREE] = face_down_count
    else:
        assert fd == 0
    eng.blue_own_count = blue_own
    eng.brown_own_count = brown_own
    return eng


# ---------------------------------------------------------------------------
# 1. Setup & Tile Distribution
# ---------------------------------------------------------------------------


def test_initial_setup_and_counts():
    eng = HalaliEngine(seed=42)
    assert eng.current_player == PLAYER_BLUE
    assert eng.board[CENTER_SQ] == TileType.EMPTY
    assert eng.face_down_count == TOTAL_TILES == 48
    assert sum(eng.unrevealed_counts) == 48
    assert tuple(eng.unrevealed_counts) == INITIAL_TILE_COUNTS
    assert not eng.done
    assert eng.winner is None
    assert eng.scores == [0, 0]
    assert eng.endgame_plies_left == 0
    assert eng.no_progress_plies == 0

    legal = eng.legal_actions()
    assert len(legal) == 48
    assert CENTER_SQ not in legal
    assert all(0 <= a < NUM_SQUARES for a in legal)

    # Verify hidden board has exact counts
    counts = [0] * 7
    for sq in range(NUM_SQUARES):
        if sq == CENTER_SQ:
            assert eng.hidden_board[sq] == TileType.EMPTY
        else:
            t = TileType(int(eng.hidden_board[sq]))
            counts[TILE_TO_BASE[t]] += 1
    assert tuple(counts) == INITIAL_TILE_COUNTS


def test_hunter_orientations_uniform():
    dir_counts = [0, 0, 0, 0]
    for seed in range(200):
        hb = create_random_hidden_board(seed)
        for t in hb:
            if TileType.HUNTER_N <= t <= TileType.HUNTER_W:
                dir_counts[int(t) - TileType.HUNTER_N] += 1
    total = sum(dir_counts)
    assert total == 200 * 8
    for c in dir_counts:
        assert 320 <= c <= 480  # expected 400 each


# ---------------------------------------------------------------------------
# 2. Movement & Capture Matrix
# ---------------------------------------------------------------------------


def test_bear_movement_and_captures():
    eng = make_open_board_state(
        {
            (3, 3): TileType.BEAR,
            (2, 3): TileType.HUNTER_S,     # N: capturable (5 pts)
            (3, 4): TileType.LUMBERJACK,   # E: capturable (5 pts)
            (4, 3): TileType.PHEASANT,     # S: NOT capturable by Bear
            (3, 2): TileType.EMPTY,        # W: empty
        },
        current_player=PLAYER_BLUE,
        face_down_count=1,
    )
    eng.board[0] = TileType.FACE_DOWN
    legal = set(eng.legal_actions())
    assert encode_move(3, 3, DIR_N, 1) in legal
    assert encode_move(3, 3, DIR_E, 1) in legal
    assert encode_move(3, 3, DIR_S, 1) not in legal
    assert encode_move(3, 3, DIR_W, 1) in legal
    assert encode_move(3, 3, DIR_W, 2) not in legal  # range 1 only

    eng.step(encode_move(3, 3, DIR_N, 1))
    assert eng.scores[PLAYER_BLUE] == 5
    assert eng.board[2 * 7 + 3] == TileType.BEAR
    assert eng.board[3 * 7 + 3] == TileType.EMPTY
    assert eng.brown_own_count == 1  # Lumberjack remains


def test_fox_movement_no_jump_and_captures():
    eng = make_open_board_state(
        {
            (3, 3): TileType.FOX,
            (1, 3): TileType.PHEASANT,   # N dist 2: capturable
            (0, 3): TileType.DUCK,       # N dist 3: blocked by Pheasant!
            (3, 5): TileType.TREE,       # E dist 2: not capturable & blocks (3,6)
            (5, 3): TileType.BEAR,       # S dist 2: not capturable
            (3, 0): TileType.DUCK,       # W dist 3: capturable
        },
        current_player=PLAYER_BLUE,
        face_down_count=1,
    )
    eng.board[0] = TileType.FACE_DOWN
    legal = set(eng.legal_actions())

    assert encode_move(3, 3, DIR_N, 1) in legal
    assert encode_move(3, 3, DIR_N, 2) in legal
    assert encode_move(3, 3, DIR_N, 3) not in legal  # no jump
    assert encode_move(3, 3, DIR_E, 1) in legal
    assert encode_move(3, 3, DIR_E, 2) not in legal
    assert encode_move(3, 3, DIR_E, 3) not in legal
    assert encode_move(3, 3, DIR_S, 1) in legal
    assert encode_move(3, 3, DIR_S, 2) not in legal
    assert encode_move(3, 3, DIR_W, 1) in legal
    assert encode_move(3, 3, DIR_W, 2) in legal
    assert encode_move(3, 3, DIR_W, 3) in legal

    eng.step(encode_move(3, 3, DIR_N, 2))
    assert eng.scores[PLAYER_BLUE] == 3  # Pheasant = 3 pts


def test_lumberjack_movement_and_captures():
    eng = make_open_board_state(
        {
            (3, 3): TileType.LUMBERJACK,
            (2, 3): TileType.TREE,      # N: capturable (2 pts)
            (3, 4): TileType.BEAR,      # E: NOT capturable
            (4, 3): TileType.PHEASANT,  # S: NOT capturable
        },
        current_player=PLAYER_BROWN,
        face_down_count=1,
    )
    eng.board[0] = TileType.FACE_DOWN
    legal = set(eng.legal_actions())
    assert encode_move(3, 3, DIR_N, 1) in legal
    assert encode_move(3, 3, DIR_E, 1) not in legal
    assert encode_move(3, 3, DIR_S, 1) not in legal
    assert encode_move(3, 3, DIR_W, 1) in legal
    assert encode_move(3, 3, DIR_W, 2) not in legal  # range 1

    eng.step(encode_move(3, 3, DIR_N, 1))
    assert eng.scores[PLAYER_BROWN] == 2


def test_hunter_directional_capture_and_omnidirectional_move():
    eng = make_open_board_state(
        {
            (3, 3): TileType.HUNTER_E,   # faces EAST
            (3, 5): TileType.BEAR,       # E dist 2: capturable (10 pts)
            (1, 3): TileType.BEAR,       # N dist 2: NOT capturable (wrong rifle dir)
            (5, 3): TileType.PHEASANT,   # S dist 2: NOT capturable (wrong rifle dir)
            (3, 1): TileType.DUCK,       # W dist 2: NOT capturable (wrong rifle dir)
        },
        current_player=PLAYER_BROWN,
        face_down_count=1,
    )
    eng.board[0] = TileType.FACE_DOWN
    legal = set(eng.legal_actions())

    # Can slide to empty squares in all 4 directions
    assert encode_move(3, 3, DIR_N, 1) in legal
    assert encode_move(3, 3, DIR_S, 1) in legal
    assert encode_move(3, 3, DIR_W, 1) in legal
    assert encode_move(3, 3, DIR_E, 1) in legal

    # Can capture ONLY in facing direction E
    assert encode_move(3, 3, DIR_E, 2) in legal
    assert encode_move(3, 3, DIR_N, 2) not in legal
    assert encode_move(3, 3, DIR_S, 2) not in legal
    assert encode_move(3, 3, DIR_W, 2) not in legal

    # Also Hunter cannot capture Tree or Lumberjack even in facing dir
    eng2 = make_open_board_state(
        {
            (3, 3): TileType.HUNTER_E,
            (3, 4): TileType.TREE,
            (4, 3): TileType.LUMBERJACK,
        },
        current_player=PLAYER_BROWN,
        face_down_count=1,
    )
    eng2.board[0] = TileType.FACE_DOWN
    legal2 = set(eng2.legal_actions())
    assert encode_move(3, 3, DIR_E, 1) not in legal2

    eng.step(encode_move(3, 3, DIR_E, 2))
    assert eng.scores[PLAYER_BROWN] == 10
    assert eng.board[3 * 7 + 5] == TileType.HUNTER_E


def test_neutral_tree_immobile_and_birds_no_capture():
    eng = make_open_board_state(
        {
            (3, 3): TileType.TREE,
            (2, 2): TileType.PHEASANT,
            (2, 3): TileType.DUCK,
        },
        current_player=PLAYER_BLUE,
        face_down_count=1,
    )
    eng.board[0] = TileType.FACE_DOWN
    legal = set(eng.legal_actions())
    # Tree has 0 moves
    for d in range(4):
        assert encode_move(3, 3, d, 1) not in legal
    # Pheasant cannot capture Duck
    assert encode_move(2, 2, DIR_E, 1) not in legal
    # Pheasant can move to empty (1, 2)
    assert encode_move(2, 2, DIR_N, 1) in legal


# ---------------------------------------------------------------------------
# 3. Ping-Pong & Neutral Freeze Restrictions
# ---------------------------------------------------------------------------


def test_pingpong_restriction_and_clearing():
    eng = make_open_board_state(
        {
            (3, 3): TileType.BEAR,
            (0, 0): TileType.LUMBERJACK,
            (5, 5): TileType.PHEASANT,
        },
        current_player=PLAYER_BLUE,
        face_down_count=1,
    )
    eng.board[6] = TileType.FACE_DOWN

    # Blue moves Bear (3,3) -> (3,4)
    eng.step(encode_move(3, 3, DIR_E, 1))
    assert eng.pingpong_src[PLAYER_BLUE] == 3 * 7 + 3
    assert eng.pingpong_dst[PLAYER_BLUE] == 3 * 7 + 4

    # Brown moves Lumberjack (0,0) -> (0,1)
    eng.step(encode_move(0, 0, DIR_E, 1))

    # On Blue's next turn, Bear (3,4) -> (3,3) MUST be illegal, while (3,4) -> (3,5) is legal
    legal = set(eng.legal_actions())
    assert encode_move(3, 4, DIR_W, 1) not in legal
    assert encode_move(3, 4, DIR_E, 1) in legal
    assert encode_move(3, 4, DIR_N, 1) in legal

    # If Blue moves neutral Pheasant instead, Blue's ping-pong clears
    eng.step(encode_move(5, 5, DIR_W, 1))
    assert eng.pingpong_src[PLAYER_BLUE] == -1
    assert eng.pingpong_dst[PLAYER_BLUE] == -1

    # Brown moves Lumberjack (0,1) -> (0,2)
    eng.step(encode_move(0, 1, DIR_E, 1))

    # Now Bear (3,4) -> (3,3) is legal again!
    assert encode_move(3, 4, DIR_W, 1) in set(eng.legal_actions())


def test_pingpong_cleared_if_captured():
    eng = make_open_board_state(
        {
            (3, 3): TileType.FOX,
            (3, 6): TileType.HUNTER_W,
            (0, 0): TileType.BEAR,
        },
        current_player=PLAYER_BLUE,
        face_down_count=1,
    )
    eng.board[6] = TileType.FACE_DOWN

    # Blue moves Fox (3,3) -> (3,4)
    eng.step(encode_move(3, 3, DIR_E, 1))
    assert eng.pingpong_dst[PLAYER_BLUE] == 3 * 7 + 4

    # Brown Hunter_W captures Fox at (3,4)
    eng.step(encode_move(3, 6, DIR_W, 2))
    assert eng.pingpong_src[PLAYER_BLUE] == -1
    assert eng.pingpong_dst[PLAYER_BLUE] == -1


def test_neutral_bird_freeze_on_flip_and_move():
    # Freeze on flip of PHEASANT
    hidden = make_custom_hidden({(0, 0): TileType.PHEASANT, (0, 1): TileType.DUCK})
    eng = HalaliEngine(hidden_board=hidden)

    # Blue flips (0, 0) -> reveals PHEASANT -> frozen for Brown
    eng.step(encode_flip(0, 0))
    assert eng.frozen_bird_sq == 0

    # Place a Brown Fox? No, put Brown Hunter facing N at (2, 0) via open state test for capture
    # First check Brown cannot move (0,0) right now (if (0,1) were empty; let's test open board)
    eng2 = make_open_board_state(
        {
            (3, 3): TileType.PHEASANT,
            (1, 1): TileType.DUCK,
            (4, 3): TileType.HUNTER_N,
        },
        current_player=PLAYER_BLUE,
        face_down_count=1,
    )
    eng2.board[0] = TileType.FACE_DOWN
    eng2.hidden_board[0] = TileType.PHEASANT
    eng2.unrevealed_counts[BaseTile.PHEASANT] = 1

    # Blue moves PHEASANT (3,3) -> (3,2)
    eng2.step(encode_move(3, 3, DIR_W, 1))
    assert eng2.frozen_bird_sq == 3 * 7 + 2

    legal = set(eng2.legal_actions())
    # Brown CANNOT move frozen PHEASANT at (3,2)
    for d in range(4):
        assert encode_move(3, 2, d, 1) not in legal
    # Brown CAN move the other DUCK at (1,1)
    assert encode_move(1, 1, DIR_E, 1) in legal

    # Test Brown CAN capture a frozen bird!
    eng3 = make_open_board_state(
        {
            (3, 3): TileType.PHEASANT,
            (4, 3): TileType.HUNTER_N,
            (0, 0): TileType.BEAR,
        },
        current_player=PLAYER_BROWN,
        face_down_count=1,
    )
    eng3.board[6] = TileType.FACE_DOWN
    eng3.frozen_bird_sq = 3 * 7 + 3
    legal3 = set(eng3.legal_actions())
    assert encode_move(4, 3, DIR_N, 1) in legal3  # Hunter_N captures frozen bird!


# ---------------------------------------------------------------------------
# 4. Endphase & Exits
# ---------------------------------------------------------------------------


def test_endphase_trigger_and_10_ply_countdown():
    eng = make_open_board_state(
        {
            (0, 0): TileType.FACE_DOWN,
            (2, 2): TileType.BEAR,
            (5, 5): TileType.LUMBERJACK,
        },
        current_player=PLAYER_BLUE,
        face_down_count=1,
    )
    eng.hidden_board[0] = TileType.TREE
    eng.unrevealed_counts[BaseTile.TREE] = 1

    # Before last flip, exits are illegal even if Bear were on exit gate
    assert eng.endgame_plies_left == 0

    # Blue flips last tile -> Brown starts the 10-ply endphase
    eng.step(encode_flip(0, 0))
    assert eng.face_down_count == 0
    assert eng.endgame_plies_left == 10
    assert eng.current_player == PLAYER_BROWN
    assert not eng.done

    # Play 9 non-exiting plies (walk in 2x2 loops to avoid ping-pong)
    cycle = (DIR_E, DIR_S, DIR_W, DIR_N)
    brown_step = 0
    blue_step = 0
    for i in range(9):
        if eng.current_player == PLAYER_BROWN:
            r, c = divmod(int(np.flatnonzero(eng.board == TileType.LUMBERJACK)[0]), 7)
            eng.step(encode_move(r, c, cycle[brown_step % 4], 1))
            brown_step += 1
        else:
            r, c = divmod(int(np.flatnonzero(eng.board == TileType.BEAR)[0]), 7)
            eng.step(encode_move(r, c, cycle[blue_step % 4], 1))
            blue_step += 1
        assert not eng.done
        assert eng.endgame_plies_left == 10 - (i + 1)

    # 10th ply ends the game
    r, c = divmod(int(np.flatnonzero(eng.board == TileType.BEAR)[0]), 7)
    eng.step(encode_move(r, c, cycle[blue_step % 4], 1))
    assert eng.done
    assert eng.endgame_plies_left == 0
    assert eng.winner == 0  # scores 0 vs 0


def test_exit_rules_all_piece_types():
    eng = make_open_board_state(
        {
            (0, 3): TileType.BEAR,       # adjacent to N exit (-1, 3)
            (6, 3): TileType.FOX,        # dist 7 to N exit? Blocked by Bear; can exit S at dist 1
            (3, 6): TileType.HUNTER_N,   # faces N, can STILL exit E at (3, 7)!
            (3, 0): TileType.PHEASANT,   # neutral bird CANNOT exit!
            (1, 3): TileType.LUMBERJACK, # not adjacent to exit gate -> cannot exit
        },
        current_player=PLAYER_BLUE,
        face_down_count=0,
        endgame_plies_left=10,
    )
    legal_blue = set(eng.legal_actions())
    assert encode_move(0, 3, DIR_N, 1) in legal_blue   # Bear exits N
    assert encode_move(6, 3, DIR_S, 1) in legal_blue   # Fox exits S
    assert encode_move(3, 0, DIR_W, 1) not in legal_blue  # Pheasant CANNOT exit!

    # Check sliding exit from far end (dist=7) when path is clear
    eng_slide = make_open_board_state(
        {
            (6, 3): TileType.FOX,
            (0, 0): TileType.BEAR,
            (5, 5): TileType.LUMBERJACK,
        },
        current_player=PLAYER_BLUE,
        face_down_count=0,
        endgame_plies_left=10,
    )
    assert encode_move(6, 3, DIR_N, 7) in set(eng_slide.legal_actions())  # (6,3)->(-1,3)

    # Test Brown Hunter exiting E despite facing N
    eng.current_player = PLAYER_BROWN
    legal_brown = set(eng.legal_actions())
    assert encode_move(3, 6, DIR_E, 1) in legal_brown
    assert encode_move(1, 3, DIR_N, 1) not in legal_brown  # Lumberjack range 1 blocked by Bear / not on gate

    # Execute Bear exit -> +10 pts, game continues because Fox still on board
    eng.current_player = PLAYER_BLUE
    eng.step(encode_move(0, 3, DIR_N, 1))
    assert eng.scores[PLAYER_BLUE] == 10
    assert eng.board[0 * 7 + 3] == TileType.EMPTY
    assert eng.blue_own_count == 1
    assert not eng.done


# ---------------------------------------------------------------------------
# 5. Game End Conditions & 50-Move Draw Rule
# ---------------------------------------------------------------------------


def test_game_ends_when_own_pieces_eliminated_after_last_flip():
    # Case 1: Last flip reveals a Tree while Blue has 0 own pieces left on board
    eng = make_open_board_state(
        {
            (0, 0): TileType.FACE_DOWN,
            (4, 4): TileType.LUMBERJACK,
        },
        current_player=PLAYER_BROWN,
        face_down_count=1,
    )
    eng.hidden_board[0] = TileType.TREE
    eng.unrevealed_counts[BaseTile.TREE] = 1
    eng.scores[PLAYER_BLUE] = 15  # Blue ahead in points!

    eng.step(encode_flip(0, 0))
    assert eng.done
    assert eng.blue_own_count == 0
    assert eng.winner == 1  # Higher score (Blue) wins!

    # Case 2: Last Blue piece exits during endphase -> immediate game end
    eng2 = make_open_board_state(
        {
            (0, 3): TileType.BEAR,
            (5, 5): TileType.LUMBERJACK,
        },
        current_player=PLAYER_BLUE,
        face_down_count=0,
        endgame_plies_left=8,
    )
    eng2.step(encode_move(0, 3, DIR_N, 1))
    assert eng2.done
    assert eng2.blue_own_count == 0
    assert eng2.scores[PLAYER_BLUE] == 10
    assert eng2.winner == 1


def test_game_ends_on_no_legal_moves():
    # Blue has only a Bear surrounded by Trees, Brown has Lumberjack
    eng = make_open_board_state(
        {
            (0, 0): TileType.BEAR,
            (0, 1): TileType.TREE,
            (1, 0): TileType.TREE,
            (5, 5): TileType.LUMBERJACK,
        },
        current_player=PLAYER_BROWN,
        face_down_count=0,
        endgame_plies_left=10,
    )
    eng.scores[PLAYER_BLUE] = 20
    # Brown makes a harmless move; now Blue has 0 legal moves -> game ends, Blue wins by score
    eng.step(encode_move(5, 5, DIR_E, 1))
    assert eng.done
    assert eng.winner == 1
    assert eng.legal_actions() == []


def test_50_move_draw_rule():
    eng = make_open_board_state(
        {
            (0, 0): TileType.BEAR,
            (0, 1): TileType.FACE_DOWN,
            (6, 6): TileType.LUMBERJACK,
        },
        current_player=PLAYER_BLUE,
        face_down_count=1,
    )
    eng.scores[PLAYER_BLUE] = 50  # Huge Blue lead
    eng.no_progress_plies = 99

    # Non-capture move hits 100 -> DRAW regardless of score!
    eng.step(encode_move(0, 0, DIR_S, 1))
    assert eng.no_progress_plies == MAX_NO_PROGRESS_PLIES
    assert eng.done
    assert eng.winner == 0


# ---------------------------------------------------------------------------
# 6. Public Belief / Chance-Node API
# ---------------------------------------------------------------------------


def test_belief_mode_and_flip_outcomes():
    eng = HalaliEngine(belief_mode=True)
    outcomes = eng.get_flip_outcomes()
    assert len(outcomes) == 10  # Bear, Fox, Lumber, 4 Hunters, Pheasant, Duck, Tree
    assert abs(sum(p for _, p in outcomes) - 1.0) < 1e-6

    outcome_map = dict(outcomes)
    assert abs(outcome_map[TileType.BEAR] - 2 / 48) < 1e-6
    assert abs(outcome_map[TileType.HUNTER_N] - 2 / 48) < 1e-6
    assert abs(outcome_map[TileType.HUNTER_E] - 2 / 48) < 1e-6
    assert abs(outcome_map[TileType.TREE] - 15 / 48) < 1e-6

    with pytest.raises(ValueError):
        eng.step(encode_flip(0, 0))

    # Reveal both Bears
    eng.apply_flip_outcome(0, TileType.BEAR)
    eng.apply_flip_outcome(1, TileType.BEAR)
    assert eng.face_down_count == 46
    assert eng.unrevealed_counts[BaseTile.BEAR] == 0
    assert eng.blue_own_count == 2
    outcomes2 = dict(eng.get_flip_outcomes())
    assert TileType.BEAR not in outcomes2
    assert abs(sum(outcomes2.values()) - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# 7. Observation Encoding & D4 Symmetry Equivariance
# ---------------------------------------------------------------------------


def test_obs_no_hidden_leakage():
    e1 = HalaliEngine(seed=1)
    e2 = HalaliEngine(seed=2)
    assert not np.array_equal(e1.hidden_board, e2.hidden_board)
    assert np.array_equal(e1.encode_obs(), e2.encode_obs())


def _transform_sq(sq: int, sym_id: int) -> int:
    if sq < 0:
        return sq
    r, c = divmod(sq, BOARD_SIZE)
    if sym_id >= 4:
        c = (BOARD_SIZE - 1) - c
        k = sym_id - 4
    else:
        k = sym_id
    for _ in range(k):
        r, c = (BOARD_SIZE - 1) - c, r
    return r * BOARD_SIZE + c


def _transform_tile(t: int, sym_id: int) -> int:
    if TileType.HUNTER_N <= t <= TileType.HUNTER_W:
        old_d = t - TileType.HUNTER_N
        new_d = SYM_DIR_PERM[sym_id][old_d]
        return int(TileType.HUNTER_N) + new_d
    return t


def test_d4_symmetry_equivariance():
    eng = make_open_board_state(
        {
            (0, 1): TileType.HUNTER_N,
            (2, 4): TileType.HUNTER_E,
            (5, 1): TileType.HUNTER_S,
            (4, 6): TileType.HUNTER_W,
            (1, 3): TileType.FOX,
            (3, 0): TileType.BEAR,
            (6, 3): TileType.LUMBERJACK,
            (2, 2): TileType.PHEASANT,
            (4, 4): TileType.DUCK,
            (0, 5): TileType.TREE,
            (6, 0): TileType.FACE_DOWN,
        },
        current_player=PLAYER_BROWN,
        face_down_count=1,
    )
    eng.frozen_bird_sq = 2 * 7 + 2
    eng.pingpong_src = [1 * 7 + 2, 0 * 7 + 0]
    eng.pingpong_dst = [1 * 7 + 3, 0 * 7 + 1]
    eng.scores = [15, 10]
    eng.no_progress_plies = 7

    obs = eng.encode_obs()
    mask = eng.get_legal_mask().astype(np.float32)

    for sym_id in range(8):
        # Build physically transformed engine state
        t_eng = eng.clone()
        t_eng.board.fill(TileType.EMPTY)
        for sq in range(NUM_SQUARES):
            t = int(eng.board[sq])
            if t != TileType.EMPTY:
                t_eng.board[_transform_sq(sq, sym_id)] = _transform_tile(t, sym_id)
        t_eng.frozen_bird_sq = _transform_sq(eng.frozen_bird_sq, sym_id)
        t_eng.pingpong_src = [_transform_sq(x, sym_id) for x in eng.pingpong_src]
        t_eng.pingpong_dst = [_transform_sq(x, sym_id) for x in eng.pingpong_dst]

        obs_phys = t_eng.encode_obs()
        mask_phys = t_eng.get_legal_mask().astype(np.float32)

        obs_sym, mask_sym = transform_obs_policy(obs, mask, sym_id)
        assert obs_sym.shape == OBS_SHAPE
        assert np.allclose(obs_sym, obs_phys, atol=1e-6), f"obs mismatch for sym_id={sym_id}"
        assert np.array_equal(mask_sym, mask_phys), f"mask mismatch for sym_id={sym_id}"

        # Round-trip untransform_policy
        rec_mask = untransform_policy(mask_sym, sym_id)
        assert np.array_equal(rec_mask, mask)

    # Check transform_action matches transform_obs_policy for random actions across all syms
    rng = np.random.default_rng(123)
    for aid in rng.choice(ACTION_SPACE_SIZE, size=50, replace=False):
        pol = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
        pol[int(aid)] = 1.0
        for sym_id in range(8):
            _, pol_t = transform_obs_policy(obs, pol, sym_id)
            mapped_aid = int(np.argmax(pol_t))
            assert mapped_aid == transform_action(int(aid), sym_id)


# ---------------------------------------------------------------------------
# 8. Python vs C++17 Bit-for-Bit Parity Over 500+ Random Full Games
# ---------------------------------------------------------------------------


def _assert_states_identical(py_eng: HalaliEngine, cpp_eng: FastHalaliEngine, check_obs: bool):
    assert np.array_equal(py_eng.board, cpp_eng.board)
    assert np.array_equal(py_eng.hidden_board, cpp_eng.hidden_board)
    assert py_eng.current_player == cpp_eng.current_player
    assert py_eng.done == cpp_eng.done
    assert py_eng.winner == cpp_eng.winner
    assert py_eng.scores == cpp_eng.scores
    assert py_eng.face_down_count == cpp_eng.face_down_count
    assert py_eng.unrevealed_counts == cpp_eng.unrevealed_counts
    assert py_eng.endgame_plies_left == cpp_eng.endgame_plies_left
    assert py_eng.no_progress_plies == cpp_eng.no_progress_plies
    assert py_eng.frozen_bird_sq == cpp_eng.frozen_bird_sq
    assert py_eng.pingpong_src == cpp_eng.pingpong_src
    assert py_eng.pingpong_dst == cpp_eng.pingpong_dst
    assert py_eng.blue_own_count == cpp_eng.blue_own_count
    assert py_eng.brown_own_count == cpp_eng.brown_own_count
    assert py_eng.ply_count == cpp_eng.ply_count

    py_legal = py_eng.legal_actions()
    cpp_legal = cpp_eng.legal_actions()
    assert py_legal == cpp_legal

    if check_obs:
        assert np.array_equal(py_eng.get_legal_mask(), cpp_eng.get_legal_mask())
        assert np.allclose(py_eng.encode_obs(), cpp_eng.encode_obs(), atol=1e-7)
        py_out = py_eng.get_flip_outcomes()
        cpp_out = cpp_eng.get_flip_outcomes()
        assert len(py_out) == len(cpp_out)
        for (pt, pp), (ct, cp) in zip(py_out, cpp_out):
            assert pt == ct
            assert abs(pp - cp) < 1e-6


def test_python_vs_cpp_550_random_full_games():
    num_games = 550
    for game_idx in range(num_games):
        hidden = create_random_hidden_board(seed=10000 + game_idx)
        py_eng = HalaliEngine(hidden_board=hidden)
        cpp_eng = FastHalaliEngine(hidden_board=hidden)
        rng = np.random.default_rng(50000 + game_idx)

        check_all_obs = game_idx < 30
        _assert_states_identical(py_eng, cpp_eng, check_obs=True)

        while not py_eng.done:
            legal = py_eng.legal_actions()
            action = int(legal[int(rng.integers(0, len(legal)))])
            py_done = py_eng.step(action)
            cpp_done = cpp_eng.step(action)
            assert py_done == cpp_done
            check_obs = check_all_obs or (py_eng.ply_count % 20 == 0) or py_eng.done
            _assert_states_identical(py_eng, cpp_eng, check_obs=check_obs)

        assert py_eng.winner in (-1, 0, 1)


def test_python_vs_cpp_belief_mode_parity():
    rng = np.random.default_rng(999)
    for trial in range(25):
        py_eng = HalaliEngine(belief_mode=True)
        cpp_eng = FastHalaliEngine(belief_mode=True)

        while not py_eng.done:
            legal = py_eng.legal_actions()
            action = int(legal[int(rng.integers(0, len(legal)))])
            if action < NUM_SQUARES:
                outcomes = py_eng.get_flip_outcomes()
                cpp_outcomes = cpp_eng.get_flip_outcomes()
                assert len(outcomes) == len(cpp_outcomes)
                probs = np.array([p for _, p in outcomes], dtype=np.float64)
                probs /= probs.sum()
                idx = int(rng.choice(len(outcomes), p=probs))
                tile_type = outcomes[idx][0]
                assert py_eng.apply_flip_outcome(action, tile_type) == cpp_eng.apply_flip_outcome(
                    action, tile_type
                )
            else:
                assert py_eng.step(action) == cpp_eng.step(action)
            _assert_states_identical(py_eng, cpp_eng, check_obs=(py_eng.ply_count % 15 == 0))


def test_cpp_rollouts_valid():
    eng = FastHalaliEngine(seed=77)
    w = eng.random_rollout(seed=12345)
    assert w in (-1, 0, 1)
    batch = eng.batch_rollouts(200, seed=555)
    assert batch.shape == (200,)
    assert set(np.unique(batch).tolist()).issubset({-1, 0, 1})

    # Belief mode rollouts
    b_eng = FastHalaliEngine(belief_mode=True)
    b_batch = b_eng.batch_rollouts(100, seed=777)
    assert set(np.unique(b_batch).tolist()).issubset({-1, 0, 1})
