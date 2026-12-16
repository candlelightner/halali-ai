"""Constants, tile definitions, action encoding, and symmetry tables for Halali."""

from enum import IntEnum
from typing import Tuple

BOARD_SIZE = 7
NUM_SQUARES = BOARD_SIZE * BOARD_SIZE  # 49
CENTER_R = 3
CENTER_C = 3
CENTER_SQ = CENTER_R * BOARD_SIZE + CENTER_C  # 24

PLAYER_BLUE = 0   # Moves first (Bear, Fox)
PLAYER_BROWN = 1  # Moves second (Lumberjack, Hunter)

# Orthogonal directions: N=0, E=1, S=2, W=3
DIR_N = 0
DIR_E = 1
DIR_S = 2
DIR_W = 3
DR: Tuple[int, int, int, int] = (-1, 0, 1, 0)
DC: Tuple[int, int, int, int] = (0, 1, 0, -1)
DIR_NAMES: Tuple[str, str, str, str] = ("N", "E", "S", "W")


class TileType(IntEnum):
    """Board square contents (publicly observable state of a square)."""

    EMPTY = 0
    BEAR = 1
    FOX = 2
    LUMBERJACK = 3
    HUNTER_N = 4
    HUNTER_E = 5
    HUNTER_S = 6
    HUNTER_W = 7
    PHEASANT = 8
    DUCK = 9
    TREE = 10
    FACE_DOWN = 11


class BaseTile(IntEnum):
    """7 tile categories tracked in unrevealed face-down counts (sum = 48)."""

    BEAR = 0
    FOX = 1
    LUMBERJACK = 2
    HUNTER = 3
    PHEASANT = 4
    DUCK = 5
    TREE = 6


NUM_BASE_TILES = 7
INITIAL_TILE_COUNTS: Tuple[int, ...] = (2, 6, 2, 8, 8, 7, 15)  # sum = 48
TOTAL_TILES = 48

ENDGAME_TOTAL_PLIES = 10
MAX_NO_PROGRESS_PLIES = 100

# Points indexed by TileType (0..11)
TILE_POINTS: Tuple[int, ...] = (
    0,   # EMPTY
    10,  # BEAR
    5,   # FOX
    5,   # LUMBERJACK
    5,   # HUNTER_N
    5,   # HUNTER_E
    5,   # HUNTER_S
    5,   # HUNTER_W
    3,   # PHEASANT
    2,   # DUCK
    2,   # TREE
    0,   # FACE_DOWN
)

# Owner indexed by TileType: 0=Blue, 1=Brown, 2=Neutral/Other, -1=Empty/FaceDown
OWNER_BLUE = 0
OWNER_BROWN = 1
OWNER_NEUTRAL = 2
OWNER_NONE = -1

TILE_OWNER: Tuple[int, ...] = (
    OWNER_NONE,     # EMPTY
    OWNER_BLUE,     # BEAR
    OWNER_BLUE,     # FOX
    OWNER_BROWN,    # LUMBERJACK
    OWNER_BROWN,    # HUNTER_N
    OWNER_BROWN,    # HUNTER_E
    OWNER_BROWN,    # HUNTER_S
    OWNER_BROWN,    # HUNTER_W
    OWNER_NEUTRAL,  # PHEASANT
    OWNER_NEUTRAL,  # DUCK
    OWNER_NEUTRAL,  # TREE
    OWNER_NONE,     # FACE_DOWN
)

HUNTER_TILES: Tuple[int, int, int, int] = (
    TileType.HUNTER_N,
    TileType.HUNTER_E,
    TileType.HUNTER_S,
    TileType.HUNTER_W,
)

# Mapping from TileType (1..10) -> BaseTile (0..6)
TILE_TO_BASE = {
    TileType.BEAR: BaseTile.BEAR,
    TileType.FOX: BaseTile.FOX,
    TileType.LUMBERJACK: BaseTile.LUMBERJACK,
    TileType.HUNTER_N: BaseTile.HUNTER,
    TileType.HUNTER_E: BaseTile.HUNTER,
    TileType.HUNTER_S: BaseTile.HUNTER,
    TileType.HUNTER_W: BaseTile.HUNTER,
    TileType.PHEASANT: BaseTile.PHEASANT,
    TileType.DUCK: BaseTile.DUCK,
    TileType.TREE: BaseTile.TREE,
}

# Action space: 29 * 7 * 7 = 1421
NUM_MOVE_PLANES = 28  # 4 dirs * 7 distances (1..7)
TOTAL_ACTION_PLANES = 29
ACTION_SPACE_SIZE = TOTAL_ACTION_PLANES * NUM_SQUARES  # 1421

# Observation space: (36, 7, 7)
OBS_CHANNELS = 36
OBS_SHAPE = (OBS_CHANNELS, BOARD_SIZE, BOARD_SIZE)

OBS_CHANNEL_NAMES: Tuple[str, ...] = (
    "empty",                    # 0
    "face_down",                # 1
    "blue_bear",                # 2
    "blue_fox",                 # 3
    "brown_lumberjack",         # 4
    "brown_hunter_n",           # 5
    "brown_hunter_e",           # 6
    "brown_hunter_s",           # 7
    "brown_hunter_w",           # 8
    "neutral_pheasant",         # 9
    "neutral_duck",             # 10
    "neutral_tree",             # 11
    "frozen_bird",              # 12
    "my_pingpong_src",          # 13
    "my_pingpong_dst",          # 14
    "opp_pingpong_src",         # 15
    "opp_pingpong_dst",         # 16
    "is_blue_turn",             # 17
    "my_score_norm",            # 18
    "opp_score_norm",           # 19
    "score_diff_norm",          # 20
    "face_down_frac",           # 21
    "in_endphase",              # 22
    "endgame_plies_left_norm",  # 23
    "no_progress_plies_norm",   # 24
    "unrevealed_bear_frac",     # 25
    "unrevealed_fox_frac",      # 26
    "unrevealed_lumber_frac",   # 27
    "unrevealed_hunter_frac",   # 28
    "unrevealed_pheasant_frac", # 29
    "unrevealed_duck_frac",     # 30
    "unrevealed_tree_frac",     # 31
    "blue_own_on_board_frac",   # 32
    "brown_own_on_board_frac",  # 33
    "exit_gate_squares",        # 34
    "center_square",            # 35
)

# Off-board exit destinations: (r, c) -> direction
EXIT_DESTINATIONS = {
    (-1, 3): DIR_N,
    (3, 7): DIR_E,
    (7, 3): DIR_S,
    (3, -1): DIR_W,
}

# D4 dihedral symmetry tables (sym_id in 0..7):
#   0..3: np.rot90(..., k=sym_id) (counter-clockwise 0, 90, 180, 270 deg)
#   4..7: np.rot90(np.flip(..., axis=-1), k=sym_id - 4)
#
# SYM_DIR_PERM[sym_id][old_dir] = new_dir
SYM_DIR_PERM: Tuple[Tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),  # 0: identity
    (3, 0, 1, 2),  # 1: rot90 CCW
    (2, 3, 0, 1),  # 2: rot180
    (1, 2, 3, 0),  # 3: rot270 CCW (rot90 CW)
    (0, 3, 2, 1),  # 4: flip LR
    (3, 2, 1, 0),  # 5: flip LR + rot90 CCW (transpose)
    (2, 1, 0, 3),  # 6: flip LR + rot180 (flip UD)
    (1, 0, 3, 2),  # 7: flip LR + rot270 CCW (anti-transpose)
)

# Inverse symmetry ID for each sym_id in 0..7
SYM_INV: Tuple[int, ...] = (0, 3, 2, 1, 4, 5, 6, 7)


def is_hunter(tile: int) -> bool:
    """Return True if tile is any of the 4 oriented Hunter tiles."""
    return TileType.HUNTER_N <= tile <= TileType.HUNTER_W


def hunter_dir(tile: int) -> int:
    """Return rifle direction (0..3) for a Hunter tile."""
    return tile - TileType.HUNTER_N


def is_neutral_bird(tile: int) -> bool:
    """Return True if tile is PHEASANT or DUCK."""
    return tile == TileType.PHEASANT or tile == TileType.DUCK


def encode_flip(r: int, c: int) -> int:
    """Encode a flip action at (r, c)."""
    return r * BOARD_SIZE + c


def encode_move(r: int, c: int, direction: int, dist: int) -> int:
    """Encode a move/capture/exit action from (r, c) in direction (0..3) by dist (1..7)."""
    plane = 1 + direction * 7 + (dist - 1)
    return plane * NUM_SQUARES + (r * BOARD_SIZE + c)


def decode_action(action_id: int) -> Tuple[bool, int, int, int, int]:
    """Decode action_id in 0..1420 into (is_flip, r, c, direction, dist).

    For flip actions, direction=-1 and dist=0.
    """
    if action_id < 0 or action_id >= ACTION_SPACE_SIZE:
        raise ValueError(f"action_id out of range: {action_id}")
    plane = action_id // NUM_SQUARES
    sq = action_id % NUM_SQUARES
    r, c = divmod(sq, BOARD_SIZE)
    if plane == 0:
        return (True, r, c, -1, 0)
    idx = plane - 1
    direction = idx // 7
    dist = (idx % 7) + 1
    return (False, r, c, direction, dist)
