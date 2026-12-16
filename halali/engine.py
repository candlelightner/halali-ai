"""Pure Python reference game engine for Brettspielnetz Halali (exact 1:1 rules)."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple
import numpy as np

from halali.constants import (
    ACTION_SPACE_SIZE,
    BOARD_SIZE,
    BaseTile,
    CENTER_SQ,
    DC,
    DR,
    ENDGAME_TOTAL_PLIES,
    EXIT_DESTINATIONS,
    HUNTER_TILES,
    INITIAL_TILE_COUNTS,
    MAX_NO_PROGRESS_PLIES,
    NUM_BASE_TILES,
    NUM_SQUARES,
    OBS_CHANNELS,
    OBS_SHAPE,
    OWNER_BLUE,
    OWNER_BROWN,
    PLAYER_BLUE,
    PLAYER_BROWN,
    SYM_DIR_PERM,
    SYM_INV,
    TILE_OWNER,
    TILE_POINTS,
    TILE_TO_BASE,
    TOTAL_ACTION_PLANES,
    TOTAL_TILES,
    TileType,
    decode_action,
    encode_flip,
    encode_move,
    hunter_dir,
    is_hunter,
    is_neutral_bird,
)

SCORE_NORM = 100.0
BLUE_INITIAL_OWN = 8.0   # 2 Bear + 6 Fox
BROWN_INITIAL_OWN = 10.0  # 2 Lumberjack + 8 Hunter

# Map TileType (0..11) -> observation channel (0..11)
TILE_TO_OBS_CHANNEL: Tuple[int, ...] = (
    0,   # EMPTY -> 0
    2,   # BEAR -> 2
    3,   # FOX -> 3
    4,   # LUMBERJACK -> 4
    5,   # HUNTER_N -> 5
    6,   # HUNTER_E -> 6
    7,   # HUNTER_S -> 7
    8,   # HUNTER_W -> 8
    9,   # PHEASANT -> 9
    10,  # DUCK -> 10
    11,  # TREE -> 11
    1,   # FACE_DOWN -> 1
)

EXIT_GATE_SQUARES = (0 * 7 + 3, 3 * 7 + 6, 6 * 7 + 3, 3 * 7 + 0)


def create_random_hidden_board(seed: Optional[int] = None) -> np.ndarray:
    """Create a 49-element shuffled hidden board with CENTER_SQ empty."""
    rng = np.random.default_rng(seed)
    tiles: List[int] = []
    tiles.extend([int(TileType.BEAR)] * INITIAL_TILE_COUNTS[BaseTile.BEAR])
    tiles.extend([int(TileType.FOX)] * INITIAL_TILE_COUNTS[BaseTile.FOX])
    tiles.extend([int(TileType.LUMBERJACK)] * INITIAL_TILE_COUNTS[BaseTile.LUMBERJACK])
    hunter_dirs = rng.integers(0, 4, size=INITIAL_TILE_COUNTS[BaseTile.HUNTER])
    for d in hunter_dirs:
        tiles.append(int(HUNTER_TILES[int(d)]))
    tiles.extend([int(TileType.PHEASANT)] * INITIAL_TILE_COUNTS[BaseTile.PHEASANT])
    tiles.extend([int(TileType.DUCK)] * INITIAL_TILE_COUNTS[BaseTile.DUCK])
    tiles.extend([int(TileType.TREE)] * INITIAL_TILE_COUNTS[BaseTile.TREE])

    arr = np.array(tiles, dtype=np.uint8)
    rng.shuffle(arr)

    hidden = np.zeros(NUM_SQUARES, dtype=np.uint8)
    idx = 0
    for sq in range(NUM_SQUARES):
        if sq != CENTER_SQ:
            hidden[sq] = arr[idx]
            idx += 1
    return hidden


def _can_capture(mover_tile: int, target_tile: int, direction: int) -> bool:
    """Return True if mover_tile can capture target_tile in the given direction."""
    if mover_tile == TileType.BEAR:
        return target_tile == TileType.LUMBERJACK or is_hunter(target_tile)
    if mover_tile == TileType.FOX:
        return target_tile == TileType.PHEASANT or target_tile == TileType.DUCK
    if mover_tile == TileType.LUMBERJACK:
        return target_tile == TileType.TREE
    if is_hunter(mover_tile):
        if direction != hunter_dir(mover_tile):
            return False
        return (
            target_tile == TileType.BEAR
            or target_tile == TileType.FOX
            or target_tile == TileType.PHEASANT
            or target_tile == TileType.DUCK
        )
    return False


def _is_moveable_by(tile: int, player: int) -> bool:
    """Return True if player can move this face-up tile (ignoring freeze)."""
    if tile == TileType.EMPTY or tile == TileType.FACE_DOWN or tile == TileType.TREE:
        return False
    owner = TILE_OWNER[tile]
    return owner == player or is_neutral_bird(tile)


def _max_range(tile: int) -> int:
    """Return maximum step distance for a moveable tile."""
    if tile == TileType.BEAR or tile == TileType.LUMBERJACK:
        return 1
    return 7


class HalaliEngine:
    """Exact 1:1 Brettspielnetz Halali game engine supporting real & belief modes."""

    def __init__(
        self,
        seed: Optional[int] = None,
        belief_mode: bool = False,
        hidden_board: Optional[Sequence[int]] = None,
    ) -> None:
        self.board = np.empty(NUM_SQUARES, dtype=np.uint8)
        self.hidden_board = np.empty(NUM_SQUARES, dtype=np.uint8)
        self.current_player: int = PLAYER_BLUE
        self.done: bool = False
        self.winner: Optional[int] = None
        self.belief_mode: bool = False
        self.scores: List[int] = [0, 0]
        self.face_down_count: int = TOTAL_TILES
        self.unrevealed_counts: List[int] = list(INITIAL_TILE_COUNTS)
        self.endgame_plies_left: int = 0
        self.no_progress_plies: int = 0
        self.frozen_bird_sq: int = -1
        self.pingpong_src: List[int] = [-1, -1]
        self.pingpong_dst: List[int] = [-1, -1]
        self.blue_own_count: int = 0
        self.brown_own_count: int = 0
        self.ply_count: int = 0
        self.reset(seed=seed, belief_mode=belief_mode, hidden_board=hidden_board)

    def reset(
        self,
        seed: Optional[int] = None,
        belief_mode: bool = False,
        hidden_board: Optional[Sequence[int]] = None,
    ) -> "HalaliEngine":
        """Reset to initial Halali starting position."""
        self.board.fill(TileType.FACE_DOWN)
        self.board[CENTER_SQ] = TileType.EMPTY
        self.belief_mode = bool(belief_mode)

        if self.belief_mode:
            self.hidden_board.fill(TileType.EMPTY)
        elif hidden_board is not None:
            if len(hidden_board) != NUM_SQUARES:
                raise ValueError(f"hidden_board must have length {NUM_SQUARES}")
            hb = np.asarray(hidden_board, dtype=np.uint8)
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
            np.copyto(self.hidden_board, hb)
        else:
            np.copyto(self.hidden_board, create_random_hidden_board(seed))

        self.current_player = PLAYER_BLUE
        self.done = False
        self.winner = None
        self.scores = [0, 0]
        self.face_down_count = TOTAL_TILES
        self.unrevealed_counts = list(INITIAL_TILE_COUNTS)
        self.endgame_plies_left = 0
        self.no_progress_plies = 0
        self.frozen_bird_sq = -1
        self.pingpong_src = [-1, -1]
        self.pingpong_dst = [-1, -1]
        self.blue_own_count = 0
        self.brown_own_count = 0
        self.ply_count = 0
        return self

    def clone(self) -> "HalaliEngine":
        """Return an independent deep copy of this game state."""
        other = HalaliEngine.__new__(HalaliEngine)
        other.board = self.board.copy()
        other.hidden_board = self.hidden_board.copy()
        other.current_player = self.current_player
        other.done = self.done
        other.winner = self.winner
        other.belief_mode = self.belief_mode
        other.scores = [self.scores[0], self.scores[1]]
        other.face_down_count = self.face_down_count
        other.unrevealed_counts = list(self.unrevealed_counts)
        other.endgame_plies_left = self.endgame_plies_left
        other.no_progress_plies = self.no_progress_plies
        other.frozen_bird_sq = self.frozen_bird_sq
        other.pingpong_src = [self.pingpong_src[0], self.pingpong_src[1]]
        other.pingpong_dst = [self.pingpong_dst[0], self.pingpong_dst[1]]
        other.blue_own_count = self.blue_own_count
        other.brown_own_count = self.brown_own_count
        other.ply_count = self.ply_count
        return other

    def to_belief_state(self) -> "HalaliEngine":
        """Return a cloned state stripped of hidden tiles (public belief mode)."""
        other = self.clone()
        other.belief_mode = True
        other.hidden_board.fill(TileType.EMPTY)
        return other

    def outcome(self, player: int = PLAYER_BLUE) -> float:
        """Return +1.0 for win, -1.0 for loss, 0.0 for draw from `player`'s view."""
        if not self.done or self.winner is None:
            raise RuntimeError("Game is not finished yet")
        if self.winner == 0:
            return 0.0
        if player == PLAYER_BLUE:
            return float(self.winner)
        return float(-self.winner)

    def _in_endphase(self) -> bool:
        return self.face_down_count == 0 and self.endgame_plies_left > 0

    def _has_any_legal_move(self) -> bool:
        """Fast check whether current_player has at least one legal move."""
        if self.done:
            return False
        if self.face_down_count > 0:
            return True

        p = self.current_player
        pp_src = self.pingpong_src[p]
        pp_dst = self.pingpong_dst[p]
        in_endphase = self._in_endphase()

        for sq in range(NUM_SQUARES):
            tile = int(self.board[sq])
            if not _is_moveable_by(tile, p):
                continue
            if sq == self.frozen_bird_sq:
                continue

            r, c = divmod(sq, BOARD_SIZE)
            max_d = _max_range(tile)
            is_own = TILE_OWNER[tile] == p

            for d in range(4):
                dr, dc = DR[d], DC[d]
                for dist in range(1, max_d + 1):
                    nr = r + dr * dist
                    nc = c + dc * dist
                    if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                        nsq = nr * BOARD_SIZE + nc
                        target = int(self.board[nsq])
                        if target == TileType.EMPTY:
                            if not (sq == pp_dst and nsq == pp_src):
                                return True
                        else:
                            if _can_capture(tile, target, d):
                                if not (sq == pp_dst and nsq == pp_src):
                                    return True
                            break
                    else:
                        if in_endphase and is_own and (nr, nc) in EXIT_DESTINATIONS:
                            return True
                        break
        return False

    def get_legal_mask(self) -> np.ndarray:
        """Return bool array of shape (1421,) indicating all legal actions."""
        mask = np.zeros(ACTION_SPACE_SIZE, dtype=bool)
        if self.done:
            return mask

        p = self.current_player
        pp_src = self.pingpong_src[p]
        pp_dst = self.pingpong_dst[p]
        in_endphase = self._in_endphase()

        for sq in range(NUM_SQUARES):
            tile = int(self.board[sq])
            if tile == TileType.FACE_DOWN:
                mask[sq] = True  # plane 0 flip
                continue

            if not _is_moveable_by(tile, p):
                continue
            if sq == self.frozen_bird_sq:
                continue

            r, c = divmod(sq, BOARD_SIZE)
            max_d = _max_range(tile)
            is_own = TILE_OWNER[tile] == p

            for d in range(4):
                dr, dc = DR[d], DC[d]
                for dist in range(1, max_d + 1):
                    nr = r + dr * dist
                    nc = c + dc * dist
                    if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                        nsq = nr * BOARD_SIZE + nc
                        target = int(self.board[nsq])
                        if target == TileType.EMPTY:
                            if not (sq == pp_dst and nsq == pp_src):
                                mask[encode_move(r, c, d, dist)] = True
                        else:
                            if _can_capture(tile, target, d):
                                if not (sq == pp_dst and nsq == pp_src):
                                    mask[encode_move(r, c, d, dist)] = True
                            break
                    else:
                        if in_endphase and is_own and (nr, nc) in EXIT_DESTINATIONS:
                            mask[encode_move(r, c, d, dist)] = True
                        break
        return mask

    def legal_actions(self) -> List[int]:
        """Return sorted list of legal action IDs."""
        return np.flatnonzero(self.get_legal_mask()).tolist()

    def get_flip_outcomes(self) -> List[Tuple[int, float]]:
        """Return [(tile_type, prob), ...] from exact remaining unrevealed counts."""
        if self.face_down_count <= 0:
            return []
        total = float(self.face_down_count)
        outcomes: List[Tuple[int, float]] = []

        if self.unrevealed_counts[BaseTile.BEAR] > 0:
            outcomes.append((int(TileType.BEAR), self.unrevealed_counts[BaseTile.BEAR] / total))
        if self.unrevealed_counts[BaseTile.FOX] > 0:
            outcomes.append((int(TileType.FOX), self.unrevealed_counts[BaseTile.FOX] / total))
        if self.unrevealed_counts[BaseTile.LUMBERJACK] > 0:
            outcomes.append(
                (int(TileType.LUMBERJACK), self.unrevealed_counts[BaseTile.LUMBERJACK] / total)
            )
        if self.unrevealed_counts[BaseTile.HUNTER] > 0:
            p_hunter = (self.unrevealed_counts[BaseTile.HUNTER] / total) * 0.25
            for ht in HUNTER_TILES:
                outcomes.append((int(ht), p_hunter))
        if self.unrevealed_counts[BaseTile.PHEASANT] > 0:
            outcomes.append(
                (int(TileType.PHEASANT), self.unrevealed_counts[BaseTile.PHEASANT] / total)
            )
        if self.unrevealed_counts[BaseTile.DUCK] > 0:
            outcomes.append((int(TileType.DUCK), self.unrevealed_counts[BaseTile.DUCK] / total))
        if self.unrevealed_counts[BaseTile.TREE] > 0:
            outcomes.append((int(TileType.TREE), self.unrevealed_counts[BaseTile.TREE] / total))

        return outcomes

    def _score_winner(self) -> int:
        if self.scores[PLAYER_BLUE] > self.scores[PLAYER_BROWN]:
            return 1
        if self.scores[PLAYER_BROWN] > self.scores[PLAYER_BLUE]:
            return -1
        return 0

    def _finalize_ply(self, was_in_endphase: bool) -> None:
        if was_in_endphase:
            self.endgame_plies_left -= 1
        elif self.face_down_count == 0:
            self.endgame_plies_left = ENDGAME_TOTAL_PLIES

        self.current_player = 1 - self.current_player
        self.ply_count += 1

        if self.no_progress_plies >= MAX_NO_PROGRESS_PLIES:
            self.done = True
            self.winner = 0
            return

        if self.face_down_count == 0 and (
            self.endgame_plies_left == 0
            or self.blue_own_count == 0
            or self.brown_own_count == 0
        ):
            self.done = True
            self.winner = self._score_winner()
            return

        if not self._has_any_legal_move():
            self.done = True
            self.winner = self._score_winner()

    def _apply_flip_transition(self, sq: int, tile_type: int) -> None:
        was_in_endphase = self.face_down_count == 0
        base = TILE_TO_BASE[TileType(tile_type)]
        if self.unrevealed_counts[base] <= 0:
            raise ValueError(f"No remaining unrevealed tiles for {TileType(tile_type).name}")

        self.board[sq] = tile_type
        self.hidden_board[sq] = TileType.EMPTY
        self.face_down_count -= 1
        self.unrevealed_counts[base] -= 1

        owner = TILE_OWNER[tile_type]
        if owner == OWNER_BLUE:
            self.blue_own_count += 1
        elif owner == OWNER_BROWN:
            self.brown_own_count += 1

        p = self.current_player
        self.pingpong_src[p] = -1
        self.pingpong_dst[p] = -1
        self.frozen_bird_sq = sq if is_neutral_bird(tile_type) else -1
        self.no_progress_plies = 0

        self._finalize_ply(was_in_endphase)

    def apply_flip_outcome(self, sq: int, tile_type: int) -> bool:
        """Apply a chance-node flip outcome at square `sq` revealing `tile_type`."""
        if self.done:
            raise ValueError("Cannot apply flip outcome: game is already over")
        if sq < 0 or sq >= NUM_SQUARES or self.board[sq] != TileType.FACE_DOWN:
            raise ValueError(f"Square {sq} is not face-down")
        if tile_type < TileType.BEAR or tile_type > TileType.TREE:
            raise ValueError(f"Invalid revealed tile_type: {tile_type}")

        if not self.belief_mode and int(self.hidden_board[sq]) != int(tile_type):
            self.belief_mode = True
            self.hidden_board.fill(TileType.EMPTY)

        self._apply_flip_transition(sq, int(tile_type))
        return self.done

    def step(self, action_id: int) -> bool:
        """Execute `action_id` in 0..1420 and return whether the game is done."""
        if self.done:
            raise ValueError("Cannot step: game is already over")

        is_flip, r, c, direction, dist = decode_action(action_id)
        sq = r * BOARD_SIZE + c

        if is_flip:
            if self.board[sq] != TileType.FACE_DOWN:
                raise ValueError(f"Illegal flip at ({r}, {c}): square is not face-down")
            if self.belief_mode:
                raise ValueError(
                    "Cannot step a flip action in belief_mode; use apply_flip_outcome(sq, tile_type)"
                )
            revealed = int(self.hidden_board[sq])
            self._apply_flip_transition(sq, revealed)
            return self.done

        p = self.current_player
        tile = int(self.board[sq])
        if not _is_moveable_by(tile, p):
            raise ValueError(f"Piece {tile} at ({r}, {c}) cannot be moved by player {p}")
        if sq == self.frozen_bird_sq:
            raise ValueError(f"Neutral bird at ({r}, {c}) is frozen this turn")
        if dist > _max_range(tile):
            raise ValueError(f"Distance {dist} exceeds max range for tile {tile}")

        dr, dc = DR[direction], DC[direction]
        # Verify clear path for steps 1..dist-1
        for k in range(1, dist):
            kr = r + dr * k
            kc = c + dc * k
            if not (0 <= kr < BOARD_SIZE and 0 <= kc < BOARD_SIZE):
                raise ValueError(f"Path leaves board before step {dist}")
            if self.board[kr * BOARD_SIZE + kc] != TileType.EMPTY:
                raise ValueError("Cannot jump over tiles")

        nr = r + dr * dist
        nc = c + dc * dist
        was_in_endphase = self.face_down_count == 0
        is_own = TILE_OWNER[tile] == p

        # Off-board exit check
        if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
            if not (self._in_endphase() and is_own and (nr, nc) in EXIT_DESTINATIONS):
                raise ValueError(f"Illegal off-board destination ({nr}, {nc})")

            self.board[sq] = TileType.EMPTY
            self.scores[p] += TILE_POINTS[tile]
            if is_own:
                if p == PLAYER_BLUE:
                    self.blue_own_count -= 1
                else:
                    self.brown_own_count -= 1

            self.pingpong_src[p] = -1
            self.pingpong_dst[p] = -1
            self.frozen_bird_sq = -1
            self.no_progress_plies = 0
            self._finalize_ply(was_in_endphase)
            return self.done

        # On-board move or capture
        nsq = nr * BOARD_SIZE + nc
        if sq == self.pingpong_dst[p] and nsq == self.pingpong_src[p]:
            raise ValueError("Illegal immediate own-color ping-pong move")

        target = int(self.board[nsq])
        captured = False
        if target != TileType.EMPTY:
            if not _can_capture(tile, target, direction):
                raise ValueError(f"Tile {tile} cannot capture {target} in dir {direction}")
            captured = True
            self.scores[p] += TILE_POINTS[target]
            target_owner = TILE_OWNER[target]
            if target_owner == OWNER_BLUE:
                self.blue_own_count -= 1
            elif target_owner == OWNER_BROWN:
                self.brown_own_count -= 1

            opp = 1 - p
            if nsq == self.pingpong_dst[opp]:
                self.pingpong_src[opp] = -1
                self.pingpong_dst[opp] = -1

        self.board[nsq] = tile
        self.board[sq] = TileType.EMPTY

        if is_own:
            self.pingpong_src[p] = sq
            self.pingpong_dst[p] = nsq
        else:
            self.pingpong_src[p] = -1
            self.pingpong_dst[p] = -1

        self.frozen_bird_sq = nsq if is_neutral_bird(tile) else -1
        if captured:
            self.no_progress_plies = 0
        else:
            self.no_progress_plies += 1

        self._finalize_ply(was_in_endphase)
        return self.done

    def encode_obs(self) -> np.ndarray:
        """Encode public state as float32 tensor of shape (36, 7, 7)."""
        obs = np.zeros(OBS_SHAPE, dtype=np.float32)
        flat = obs.reshape(OBS_CHANNELS, NUM_SQUARES)

        # Channels 0..11: board tile one-hot planes
        for sq in range(NUM_SQUARES):
            ch = TILE_TO_OBS_CHANNEL[int(self.board[sq])]
            flat[ch, sq] = 1.0

        # Channel 12: frozen neutral bird
        if self.frozen_bird_sq >= 0:
            flat[12, self.frozen_bird_sq] = 1.0

        # Channels 13..16: ping-pong squares relative to current player
        me = self.current_player
        opp = 1 - me
        if self.pingpong_src[me] >= 0:
            flat[13, self.pingpong_src[me]] = 1.0
        if self.pingpong_dst[me] >= 0:
            flat[14, self.pingpong_dst[me]] = 1.0
        if self.pingpong_src[opp] >= 0:
            flat[15, self.pingpong_src[opp]] = 1.0
        if self.pingpong_dst[opp] >= 0:
            flat[16, self.pingpong_dst[opp]] = 1.0

        # Channels 17..33: scalar broadcast planes
        if me == PLAYER_BLUE:
            obs[17].fill(1.0)
        obs[18].fill(self.scores[me] / SCORE_NORM)
        obs[19].fill(self.scores[opp] / SCORE_NORM)
        obs[20].fill((self.scores[me] - self.scores[opp]) / SCORE_NORM)
        obs[21].fill(self.face_down_count / float(TOTAL_TILES))
        if self._in_endphase():
            obs[22].fill(1.0)
        obs[23].fill(self.endgame_plies_left / float(ENDGAME_TOTAL_PLIES))
        obs[24].fill(self.no_progress_plies / float(MAX_NO_PROGRESS_PLIES))

        for i in range(NUM_BASE_TILES):
            obs[25 + i].fill(self.unrevealed_counts[i] / float(INITIAL_TILE_COUNTS[i]))

        obs[32].fill(self.blue_own_count / BLUE_INITIAL_OWN)
        obs[33].fill(self.brown_own_count / BROWN_INITIAL_OWN)

        # Channel 34: exit gate squares, Channel 35: center square
        for gsq in EXIT_GATE_SQUARES:
            flat[34, gsq] = 1.0
        flat[35, CENTER_SQ] = 1.0

        return obs


def _spatial_transform_2d(arr: np.ndarray, sym_id: int) -> np.ndarray:
    """Apply D4 symmetry sym_id (0..7) to trailing (..., 7, 7) axes."""
    if sym_id < 0 or sym_id >= 8:
        raise ValueError(f"sym_id must be in 0..7, got {sym_id}")
    if sym_id == 0:
        return arr.copy()
    if sym_id < 4:
        return np.rot90(arr, k=sym_id, axes=(-2, -1)).copy()
    flipped = np.flip(arr, axis=-1)
    k = sym_id - 4
    if k == 0:
        return flipped.copy()
    return np.rot90(flipped, k=k, axes=(-2, -1)).copy()


def transform_policy(policy: np.ndarray, sym_id: int) -> np.ndarray:
    """Apply exact D4 dihedral symmetry transform `sym_id` (0..7) to a policy."""
    if sym_id < 0 or sym_id >= 8:
        raise ValueError(f"sym_id must be in 0..7, got {sym_id}")

    was_flat = policy.ndim == 1
    pol_3d = policy.reshape(TOTAL_ACTION_PLANES, BOARD_SIZE, BOARD_SIZE)
    transformed_spatial = _spatial_transform_2d(pol_3d, sym_id)

    if sym_id == 0:
        new_pol = transformed_spatial
    else:
        perm = SYM_DIR_PERM[sym_id]
        new_pol = np.empty_like(transformed_spatial)
        new_pol[0] = transformed_spatial[0]  # flip plane
        for old_d in range(4):
            new_d = perm[old_d]
            old_start = 1 + old_d * 7
            new_start = 1 + new_d * 7
            new_pol[new_start : new_start + 7] = transformed_spatial[old_start : old_start + 7]

    if was_flat:
        return new_pol.reshape(ACTION_SPACE_SIZE)
    return new_pol


def transform_obs_policy(
    obs: np.ndarray,
    policy: Optional[np.ndarray],
    sym_id: int,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Apply exact D4 dihedral symmetry transform `sym_id` (0..7) to (obs, policy).

    Permutes Hunter rifle orientation channels (5..8) and movement policy planes
    (1..28) consistently with the spatial transformation.
    """
    if sym_id < 0 or sym_id >= 8:
        raise ValueError(f"sym_id must be in 0..7, got {sym_id}")

    new_obs = _spatial_transform_2d(obs, sym_id)
    if sym_id != 0:
        perm = SYM_DIR_PERM[sym_id]
        hunter_planes = new_obs[5:9].copy()
        for old_d in range(4):
            new_d = perm[old_d]
            new_obs[5 + new_d] = hunter_planes[old_d]

    if policy is None:
        return new_obs, None
    return new_obs, transform_policy(policy, sym_id)


def transform_action(action_id: int, sym_id: int) -> int:
    """Transform a single action_id under D4 symmetry sym_id (0..7)."""
    if sym_id < 0 or sym_id >= 8:
        raise ValueError(f"sym_id must be in 0..7, got {sym_id}")
    is_flip, r, c, direction, dist = decode_action(action_id)
    # Transform coordinates (r, c)
    if sym_id >= 4:
        c = (BOARD_SIZE - 1) - c
        k = sym_id - 4
    else:
        k = sym_id
    for _ in range(k):
        r, c = (BOARD_SIZE - 1) - c, r

    if is_flip:
        return encode_flip(r, c)
    new_dir = SYM_DIR_PERM[sym_id][direction]
    return encode_move(r, c, new_dir, dist)


def untransform_policy(policy: np.ndarray, sym_id: int) -> np.ndarray:
    """Invert symmetry transform `sym_id` on a policy vector/tensor."""
    return transform_policy(policy, SYM_INV[sym_id])


def _build_symmetry_tables() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute flat gather/forward index tables for vectorized 8x D4 symmetry."""
    obs_idx = np.arange(OBS_CHANNELS * NUM_SQUARES, dtype=np.int64).reshape(OBS_SHAPE)
    act_idx = np.arange(ACTION_SPACE_SIZE, dtype=np.int64)
    obs_map = np.empty((8, OBS_CHANNELS * NUM_SQUARES), dtype=np.int64)
    act_map = np.empty((8, ACTION_SPACE_SIZE), dtype=np.int64)
    act_fwd = np.empty((8, ACTION_SPACE_SIZE), dtype=np.int64)
    for sym_id in range(8):
        t_obs, t_act = transform_obs_policy(obs_idx, act_idx, sym_id)
        obs_map[sym_id] = t_obs.reshape(-1)
        act_map[sym_id] = t_act.reshape(-1)
        act_fwd[sym_id] = np.array(
            [transform_action(a, sym_id) for a in range(ACTION_SPACE_SIZE)],
            dtype=np.int64,
        )
    return obs_map, act_map, act_fwd


SYM_OBS_MAP, SYM_ACT_MAP, SYM_ACT_FWD = _build_symmetry_tables()


def transform_obs_batch(obs_batch: np.ndarray, syms: np.ndarray) -> np.ndarray:
    """Vectorized D4 symmetry transform on a batch of observations (B, 36, 7, 7)."""
    bs = obs_batch.shape[0]
    flat = obs_batch.reshape(bs, -1)
    return np.take_along_axis(flat, SYM_OBS_MAP[syms], axis=1).reshape(bs, *OBS_SHAPE)


def transform_policy_batch(pol_batch: np.ndarray, syms: np.ndarray) -> np.ndarray:
    """Vectorized D4 symmetry transform on a batch of policy/mask vectors (B, 1421)."""
    return np.take_along_axis(pol_batch, SYM_ACT_MAP[syms], axis=1)


def transform_action_batch(act_batch: np.ndarray, syms: np.ndarray) -> np.ndarray:
    """Vectorized D4 symmetry transform on a batch of scalar action IDs (B,)."""
    return SYM_ACT_FWD[syms, act_batch]
