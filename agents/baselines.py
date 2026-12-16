"""Classical non-search baseline agents for Halali."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import numpy as np

from agents.base import Agent
from halali.constants import (
    BOARD_SIZE,
    BaseTile,
    CENTER_SQ,
    DC,
    DR,
    NUM_SQUARES,
    OWNER_BLUE,
    OWNER_BROWN,
    PLAYER_BLUE,
    PLAYER_BROWN,
    TILE_OWNER,
    TILE_POINTS,
    TileType,
    decode_action,
    hunter_dir,
    is_hunter,
    is_neutral_bird,
)
from halali.fast_engine import FastHalaliEngine

EXIT_GATES: Tuple[Tuple[int, int], ...] = ((0, 3), (6, 3), (3, 0), (3, 6))
EXIT_GATE_SQS: Tuple[int, ...] = (3, 45, 21, 27)
_ROW_COL: Tuple[Tuple[int, int], ...] = tuple(divmod(sq, BOARD_SIZE) for sq in range(NUM_SQUARES))
_GATE_DIST: Tuple[int, ...] = tuple(
    min(abs(r - gr) + abs(c - gc) for gr, gc in EXIT_GATES) for r, c in _ROW_COL
)


def _manhattan_to_nearest_gate(r: int, c: int) -> int:
    return min(abs(r - gr) + abs(c - gc) for gr, gc in EXIT_GATES)


def _is_square_threatened_by(board: Sequence[int], sq: int, attacker: int) -> bool:
    """Return True if an own piece of defender at `sq` can be immediately captured by `attacker`."""
    r, c = divmod(sq, BOARD_SIZE)
    if attacker == PLAYER_BROWN:
        # Brown threatens Blue Bears/Foxes (and birds) ONLY via Hunter rifle lines.
        # Note: Lumberjacks only chop Trees, not Blue pieces.
        for d in range(4):
            opp_dir = (d + 2) & 3  # Hunter looking back toward `sq`
            dr, dc = DR[d], DC[d]
            for dist in range(1, BOARD_SIZE):
                nr, nc = r + dr * dist, c + dc * dist
                if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
                    break
                t = int(board[nr * BOARD_SIZE + nc])
                if t == TileType.EMPTY:
                    continue
                if is_hunter(t) and hunter_dir(t) == opp_dir:
                    return True
                break
        return False
    else:
        # Blue threatens Brown Lumberjacks/Hunters ONLY via orthogonally adjacent Bear.
        # Note: Foxes only capture Pheasant/Duck, not Brown pieces.
        for d in range(4):
            nr, nc = r + DR[d], c + DC[d]
            if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                if int(board[nr * BOARD_SIZE + nc]) == TileType.BEAR:
                    return True
        return False


class RandomAgent(Agent):
    """Uniformly samples a legal action."""

    def __init__(self, name: str = "Random") -> None:
        self.name = name

    def select_action(self, state: FastHalaliEngine, rng: np.random.Generator) -> int:
        actions = state.legal_actions()
        if not actions:
            raise RuntimeError("No legal actions available")
        idx = int(rng.integers(0, len(actions)))
        return int(actions[idx])


class GreedyCaptureAgent(Agent):
    """Greedy tactical baseline: takes highest-value capture/exit, else flips/moves safely."""

    def __init__(self, name: str = "GreedyCapture") -> None:
        self.name = name

    def select_action(self, state: FastHalaliEngine, rng: np.random.Generator) -> int:
        actions = state.legal_actions()
        if not actions:
            raise RuntimeError("No legal actions available")

        board = [int(x) for x in state.board]
        me = state.current_player
        opp = 1 - me
        face_down = state.face_down_count

        best_captures: List[Tuple[Tuple[int, int, int, int], int]] = []
        safe_escapes: List[int] = []
        flips: List[int] = []
        safe_moves: List[int] = []
        unsafe_moves: List[int] = []

        for act in actions:
            is_flip, r, c, direction, dist = decode_action(act)
            if is_flip:
                flips.append(act)
                continue

            sq = r * BOARD_SIZE + c
            tile = board[sq]
            is_own = TILE_OWNER[tile] == me
            nr = r + DR[direction] * dist
            nc = c + DC[direction] * dist

            if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
                # Off-board exit in endphase: always safe and scores TILE_POINTS[tile]
                gain = int(TILE_POINTS[tile])
                best_captures.append(((gain, 1, 1, 0), act))
                continue

            nsq = nr * BOARD_SIZE + nc
            target = board[nsq]
            gain = int(TILE_POINTS[target]) if target != TileType.EMPTY else 0

            # Simulate destination occupancy to check immediate threat
            was_threatened = is_own and _is_square_threatened_by(board, sq, opp)
            board[sq] = int(TileType.EMPTY)
            is_safe_dest = True
            if is_own:
                is_safe_dest = not _is_square_threatened_by(board, nsq, opp)
            board[sq] = tile

            if gain > 0:
                best_captures.append(
                    ((gain, 0, 1 if is_safe_dest else 0, 1 if was_threatened else 0), act)
                )
            elif is_safe_dest:
                if was_threatened:
                    safe_escapes.append(act)
                else:
                    safe_moves.append(act)
            else:
                unsafe_moves.append(act)

        if best_captures:
            max_key = max(k for k, _ in best_captures)
            top = [a for k, a in best_captures if k == max_key]
            return int(top[int(rng.integers(0, len(top)))])

        if safe_escapes:
            return int(safe_escapes[int(rng.integers(0, len(safe_escapes)))])

        if flips and (face_down > 0):
            # Prefer flipping over aimless wandering when tiles remain, or mix lightly
            if not safe_moves or rng.random() < 0.85:
                return int(flips[int(rng.integers(0, len(flips)))])

        if safe_moves:
            return int(safe_moves[int(rng.integers(0, len(safe_moves)))])

        if flips:
            return int(flips[int(rng.integers(0, len(flips)))])

        return int(unsafe_moves[int(rng.integers(0, len(unsafe_moves)))])


def _score_flip_square_relevance(board: Sequence[int], sq: int) -> Tuple[int, int]:
    """Score a face-down square's tactical relevance + zone bucket for deduplication."""
    r, c = divmod(sq, BOARD_SIZE)
    rel = 0
    for d in range(4):
        opp_dir = (d + 2) & 3
        dr, dc = DR[d], DC[d]
        for dist in range(1, BOARD_SIZE):
            nr, nc = r + dr * dist, c + dc * dist
            if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
                break
            t = int(board[nr * BOARD_SIZE + nc])
            if t == TileType.EMPTY:
                continue
            if dist == 1 and t in (TileType.BEAR, TileType.LUMBERJACK, TileType.TREE):
                rel += 4
            if is_hunter(t) and hunter_dir(t) == opp_dir:
                rel += 6
            elif t == TileType.FOX:
                rel += 2
            break

    # Zone bucket for uninvolved squares
    if sq in EXIT_GATE_SQS:
        zone = 100
        rel += 2
    elif (r in (0, 6)) and (c in (0, 6)):
        zone = 1
    elif r in (0, 6) or c in (0, 6):
        zone = 2
    elif abs(r - 3) + abs(c - 3) == 1:
        zone = 3
        rel += 1
    else:
        zone = 4
    return (rel, zone)


def _select_candidate_flips(board: Sequence[int], flips: List[int], max_flips: int = 16) -> List[int]:
    """Keep all tactically relevant flips + representative zone squares up to max_flips."""
    if len(flips) <= max_flips:
        return flips

    scored = []
    for sq in flips:
        rel, zone = _score_flip_square_relevance(board, sq)
        scored.append((rel, zone, sq))

    # Keep top tactically relevant squares, ensuring zone diversity among ties
    scored.sort(key=lambda x: (-x[0], x[1], x[2]))
    chosen: List[int] = []
    seen_zero_zones = set()
    for rel, zone, sq in scored:
        if rel > 0:
            chosen.append(sq)
        elif zone not in seen_zero_zones:
            seen_zero_zones.add(zone)
            chosen.append(sq)
        if len(chosen) >= max_flips:
            break

    if len(chosen) < max_flips:
        chosen_set = set(chosen)
        for _, _, sq in scored:
            if sq not in chosen_set:
                chosen.append(sq)
                if len(chosen) >= max_flips:
                    break
    return chosen


def evaluate_strategic_state(state: FastHalaliEngine, perspective: int) -> float:
    """Evaluate a public Markov state from `perspective`'s point of view."""
    st = state._state
    if st.done:
        w = st.winner
        if w == 0:
            return 0.0
        win_sign = 1.0 if (w == 1 and perspective == PLAYER_BLUE) or (w == -1 and perspective == PLAYER_BROWN) else -1.0
        return win_sign * 1000.0 + (st.scores[perspective] - st.scores[1 - perspective]) * 0.5

    board = st.board
    me = perspective
    next_p = st.current_player
    fd = st.face_down_count
    in_endphase = (fd == 0 and st.endgame_plies_left > 0)
    reveal_progress = 1.0 - (fd / 48.0)

    # 1. Banked score difference
    val_blue = float(st.scores[PLAYER_BLUE] - st.scores[PLAYER_BROWN]) * 1.15

    # Remaining plies for each player in endphase
    if in_endphase:
        blue_moves_left = (st.endgame_plies_left + (1 if next_p == PLAYER_BLUE else 0)) // 2
        brown_moves_left = (st.endgame_plies_left + (1 if next_p == PLAYER_BROWN else 0)) // 2
    else:
        blue_moves_left = 99
        brown_moves_left = 99

    blue_mobility = 0
    brown_mobility = 0
    blue_foxes = 0
    brown_ljs = 0
    brown_hunters = 0

    for sq in range(NUM_SQUARES):
        t = board[sq]
        if t == 0 or t >= 8:  # EMPTY(0), PHEASANT(8), DUCK(9), TREE(10), FACE_DOWN(11)
            continue

        r, c = _ROW_COL[sq]

        if t == TileType.BEAR:
            val_blue += 6.0
            d_gate = _GATE_DIST[sq]
            if in_endphase:
                if d_gate + 1 <= blue_moves_left:
                    val_blue += 5.0 - 0.8 * d_gate
                else:
                    val_blue -= 1.5
            else:
                val_blue += reveal_progress * (3.0 - 0.5 * d_gate)

            # Threat check: Hunter rifle lines
            if _is_square_threatened_by(board, sq, PLAYER_BROWN):
                val_blue -= 7.5 if next_p == PLAYER_BROWN else 2.5

            # Bear adjacency attacks & mobility
            for d in range(4):
                nr, nc = r + DR[d], c + DC[d]
                if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                    nt = board[nr * BOARD_SIZE + nc]
                    if nt == TileType.EMPTY:
                        blue_mobility += 1
                    elif nt == TileType.LUMBERJACK or is_hunter(nt):
                        val_blue += 3.8 if next_p == PLAYER_BLUE else 1.4

        elif t == TileType.FOX:
            blue_foxes += 1
            val_blue += 3.2
            # Alignment with exit lanes (r==3 or c==3)
            if r == 3 or c == 3:
                val_blue += 0.6 + 0.8 * reveal_progress
            if _is_square_threatened_by(board, sq, PLAYER_BROWN):
                val_blue -= 4.0 if next_p == PLAYER_BROWN else 1.2

            for d in range(4):
                dr, dc = DR[d], DC[d]
                for dist in range(1, BOARD_SIZE):
                    nr, nc = r + dr * dist, c + dc * dist
                    if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
                        break
                    nt = board[nr * BOARD_SIZE + nc]
                    if nt == TileType.EMPTY:
                        blue_mobility += 1
                    else:
                        if nt == TileType.PHEASANT:
                            val_blue += 2.0 if next_p == PLAYER_BLUE else 0.7
                        elif nt == TileType.DUCK:
                            val_blue += 1.4 if next_p == PLAYER_BLUE else 0.5
                        break

        elif t == TileType.LUMBERJACK:
            brown_ljs += 1
            val_blue -= 2.8
            d_gate = _GATE_DIST[sq]
            if in_endphase:
                if d_gate + 1 <= brown_moves_left:
                    val_blue -= (2.8 - 0.45 * d_gate)
                else:
                    val_blue += 0.8
            else:
                val_blue -= reveal_progress * (1.4 - 0.25 * d_gate)

            if _is_square_threatened_by(board, sq, PLAYER_BLUE):
                val_blue += 4.0 if next_p == PLAYER_BLUE else 1.4

            for d in range(4):
                nr, nc = r + DR[d], c + DC[d]
                if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE:
                    nt = board[nr * BOARD_SIZE + nc]
                    if nt == TileType.EMPTY:
                        brown_mobility += 1
                    elif nt == TileType.TREE:
                        val_blue -= 1.5 if next_p == PLAYER_BROWN else 0.6

        elif is_hunter(t):
            brown_hunters += 1
            val_blue -= 3.6
            hd = hunter_dir(t)
            if r == 3 or c == 3:
                val_blue -= (0.6 + 0.8 * reveal_progress)

            if _is_square_threatened_by(board, sq, PLAYER_BLUE):
                val_blue += 4.2 if next_p == PLAYER_BLUE else 1.4

            for d in range(4):
                dr, dc = DR[d], DC[d]
                for dist in range(1, BOARD_SIZE):
                    nr, nc = r + dr * dist, c + dc * dist
                    if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
                        break
                    nt = board[nr * BOARD_SIZE + nc]
                    if nt == TileType.EMPTY:
                        brown_mobility += 1
                    else:
                        if d == hd:
                            if nt == TileType.BEAR:
                                val_blue -= 6.5 if next_p == PLAYER_BROWN else 2.2
                            elif nt == TileType.FOX:
                                val_blue -= 3.5 if next_p == PLAYER_BROWN else 1.2
                            elif nt == TileType.PHEASANT:
                                val_blue -= 2.0 if next_p == PLAYER_BROWN else 0.7
                            elif nt == TileType.DUCK:
                                val_blue -= 1.4 if next_p == PLAYER_BROWN else 0.5
                        break

    # Mobility & unrevealed-pool synergy
    val_blue += 0.06 * (blue_mobility - brown_mobility)
    if fd > 0:
        unrev = st.unrevealed_counts
        # Having predators when prey still unrevealed gives future scoring expectation
        val_blue -= 0.12 * min(brown_ljs, unrev[BaseTile.TREE])
        val_blue += 0.08 * min(blue_foxes, unrev[BaseTile.PHEASANT] + unrev[BaseTile.DUCK])
        val_blue -= 0.08 * min(brown_hunters, unrev[BaseTile.PHEASANT] + unrev[BaseTile.DUCK])

    return val_blue if me == PLAYER_BLUE else -val_blue


class StrategicHeuristicAgent(Agent):
    """1-ply lookahead heuristic agent over post-move and expected post-flip states."""

    def __init__(self, max_flip_candidates: int = 5, name: str = "StrategicHeuristic") -> None:
        self.name = name
        self.max_flip_candidates = max_flip_candidates

    def select_action(self, state: FastHalaliEngine, rng: np.random.Generator) -> int:
        actions = state.legal_actions()
        if not actions:
            raise RuntimeError("No legal actions available")

        me = state.current_player
        board = [int(x) for x in state.board]
        flips: List[int] = []
        moves: List[int] = []
        for a in actions:
            if a < NUM_SQUARES:
                flips.append(a)
            else:
                moves.append(a)

        flip_candidates = _select_candidate_flips(board, flips, self.max_flip_candidates)
        flip_outcomes = state.get_flip_outcomes() if flip_candidates else []

        best_val = -1e18
        best_actions: List[int] = []
        child = state.clone()
        copy_fn = state._lib.halali_copy

        # Evaluate deterministic moves/exits via exact 1-ply C++ state copy + step
        for act in moves:
            copy_fn(state._ptr, child._ptr)
            child.step(act)
            val = evaluate_strategic_state(child, me)
            if val > best_val + 1e-6:
                best_val = val
                best_actions = [act]
            elif abs(val - best_val) <= 1e-6:
                best_actions.append(act)

        # Evaluate expected flip value over remaining unrevealed tile probabilities
        for sq in flip_candidates:
            exp_val = 0.0
            for tile_type, prob in flip_outcomes:
                copy_fn(state._ptr, child._ptr)
                child.apply_flip_outcome(sq, tile_type)
                exp_val += prob * evaluate_strategic_state(child, me)
            if exp_val > best_val + 1e-6:
                best_val = exp_val
                best_actions = [sq]
            elif abs(exp_val - best_val) <= 1e-6:
                best_actions.append(sq)

        return int(best_actions[int(rng.integers(0, len(best_actions)))])
