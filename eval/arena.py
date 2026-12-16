"""Duplicate Paired-Board Evaluation Harness, Behavioral Telemetry, and Bradley-Terry Elo."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
import math
import multiprocessing
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from agents.base import Agent
from halali.constants import (
    BOARD_SIZE,
    DC,
    DR,
    MAX_NO_PROGRESS_PLIES,
    NUM_SQUARES,
    PLAYER_BLUE,
    PLAYER_BROWN,
    TileType,
    decode_action,
    is_hunter,
    is_neutral_bird,
)
from halali.engine import create_random_hidden_board
from halali.fast_engine import FastHalaliEngine

EXIT_GATES: Tuple[Tuple[int, int], ...] = ((0, 3), (6, 3), (3, 0), (3, 6))


@dataclass
class GameTelemetry:
    """Detailed outcome and behavioral telemetry for a single Halali game."""

    board_seed: int
    blue_name: str
    brown_name: str
    winner: int  # +1 Blue, -1 Brown, 0 Draw
    blue_score: int
    brown_score: int
    plies: int
    last_flip_ply: Optional[int]
    end_reason: str  # endphase_10 | empty_color | no_moves | draw_50

    early_flips_total: int = 0
    early_actions_total: int = 0
    mid_flips_total: int = 0
    mid_actions_total: int = 0

    early_flips_by_player: Tuple[int, int] = (0, 0)
    early_actions_by_player: Tuple[int, int] = (0, 0)
    mid_flips_by_player: Tuple[int, int] = (0, 0)
    mid_actions_by_player: Tuple[int, int] = (0, 0)

    trees_chopped_by_brown: int = 0
    bears_shot_by_brown: int = 0
    humans_eaten_by_blue: int = 0
    bears_exited_by_blue: int = 0
    foxes_exited_by_blue: int = 0
    humans_exited_by_brown: int = 0

    bear_exit_dists_at_endphase: List[int] = field(default_factory=list)
    neutral_bird_moves_blue: int = 0
    neutral_bird_moves_brown: int = 0

    move_count_by_player: Tuple[int, int] = (0, 0)
    think_time_sec_by_player: Tuple[float, float] = (0.0, 0.0)


@dataclass
class MatchupSummary:
    """Aggregated duplicate-matchup statistics for agent A vs agent B."""

    agent_a: str
    agent_b: str
    paired_boards: int
    games_played: int

    a_wins: int
    a_draws: int
    a_losses: int
    a_win_rate: float  # (wins + 0.5 * draws) / games

    a_blue_wins: int
    a_blue_draws: int
    a_blue_losses: int
    a_brown_wins: int
    a_brown_draws: int
    a_brown_losses: int

    pair_a_wins: int
    pair_draws: int
    pair_b_wins: int

    a_mean_score: float
    b_mean_score: float
    a_mean_score_diff: float
    a_blue_score_diff: float
    a_brown_score_diff: float

    telemetry: Dict[str, Any]


def play_game(
    blue_agent: Agent,
    brown_agent: Agent,
    hidden_board: Sequence[int],
    board_seed: int,
    rng_seed: int = 0,
    max_plies_safety: int = 2500,
) -> GameTelemetry:
    """Play a single game on `hidden_board` enforcing zero-cheating belief states."""
    env = FastHalaliEngine(hidden_board=hidden_board)
    blue_agent.reset()
    brown_agent.reset()
    rngs = [
        np.random.default_rng(rng_seed * 2 + 101),
        np.random.default_rng(rng_seed * 2 + 102),
    ]
    agents = [blue_agent, brown_agent]

    early_flips = [0, 0]
    early_actions = [0, 0]
    mid_flips = [0, 0]
    mid_actions = [0, 0]
    move_counts = [0, 0]
    think_times = [0.0, 0.0]

    trees_chopped = 0
    bears_shot = 0
    humans_eaten = 0
    bears_exited = 0
    foxes_exited = 0
    humans_exited = 0
    bird_moves = [0, 0]
    last_flip_ply: Optional[int] = None
    bear_exit_dists: List[int] = []

    while not env.done:
        if env.ply_count >= max_plies_safety:
            raise RuntimeError(f"Game exceeded safety limit {max_plies_safety} plies")

        p = env.current_player
        ply_idx = env.ply_count
        prev_fd = env.face_down_count

        # Zero-cheating enforcement: pass public belief state with hidden_board zeroed
        belief = env.to_belief_state()
        t0 = time.perf_counter()
        action = int(agents[p].select_action(belief, rngs[p]))
        dt = time.perf_counter() - t0

        move_counts[p] += 1
        think_times[p] += dt

        is_flip, r, c, direction, dist = decode_action(action)
        if ply_idx < 30:
            early_actions[p] += 1
            if is_flip:
                early_flips[p] += 1
        elif ply_idx < 60:
            mid_actions[p] += 1
            if is_flip:
                mid_flips[p] += 1

        if not is_flip:
            sq = r * BOARD_SIZE + c
            mover = int(env.board[sq])
            if is_neutral_bird(mover):
                bird_moves[p] += 1

            nr = r + DR[direction] * dist
            nc = c + DC[direction] * dist
            if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
                if mover == TileType.BEAR:
                    bears_exited += 1
                elif mover == TileType.FOX:
                    foxes_exited += 1
                elif mover == TileType.LUMBERJACK or is_hunter(mover):
                    humans_exited += 1
            else:
                target = int(env.board[nr * BOARD_SIZE + nc])
                if target != TileType.EMPTY:
                    if p == PLAYER_BROWN and target == TileType.TREE:
                        trees_chopped += 1
                    elif p == PLAYER_BROWN and target == TileType.BEAR:
                        bears_shot += 1
                    elif p == PLAYER_BLUE and (
                        target == TileType.LUMBERJACK or is_hunter(target)
                    ):
                        humans_eaten += 1

        env.step(action)

        if prev_fd == 1 and env.face_down_count == 0:
            last_flip_ply = env.ply_count
            board_arr = env.board
            for sq in range(NUM_SQUARES):
                if int(board_arr[sq]) == TileType.BEAR:
                    br, bc = divmod(sq, BOARD_SIZE)
                    d_gate = min(abs(br - gr) + abs(bc - gc) for gr, gc in EXIT_GATES)
                    bear_exit_dists.append(d_gate)

    if env.no_progress_plies >= MAX_NO_PROGRESS_PLIES:
        end_reason = "draw_50"
    elif env.face_down_count == 0 and (
        env.blue_own_count == 0 or env.brown_own_count == 0
    ):
        end_reason = "empty_color"
    elif env.face_down_count == 0 and env.endgame_plies_left == 0:
        end_reason = "endphase_10"
    else:
        end_reason = "no_moves"

    scores = env.scores
    winner = int(env.winner if env.winner is not None else 0)

    return GameTelemetry(
        board_seed=board_seed,
        blue_name=blue_agent.name,
        brown_name=brown_agent.name,
        winner=winner,
        blue_score=int(scores[PLAYER_BLUE]),
        brown_score=int(scores[PLAYER_BROWN]),
        plies=int(env.ply_count),
        last_flip_ply=last_flip_ply,
        end_reason=end_reason,
        early_flips_total=early_flips[0] + early_flips[1],
        early_actions_total=early_actions[0] + early_actions[1],
        mid_flips_total=mid_flips[0] + mid_flips[1],
        mid_actions_total=mid_actions[0] + mid_actions[1],
        early_flips_by_player=(early_flips[0], early_flips[1]),
        early_actions_by_player=(early_actions[0], early_actions[1]),
        mid_flips_by_player=(mid_flips[0], mid_flips[1]),
        mid_actions_by_player=(mid_actions[0], mid_actions[1]),
        trees_chopped_by_brown=trees_chopped,
        bears_shot_by_brown=bears_shot,
        humans_eaten_by_blue=humans_eaten,
        bears_exited_by_blue=bears_exited,
        foxes_exited_by_blue=foxes_exited,
        humans_exited_by_brown=humans_exited,
        bear_exit_dists_at_endphase=bear_exit_dists,
        neutral_bird_moves_blue=bird_moves[0],
        neutral_bird_moves_brown=bird_moves[1],
        move_count_by_player=(move_counts[0], move_counts[1]),
        think_time_sec_by_player=(think_times[0], think_times[1]),
    )


def summarize_games(games: Sequence[GameTelemetry], blue_perspective_all: bool = False) -> Dict[str, Any]:
    """Aggregate behavioral telemetry across a collection of GameTelemetry records."""
    n = len(games)
    if n == 0:
        return {}

    end_reasons = {"endphase_10": 0, "empty_color": 0, "no_moves": 0, "draw_50": 0}
    last_flips: List[int] = []
    bear_dists: List[int] = []

    early_f = 0
    early_a = 0
    mid_f = 0
    mid_a = 0

    for g in games:
        end_reasons[g.end_reason] = end_reasons.get(g.end_reason, 0) + 1
        if g.last_flip_ply is not None:
            last_flips.append(g.last_flip_ply)
        bear_dists.extend(g.bear_exit_dists_at_endphase)
        early_f += g.early_flips_total
        early_a += g.early_actions_total
        mid_f += g.mid_flips_total
        mid_a += g.mid_actions_total

    blue_wins = sum(1 for g in games if g.winner == 1)
    brown_wins = sum(1 for g in games if g.winner == -1)
    draws = sum(1 for g in games if g.winner == 0)

    total_moves_blue = sum(g.move_count_by_player[0] for g in games)
    total_time_blue = sum(g.think_time_sec_by_player[0] for g in games)
    total_moves_brown = sum(g.move_count_by_player[1] for g in games)
    total_time_brown = sum(g.think_time_sec_by_player[1] for g in games)

    return {
        "games": n,
        "blue_wins": blue_wins,
        "brown_wins": brown_wins,
        "draws": draws,
        "blue_win_rate": (blue_wins + 0.5 * draws) / n,
        "brown_win_rate": (brown_wins + 0.5 * draws) / n,
        "mean_blue_score": sum(g.blue_score for g in games) / n,
        "mean_brown_score": sum(g.brown_score for g in games) / n,
        "mean_blue_score_diff": sum(g.blue_score - g.brown_score for g in games) / n,
        "avg_plies": sum(g.plies for g in games) / n,
        "last_flip_ply": (sum(last_flips) / len(last_flips)) if last_flips else None,
        "endphase_reached_rate": len(last_flips) / n,
        "early_flip_rate": (early_f / early_a) if early_a > 0 else 0.0,
        "mid_flip_rate": (mid_f / mid_a) if mid_a > 0 else 0.0,
        "trees_chopped_by_brown": sum(g.trees_chopped_by_brown for g in games) / n,
        "bears_shot_by_brown": sum(g.bears_shot_by_brown for g in games) / n,
        "humans_eaten_by_blue": sum(g.humans_eaten_by_blue for g in games) / n,
        "bears_exited_by_blue": sum(g.bears_exited_by_blue for g in games) / n,
        "foxes_exited_by_blue": sum(g.foxes_exited_by_blue for g in games) / n,
        "humans_exited_by_brown": sum(g.humans_exited_by_brown for g in games) / n,
        "bear_exit_dist_at_endphase": (
            (sum(bear_dists) / len(bear_dists)) if bear_dists else None
        ),
        "bears_alive_at_endphase_avg": len(bear_dists) / max(1, len(last_flips)),
        "neutral_bird_moves_blue": sum(g.neutral_bird_moves_blue for g in games) / n,
        "neutral_bird_moves_brown": sum(g.neutral_bird_moves_brown for g in games) / n,
        "end_reason_counts": end_reasons,
        "blue_avg_move_time_ms": (
            (1000.0 * total_time_blue / total_moves_blue) if total_moves_blue > 0 else 0.0
        ),
        "brown_avg_move_time_ms": (
            (1000.0 * total_time_brown / total_moves_brown) if total_moves_brown > 0 else 0.0
        ),
    }


_FORK_AGENT_A: Optional[Agent] = None
_FORK_AGENT_B: Optional[Agent] = None


def _play_pair(
    agent_a: Agent,
    agent_b: Agent,
    bseed: int,
) -> Tuple[GameTelemetry, GameTelemetry]:
    hidden = create_random_hidden_board(bseed)
    g1 = play_game(agent_a, agent_b, hidden, board_seed=bseed, rng_seed=bseed * 10 + 1)
    g2 = play_game(agent_b, agent_a, hidden, board_seed=bseed, rng_seed=bseed * 10 + 2)
    return g1, g2


def _fork_pair_worker(bseed: int) -> Tuple[GameTelemetry, GameTelemetry]:
    assert _FORK_AGENT_A is not None and _FORK_AGENT_B is not None
    return _play_pair(_FORK_AGENT_A, _FORK_AGENT_B, bseed)


def _fork_single_worker(bseed: int) -> GameTelemetry:
    assert _FORK_AGENT_A is not None and _FORK_AGENT_B is not None
    hidden = create_random_hidden_board(bseed)
    return play_game(_FORK_AGENT_A, _FORK_AGENT_B, hidden, board_seed=bseed, rng_seed=bseed * 7 + 3)


def play_duplicate_match(
    agent_a: Agent,
    agent_b: Agent,
    num_paired_boards: int = 40,
    base_seed: int = 0,
    workers: int = 1,
) -> Tuple[MatchupSummary, List[GameTelemetry]]:
    """Play `num_paired_boards` duplicate pairs (A=Blue/B=Brown and B=Blue/A=Brown)."""
    global _FORK_AGENT_A, _FORK_AGENT_B
    games: List[GameTelemetry] = []

    a_blue_w = a_blue_d = a_blue_l = 0
    a_brown_w = a_brown_d = a_brown_l = 0
    pair_a_w = pair_d = pair_b_w = 0

    a_scores: List[int] = []
    b_scores: List[int] = []
    a_blue_diffs: List[int] = []
    a_brown_diffs: List[int] = []

    seeds = [base_seed + i for i in range(num_paired_boards)]
    if workers > 1:
        _FORK_AGENT_A = agent_a
        _FORK_AGENT_B = agent_b
        try:
            ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                pairs = list(ex.map(_fork_pair_worker, seeds))
        finally:
            _FORK_AGENT_A = None
            _FORK_AGENT_B = None
    else:
        pairs = [_play_pair(agent_a, agent_b, bs) for bs in seeds]

    for g1, g2 in pairs:
        # Game 1: A = Blue, B = Brown
        games.append(g1)

        if g1.winner == 1:
            a_blue_w += 1
            pts1 = 1.0
        elif g1.winner == 0:
            a_blue_d += 1
            pts1 = 0.5
        else:
            a_blue_l += 1
            pts1 = 0.0
        a_scores.append(g1.blue_score)
        b_scores.append(g1.brown_score)
        a_blue_diffs.append(g1.blue_score - g1.brown_score)

        # Game 2: B = Blue, A = Brown
        games.append(g2)

        if g2.winner == -1:
            a_brown_w += 1
            pts2 = 1.0
        elif g2.winner == 0:
            a_brown_d += 1
            pts2 = 0.5
        else:
            a_brown_l += 1
            pts2 = 0.0
        a_scores.append(g2.brown_score)
        b_scores.append(g2.blue_score)
        a_brown_diffs.append(g2.brown_score - g2.blue_score)

        pair_pts = pts1 + pts2
        if pair_pts > 1.0:
            pair_a_w += 1
        elif pair_pts < 1.0:
            pair_b_w += 1
        else:
            pair_d += 1

    a_wins = a_blue_w + a_brown_w
    a_draws = a_blue_d + a_brown_d
    a_losses = a_blue_l + a_brown_l
    total_games = 2 * num_paired_boards

    summary = MatchupSummary(
        agent_a=agent_a.name,
        agent_b=agent_b.name,
        paired_boards=num_paired_boards,
        games_played=total_games,
        a_wins=a_wins,
        a_draws=a_draws,
        a_losses=a_losses,
        a_win_rate=(a_wins + 0.5 * a_draws) / total_games,
        a_blue_wins=a_blue_w,
        a_blue_draws=a_blue_d,
        a_blue_losses=a_blue_l,
        a_brown_wins=a_brown_w,
        a_brown_draws=a_brown_d,
        a_brown_losses=a_brown_l,
        pair_a_wins=pair_a_w,
        pair_draws=pair_d,
        pair_b_wins=pair_b_w,
        a_mean_score=sum(a_scores) / total_games,
        b_mean_score=sum(b_scores) / total_games,
        a_mean_score_diff=(sum(a_scores) - sum(b_scores)) / total_games,
        a_blue_score_diff=sum(a_blue_diffs) / num_paired_boards,
        a_brown_score_diff=sum(a_brown_diffs) / num_paired_boards,
        telemetry=summarize_games(games),
    )
    return summary, games


def aggregate_agent_telemetry(
    agent_names: Sequence[str], all_games: Sequence[GameTelemetry]
) -> Dict[str, Dict[str, Any]]:
    """Aggregate per-agent behavioral telemetry across all games in a tournament."""
    out: Dict[str, Dict[str, Any]] = {}
    for name in agent_names:
        games_as_blue = [g for g in all_games if g.blue_name == name]
        games_as_brown = [g for g in all_games if g.brown_name == name]
        n_total = len(games_as_blue) + len(games_as_brown)
        if n_total == 0:
            continue

        bw = sum(1 for g in games_as_blue if g.winner == 1)
        bd = sum(1 for g in games_as_blue if g.winner == 0)
        bl = sum(1 for g in games_as_blue if g.winner == -1)

        rw = sum(1 for g in games_as_brown if g.winner == -1)
        rd = sum(1 for g in games_as_brown if g.winner == 0)
        rl = sum(1 for g in games_as_brown if g.winner == 1)

        early_f = sum(g.early_flips_by_player[0] for g in games_as_blue) + sum(
            g.early_flips_by_player[1] for g in games_as_brown
        )
        early_a = sum(g.early_actions_by_player[0] for g in games_as_blue) + sum(
            g.early_actions_by_player[1] for g in games_as_brown
        )
        mid_f = sum(g.mid_flips_by_player[0] for g in games_as_blue) + sum(
            g.mid_flips_by_player[1] for g in games_as_brown
        )
        mid_a = sum(g.mid_actions_by_player[0] for g in games_as_blue) + sum(
            g.mid_actions_by_player[1] for g in games_as_brown
        )

        moves = sum(g.move_count_by_player[0] for g in games_as_blue) + sum(
            g.move_count_by_player[1] for g in games_as_brown
        )
        ttime = sum(g.think_time_sec_by_player[0] for g in games_as_blue) + sum(
            g.think_time_sec_by_player[1] for g in games_as_brown
        )

        blue_scores = [g.blue_score for g in games_as_blue]
        brown_scores = [g.brown_score for g in games_as_brown]
        blue_diffs = [g.blue_score - g.brown_score for g in games_as_blue]
        brown_diffs = [g.brown_score - g.blue_score for g in games_as_brown]

        bear_dists: List[int] = []
        for g in games_as_blue:
            bear_dists.extend(g.bear_exit_dists_at_endphase)

        last_flips = [
            g.last_flip_ply for g in (games_as_blue + games_as_brown) if g.last_flip_ply is not None
        ]

        out[name] = {
            "games": n_total,
            "wins": bw + rw,
            "draws": bd + rd,
            "losses": bl + rl,
            "win_rate": (bw + rw + 0.5 * (bd + rd)) / n_total,
            "blue_wdl": [bw, bd, bl],
            "brown_wdl": [rw, rd, rl],
            "blue_win_rate": (bw + 0.5 * bd) / max(1, len(games_as_blue)),
            "brown_win_rate": (rw + 0.5 * rd) / max(1, len(games_as_brown)),
            "mean_score": (sum(blue_scores) + sum(brown_scores)) / n_total,
            "mean_score_diff": (sum(blue_diffs) + sum(brown_diffs)) / n_total,
            "blue_mean_score": sum(blue_scores) / max(1, len(blue_scores)),
            "brown_mean_score": sum(brown_scores) / max(1, len(brown_scores)),
            "blue_mean_score_diff": sum(blue_diffs) / max(1, len(blue_diffs)),
            "brown_mean_score_diff": sum(brown_diffs) / max(1, len(brown_diffs)),
            "avg_plies": sum(g.plies for g in (games_as_blue + games_as_brown)) / n_total,
            "last_flip_ply": (sum(last_flips) / len(last_flips)) if last_flips else None,
            "early_flip_rate": (early_f / early_a) if early_a > 0 else 0.0,
            "mid_flip_rate": (mid_f / mid_a) if mid_a > 0 else 0.0,
            "trees_chopped_by_brown": (
                sum(g.trees_chopped_by_brown for g in games_as_brown) / max(1, len(games_as_brown))
            ),
            "bears_shot_by_brown": (
                sum(g.bears_shot_by_brown for g in games_as_brown) / max(1, len(games_as_brown))
            ),
            "humans_eaten_by_blue": (
                sum(g.humans_eaten_by_blue for g in games_as_blue) / max(1, len(games_as_blue))
            ),
            "bears_exited_by_blue": (
                sum(g.bears_exited_by_blue for g in games_as_blue) / max(1, len(games_as_blue))
            ),
            "foxes_exited_by_blue": (
                sum(g.foxes_exited_by_blue for g in games_as_blue) / max(1, len(games_as_blue))
            ),
            "humans_exited_by_brown": (
                sum(g.humans_exited_by_brown for g in games_as_brown) / max(1, len(games_as_brown))
            ),
            "bear_exit_dist_at_endphase": (
                (sum(bear_dists) / len(bear_dists)) if bear_dists else None
            ),
            "neutral_bird_moves_blue": (
                sum(g.neutral_bird_moves_blue for g in games_as_blue) / max(1, len(games_as_blue))
            ),
            "neutral_bird_moves_brown": (
                sum(g.neutral_bird_moves_brown for g in games_as_brown) / max(1, len(games_as_brown))
            ),
            "avg_move_time_ms": (1000.0 * ttime / moves) if moves > 0 else 0.0,
            "total_moves": moves,
        }
    return out


def fit_bradley_terry_elo(
    agent_names: Sequence[str],
    matchups: Sequence[MatchupSummary],
    anchor: str = "Random",
    anchor_elo: float = 1000.0,
    l2_reg: float = 1e-3,
    max_iters: int = 200,
) -> Dict[str, float]:
    """Fit Bradley-Terry MLE Elo ratings from pairwise W/D/L counts."""
    names = list(agent_names)
    idx = {name: i for i, name in enumerate(names)}
    k = len(names)

    s_mat = np.zeros((k, k), dtype=np.float64)
    n_mat = np.zeros((k, k), dtype=np.float64)

    for m in matchups:
        i = idx[m.agent_a]
        j = idx[m.agent_b]
        s_ij = m.a_wins + 0.5 * m.a_draws
        n_ij = float(m.games_played)
        s_mat[i, j] += s_ij
        s_mat[j, i] += (n_ij - s_ij)
        n_mat[i, j] += n_ij
        n_mat[j, i] += n_ij

    theta = np.zeros(k, dtype=np.float64)

    # Damped Newton-Raphson on regularized Bradley-Terry negative log-likelihood
    for _ in range(max_iters):
        grad = np.zeros(k, dtype=np.float64)
        hess = np.zeros((k, k), dtype=np.float64)
        for i in range(k):
            grad[i] += l2_reg * theta[i]
            hess[i, i] += l2_reg
            for j in range(i + 1, k):
                n_ij = n_mat[i, j]
                if n_ij <= 0.0:
                    continue
                diff = np.clip(theta[i] - theta[j], -20.0, 20.0)
                p_ij = 1.0 / (1.0 + math.exp(-diff))
                g = n_ij * p_ij - s_mat[i, j]
                h = n_ij * p_ij * (1.0 - p_ij)
                grad[i] += g
                grad[j] -= g
                hess[i, i] += h
                hess[j, j] += h
                hess[i, j] -= h
                hess[j, i] -= h

        # Fix gauge freedom: mean(theta) == 0 via tiny ridge on hess diagonal
        hess += 1e-8 * np.eye(k)
        step = np.linalg.solve(hess, grad)
        theta -= step
        theta -= np.mean(theta)
        if np.max(np.abs(step)) < 1e-10:
            break

    anchor_idx = idx.get(anchor, 0)
    scale = 400.0 / math.log(10.0)
    elos = {
        names[i]: float(anchor_elo + scale * (theta[i] - theta[anchor_idx]))
        for i in range(k)
    }
    return elos


def run_round_robin(
    agents: Sequence[Agent],
    num_paired_boards: int = 40,
    base_seed: int = 0,
    workers: int = 1,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run full duplicate round-robin tournament across all pairs of `agents`."""
    matchups: List[MatchupSummary] = []
    all_games: List[GameTelemetry] = []
    names = [a.name for a in agents]

    pair_idx = 0
    total_pairs = len(agents) * (len(agents) - 1) // 2
    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            pair_idx += 1
            t0 = time.perf_counter()
            summary, games = play_duplicate_match(
                agents[i],
                agents[j],
                num_paired_boards=num_paired_boards,
                base_seed=base_seed,
                workers=workers,
            )
            dt = time.perf_counter() - t0
            matchups.append(summary)
            all_games.extend(games)
            if verbose:
                print(
                    f"[{pair_idx}/{total_pairs}] {agents[i].name} vs {agents[j].name}: "
                    f"{summary.a_wins}W-{summary.a_draws}D-{summary.a_losses}L "
                    f"(WR={summary.a_win_rate:.3f}, diff={summary.a_mean_score_diff:+.2f}) "
                    f"in {dt:.1f}s",
                    flush=True,
                )

    anchor_name = "Random" if "Random" in names else names[0]
    elos = fit_bradley_terry_elo(names, matchups, anchor=anchor_name, anchor_elo=1000.0)
    agent_stats = aggregate_agent_telemetry(names, all_games)
    for name in names:
        if name in agent_stats:
            agent_stats[name]["elo"] = elos[name]

    # Build pairwise win-rate & score-diff matrices
    win_matrix: Dict[str, Dict[str, Optional[float]]] = {
        n: {m: None for m in names} for n in names
    }
    diff_matrix: Dict[str, Dict[str, Optional[float]]] = {
        n: {m: None for m in names} for n in names
    }
    for m in matchups:
        win_matrix[m.agent_a][m.agent_b] = m.a_win_rate
        win_matrix[m.agent_b][m.agent_a] = 1.0 - m.a_win_rate
        diff_matrix[m.agent_a][m.agent_b] = m.a_mean_score_diff
        diff_matrix[m.agent_b][m.agent_a] = -m.a_mean_score_diff

    leaderboard = sorted(
        [{"name": n, **agent_stats[n]} for n in names],
        key=lambda x: x["elo"],
        reverse=True,
    )

    return {
        "agents": names,
        "paired_boards_per_matchup": num_paired_boards,
        "total_games": len(all_games),
        "elos": elos,
        "leaderboard": leaderboard,
        "win_matrix": win_matrix,
        "score_diff_matrix": diff_matrix,
        "matchups": [asdict(m) for m in matchups],
        "overall_telemetry": summarize_games(all_games),
    }


def run_self_play_balance(
    agent_factory_a: Callable[[], Agent],
    agent_factory_b: Callable[[], Agent],
    label: str,
    num_games: int = 100,
    base_seed: int = 10000,
    workers: int = 1,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run `num_games` symmetric self-play games to measure Blue vs Brown asymmetry."""
    global _FORK_AGENT_A, _FORK_AGENT_B
    a_blue = agent_factory_a()
    a_brown = agent_factory_b()
    t0 = time.perf_counter()
    seeds = [base_seed + i for i in range(num_games)]

    if workers > 1:
        _FORK_AGENT_A = a_blue
        _FORK_AGENT_B = a_brown
        try:
            ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                games = list(ex.map(_fork_single_worker, seeds))
        finally:
            _FORK_AGENT_A = None
            _FORK_AGENT_B = None
    else:
        games = [
            play_game(a_blue, a_brown, create_random_hidden_board(bs), board_seed=bs, rng_seed=bs * 7 + 3)
            for bs in seeds
        ]

    dt = time.perf_counter() - t0
    stats = summarize_games(games)
    stats["label"] = label
    stats["elapsed_sec"] = dt
    if verbose:
        print(
            f"[Balance] {label} ({num_games}g): "
            f"Blue WR={stats['blue_win_rate']:.3f} "
            f"({stats['blue_wins']}W-{stats['draws']}D-{stats['brown_wins']}L), "
            f"Blue-Brown diff={stats['mean_blue_score_diff']:+.2f}, "
            f"avg_plies={stats['avg_plies']:.1f} in {dt:.1f}s",
            flush=True,
        )
    return stats
