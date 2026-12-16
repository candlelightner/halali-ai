"""Unit & sanity tests for Phase 2 agents, C++ search library, zero-cheating, and speed."""

from __future__ import annotations

import time
import numpy as np
import pytest

from agents import (
    DeterminizedMCTSAgent,
    ExpectiAlphaBetaAgent,
    GreedyCaptureAgent,
    PureChanceMCTSAgent,
    RandomAgent,
    StrategicHeuristicAgent,
)
from eval.arena import play_duplicate_match
from halali import (
    BOARD_SIZE,
    DIR_N,
    DIR_S,
    FastHalaliEngine,
    PLAYER_BLUE,
    TileType,
    encode_move,
)


def _make_open_fast_state(
    pieces: dict[tuple[int, int], TileType],
    current_player: int = PLAYER_BLUE,
    endgame_plies_left: int = 10,
) -> FastHalaliEngine:
    eng = FastHalaliEngine(belief_mode=True)
    eng._state.board[:] = (int(TileType.EMPTY),) * 49
    eng._state.face_down_count = 0
    for i in range(7):
        eng._state.unrevealed_counts[i] = 0
    eng._state.endgame_plies_left = endgame_plies_left
    eng._state.current_player = current_player
    blue_own = 0
    brown_own = 0
    for (r, c), t in pieces.items():
        sq = r * BOARD_SIZE + c
        eng._state.board[sq] = int(t)
        if t in (TileType.BEAR, TileType.FOX):
            blue_own += 1
        elif t == TileType.LUMBERJACK or (TileType.HUNTER_N <= t <= TileType.HUNTER_W):
            brown_own += 1
    eng._state.blue_own_count = blue_own
    eng._state.brown_own_count = brown_own
    return eng


def test_zero_cheating_across_all_agents():
    """Agents must return identical actions when only hidden_board differs."""
    e1 = FastHalaliEngine(seed=101)
    e2 = FastHalaliEngine(seed=202)
    # Force identical public state by playing a few deterministic moves on empty-ish or identical flips?
    # Even simpler: play 10 identical moves on e1, then copy public state into e2 keeping e2's hidden_board!
    rng_init = np.random.default_rng(7)
    for _ in range(8):
        legal = e1.legal_actions()
        act = int(legal[int(rng_init.integers(len(legal)))])
        if act < 49:
            # Apply same revealed tile to e2 as well so public state matches, while unrevealed hidden_board differs
            e1.step(act)
            revealed = int(e1.board[act])
            e2._state.hidden_board[act] = revealed
            e2.step(act)
        else:
            e1.step(act)
            e2.step(act)

    assert np.array_equal(e1.board, e2.board)
    assert not np.array_equal(e1.hidden_board, e2.hidden_board)

    agents = [
        RandomAgent(),
        GreedyCaptureAgent(),
        StrategicHeuristicAgent(),
        ExpectiAlphaBetaAgent(depth=2),
        ExpectiAlphaBetaAgent(depth=3),
        PureChanceMCTSAgent(num_sims=100),
        DeterminizedMCTSAgent(num_sims=100, num_determinizations=5),
    ]

    for agent in agents:
        a1 = agent.select_action(e1, np.random.default_rng(999))
        a2 = agent.select_action(e2, np.random.default_rng(999))
        assert a1 == a2, f"{agent.name} peeked at hidden_board! a1={a1}, a2={a2}"


def test_tactical_capture_and_exit():
    """All tactical/search agents should take a free Bear->Hunter capture and exit."""
    # Bear at (3,3), Hunter_N (pointing away!) at (2,3) -> free capture (N)
    s_cap = _make_open_fast_state(
        {(3, 3): TileType.BEAR, (2, 3): TileType.HUNTER_N, (6, 0): TileType.LUMBERJACK},
        current_player=PLAYER_BLUE,
    )
    expected_cap = encode_move(3, 3, DIR_N, 1)

    # Bear at (0,3) ready to exit N for +10
    s_exit = _make_open_fast_state(
        {(0, 3): TileType.BEAR, (6, 0): TileType.LUMBERJACK},
        current_player=PLAYER_BLUE,
    )
    expected_exit = encode_move(0, 3, DIR_N, 1)

    tactical_agents = [
        GreedyCaptureAgent(),
        StrategicHeuristicAgent(),
        ExpectiAlphaBetaAgent(depth=2),
        ExpectiAlphaBetaAgent(depth=3),
        PureChanceMCTSAgent(num_sims=200),
        DeterminizedMCTSAgent(num_sims=200, num_determinizations=5),
    ]
    for agent in tactical_agents:
        assert agent.select_action(s_cap.to_belief_state(), np.random.default_rng(42)) == expected_cap, agent.name
        assert agent.select_action(s_exit.to_belief_state(), np.random.default_rng(42)) == expected_exit, agent.name


def test_tactical_dodge_hunter_line():
    """Strategic/search agents should move Bear out of an aimed Hunter's rifle line."""
    # Bear at (3,3), Hunter_N at (6,3) aiming right at Bear! Bear should step E or W off col 3.
    s = _make_open_fast_state(
        {(3, 3): TileType.BEAR, (6, 3): TileType.HUNTER_N},
        current_player=PLAYER_BLUE,
        endgame_plies_left=10,
    )
    bad_n = encode_move(3, 3, DIR_N, 1)
    bad_s = encode_move(3, 3, DIR_S, 1)

    for agent in [
        StrategicHeuristicAgent(),
        ExpectiAlphaBetaAgent(depth=2),
        ExpectiAlphaBetaAgent(depth=3),
    ]:
        act = agent.select_action(s.to_belief_state(), np.random.default_rng(11))
        assert act not in (bad_n, bad_s), f"{agent.name} stayed in Hunter line with action {act}"


def test_search_speed_and_duplicate_match():
    """Smoke test duplicate match & verify move latency targets."""
    ab2 = ExpectiAlphaBetaAgent(depth=2)
    ab3 = ExpectiAlphaBetaAgent(depth=3)
    cmcts = PureChanceMCTSAgent(num_sims=400)
    dmcts = DeterminizedMCTSAgent(num_sims=400, num_determinizations=10)

    # Latency check on mid-game state
    eng = FastHalaliEngine(seed=5)
    rng = np.random.default_rng(5)
    for _ in range(16):
        acts = eng.legal_actions()
        eng.step(int(acts[int(rng.integers(len(acts)))]))
    belief = eng.to_belief_state()

    for agent, limit_ms in [(ab2, 25.0), (ab3, 90.0), (cmcts, 25.0), (dmcts, 25.0)]:
        t0 = time.perf_counter()
        n_rep = 5
        for k in range(n_rep):
            act = agent.select_action(belief, np.random.default_rng(k + 1))
            assert act in belief.legal_actions()
        avg_ms = 1000.0 * (time.perf_counter() - t0) / n_rep
        print(f"Speed {agent.name}: {avg_ms:.2f} ms/move")
        assert avg_ms < limit_ms, f"{agent.name} too slow: {avg_ms:.2f}ms >= {limit_ms}ms"

    summary, games = play_duplicate_match(ab2, cmcts, num_paired_boards=2, base_seed=0)
    assert summary.games_played == 4
    assert len(games) == 4
