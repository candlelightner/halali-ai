"""Tests for OpenMP FastBatchedChanceMCTS parity, ExpectiAB-d4, ExpectiAB-d3-V2, and batched ExpectiAB."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from agents.fast_neural_mcts import FastBatchedChanceMCTS
from agents.neural_mcts import BatchedChanceMCTS
from agents.search_agents import ExpectiAlphaBetaAgent
from halali import BOARD_SIZE, DIR_N, DIR_S, FastHalaliEngine, PLAYER_BLUE, TileType, encode_move
from models.networks import build_model


def _make_diverse_states(batch_size: int, seed: int = 123) -> list[FastHalaliEngine]:
    rng = np.random.default_rng(seed)
    states: list[FastHalaliEngine] = []
    ply_targets = [0, 4, 10, 18, 28, 40, 52, 64]
    for i in range(batch_size):
        eng = FastHalaliEngine(seed=seed * 100 + i)
        target_plies = ply_targets[i % len(ply_targets)]
        for _ in range(target_plies):
            if eng.done:
                break
            legal = eng.legal_actions()
            if len(legal) == 0:
                break
            eng.step(int(legal[int(rng.integers(len(legal)))]))
        if eng.done:
            # Ensure active non-done state for strict parity tests
            eng = FastHalaliEngine(seed=seed * 1000 + i)
            for _ in range(12):
                legal = eng.legal_actions()
                eng.step(int(legal[int(rng.integers(len(legal)))]))
        states.append(eng.to_belief_state())
    return states


def test_fast_mcts_omp_parity_puct():
    """OpenMP FastBatchedChanceMCTS (B>=16) must match BatchedChanceMCTS bit-for-bit on PUCT."""
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("se_resnet_tiny").to(device).eval()

    fast = FastBatchedChanceMCTS(model, device, use_amp=False)
    py = BatchedChanceMCTS(model, device, use_amp=False)

    states = _make_diverse_states(batch_size=32, seed=7)
    pol_fast, val_fast = fast.search_puct_batch(
        states, num_sims=32, rng=np.random.default_rng(1), add_noise=False
    )
    pol_py, val_py = py.search_puct_batch(
        states, num_sims=32, rng=np.random.default_rng(1), add_noise=False
    )

    max_pol_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pol_fast, pol_py))
    max_val_diff = max(abs(a - b) for a, b in zip(val_fast, val_py))
    assert max_pol_diff == 0.0, f"PUCT policy mismatch: max_pol_diff={max_pol_diff}"
    assert max_val_diff < 1e-5, f"PUCT value mismatch: max_val_diff={max_val_diff}"


def test_fast_mcts_omp_parity_gumbel():
    """OpenMP FastBatchedChanceMCTS (B>=16) must match BatchedChanceMCTS on Gumbel search."""
    torch.manual_seed(99)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("se_resnet_tiny").to(device).eval()

    fast = FastBatchedChanceMCTS(model, device, use_amp=False, gumbel_m=8)
    py = BatchedChanceMCTS(model, device, use_amp=False, gumbel_m=8)

    states = _make_diverse_states(batch_size=32, seed=19)
    act_fast, pol_fast, val_fast = fast.search_gumbel_batch(
        states, num_sims=32, rng=np.random.default_rng(2), add_gumbel=False
    )
    act_py, pol_py, val_py = py.search_gumbel_batch(
        states, num_sims=32, rng=np.random.default_rng(2), add_gumbel=False
    )

    assert act_fast == act_py
    max_pol_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pol_fast, pol_py))
    max_val_diff = max(abs(a - b) for a, b in zip(val_fast, val_py))
    assert max_pol_diff < 1e-5, f"Gumbel policy mismatch: max_pol_diff={max_pol_diff}"
    assert max_val_diff < 1e-5, f"Gumbel value mismatch: max_val_diff={max_val_diff}"


def test_fast_mcts_omp_mixed_terminal_states():
    """OpenMP compaction must handle terminal states interspersed in batch >= 16."""
    torch.manual_seed(5)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("se_resnet_tiny").to(device).eval()

    fast = FastBatchedChanceMCTS(model, device, use_amp=False)
    py = BatchedChanceMCTS(model, device, use_amp=False)

    states = _make_diverse_states(batch_size=24, seed=31)
    # Mark several states as terminal
    for idx in (0, 5, 11, 23):
        states[idx]._state.done = 1
        states[idx]._state.winner = 1 if idx % 2 == 0 else -1

    pol_fast, val_fast = fast.search_puct_batch(
        states, num_sims=24, rng=np.random.default_rng(3), add_noise=False
    )
    pol_py, val_py = py.search_puct_batch(
        states, num_sims=24, rng=np.random.default_rng(3), add_noise=False
    )

    max_pol_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pol_fast, pol_py))
    max_val_diff = max(abs(a - b) for a, b in zip(val_fast, val_py))
    assert max_pol_diff == 0.0
    assert max_val_diff < 1e-5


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


def test_expecti_ab_v2_and_d4_zero_cheating_and_tactics():
    """ExpectiAB-d3-V2 and ExpectiAB-d4 must be zero-cheating and pass core tactics."""
    e1 = FastHalaliEngine(seed=101)
    e2 = FastHalaliEngine(seed=202)
    rng_init = np.random.default_rng(17)
    for _ in range(10):
        legal = e1.legal_actions()
        act = int(legal[int(rng_init.integers(len(legal)))])
        if act < 49:
            e1.step(act)
            e2._state.hidden_board[act] = int(e1.board[act])
            e2.step(act)
        else:
            e1.step(act)
            e2.step(act)

    assert np.array_equal(e1.board, e2.board)
    assert not np.array_equal(e1.hidden_board, e2.hidden_board)

    agents = [
        ExpectiAlphaBetaAgent(depth=3, eval_mode=1),
        ExpectiAlphaBetaAgent(depth=4, eval_mode=0),
    ]
    assert agents[0].name == "ExpectiAB-d3-V2"
    assert agents[1].name == "ExpectiAB-d4"

    for ag in agents:
        a1 = ag.select_action(e1, np.random.default_rng(999))
        a2 = ag.select_action(e2, np.random.default_rng(999))
        assert a1 == a2, f"{ag.name} peeked at hidden_board!"

    s_cap = _make_open_fast_state(
        {(3, 3): TileType.BEAR, (2, 3): TileType.HUNTER_N, (6, 0): TileType.LUMBERJACK},
        current_player=PLAYER_BLUE,
    )
    expected_cap = encode_move(3, 3, DIR_N, 1)

    s_exit = _make_open_fast_state(
        {(0, 3): TileType.BEAR, (6, 0): TileType.LUMBERJACK},
        current_player=PLAYER_BLUE,
    )
    expected_exit = encode_move(0, 3, DIR_N, 1)

    s_dodge = _make_open_fast_state(
        {(3, 3): TileType.BEAR, (6, 3): TileType.HUNTER_N},
        current_player=PLAYER_BLUE,
    )
    bad_n = encode_move(3, 3, DIR_N, 1)
    bad_s = encode_move(3, 3, DIR_S, 1)

    for ag in agents:
        assert ag.select_action(s_cap.to_belief_state(), np.random.default_rng(42)) == expected_cap
        assert ag.select_action(s_exit.to_belief_state(), np.random.default_rng(42)) == expected_exit
        assert ag.select_action(s_dodge.to_belief_state(), np.random.default_rng(11)) not in (bad_n, bad_s)


def test_expecti_ab_batch_omp():
    """Batched OpenMP ExpectiAlphaBetaAgent.select_batch must return legal, deterministic actions."""
    states = _make_diverse_states(batch_size=16, seed=77)
    for ag in [
        ExpectiAlphaBetaAgent(depth=3, eval_mode=0),
        ExpectiAlphaBetaAgent(depth=3, eval_mode=1),
        ExpectiAlphaBetaAgent(depth=4, eval_mode=0),
    ]:
        assert ag.select_batch([], np.random.default_rng(1)) == []
        one = ag.select_batch([states[0]], np.random.default_rng(1))
        assert len(one) == 1 and one[0] in states[0].legal_actions()

        batch1 = ag.select_batch(states, np.random.default_rng(123))
        batch2 = ag.select_batch(states, np.random.default_rng(123))
        assert batch1 == batch2
        assert len(batch1) == len(states)
        for st, act in zip(states, batch1):
            assert act in st.legal_actions()
