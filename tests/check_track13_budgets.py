"""Run with python3 tests/check_track13_budgets.py after rebuilding libfast_mcts.so."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from agents.fast_neural_mcts import FastBatchedChanceMCTS
from halali.constants import ACTION_SPACE_SIZE
from halali.fast_engine import FastHalaliEngine


class Probe(FastBatchedChanceMCTS):
    """Observation-dependent outputs invariant to neural batch size and row order."""
    def __init__(self):
        super().__init__(None, torch.device("cpu"))
        self.calls = []

    def _eval_array(self, obs):
        self.calls.append(len(obs))
        flat = obs.reshape(len(obs), -1)
        key = (np.rint(flat * 32).astype(np.int64) * np.arange(flat.shape[1])).sum(axis=1)
        logits = ((np.arange(ACTION_SPACE_SIZE) * 13 + key[:, None]) % 127 - 63) / 64
        values = (key % 113 - 56) / 64
        return logits.astype(np.float32), values.astype(np.float32)


def positions(n):
    rng = np.random.default_rng(907)
    states = []
    for i in range(n):
        env = FastHalaliEngine(seed=131000 + i)
        for _ in range((i * 13) % 70):
            if env.step(int(rng.choice(env.get_legal_actions()))):
                break
        states.append(env.to_belief_state())
    # Exercise compaction with a terminal root between active rows.
    states[2]._state.done = 1
    states[2]._state.winner = 1
    return states


def check_mixed(n):
    search = Probe()
    rng = np.random.default_rng(105)
    states = positions(n)
    budgets = np.resize([1, 128, 72, 32, 64, 88, 2], n)
    limit = int(max(budgets))
    mixed = dict.fromkeys(map(int, budgets))
    counts = np.empty(n, dtype=np.int64)
    policies, values = search.search_puct_batch(
        states, limit, rng, add_noise=False, tree_budgets=budgets,
        root_snapshots=mixed, input_counts=counts,
    )
    assert counts[2] == 0 and counts.sum() == sum(search.calls)
    assert len(search.calls) <= limit + 1
    assert search.calls[0] == sum(not s.done for s in states)
    full = dict.fromkeys(mixed)
    search.search_puct_batch(states, limit, rng, add_noise=False, root_snapshots=full)
    for i, state in enumerate(states):
        sims = int(budgets[i])
        for step, snapshots in mixed.items():
            expected = min(step, sims)
            snapshot = snapshots[i]
            assert snapshot[3].sum() == (0 if state.done else expected)
            for actual, ref in zip(snapshot, full[expected][i]):
                np.testing.assert_array_equal(actual, ref)
        isolated = np.empty(1, dtype=np.int64)
        p, v = search.search_puct_batch([state], sims, rng, add_noise=False, input_counts=isolated)
        np.testing.assert_array_equal(policies[i], p[0])
        assert values[i] == v[0] and counts[i] == isolated[0]

    # The original forced-root entry point remains available to Gumbel.
    active = [s for s in states if not s.done]
    moves, policies, values = search.search_gumbel_batch(active, 16, rng, add_gumbel=False)
    for state, move, policy, value in zip(active, moves, policies, values):
        assert move in state.get_legal_actions()
        assert np.isclose(policy.sum(), 1) and np.isfinite(value)
    print("Fixed, mixed, snapshot, neural input and Gumbel checks passed for", n, "roots")


def check_callback(n):
    states = positions(n)
    rng = np.random.default_rng(108)
    search = Probe()
    probe, _ = search.search_puct_batch(states, 32, rng, add_noise=False)
    budgets = np.resize([32, 64, 32, 128], n)
    expected_counts = np.empty(n, dtype=np.int64)
    expected = search.search_puct_batch(states, 128, rng, add_noise=False,
                                        tree_budgets=budgets, input_counts=expected_counts)
    callbacks = []

    def decide(policies):
        np.testing.assert_array_equal(policies, probe)
        callbacks.append(1)
        return budgets

    counts = np.empty_like(expected_counts)
    search.calls.clear()
    actual = search.search_puct_batch(states, 128, rng, add_noise=False, budget_step=32,
                                      budget_callback=decide, input_counts=counts)
    assert callbacks == [1] and counts.sum() == sum(search.calls)
    np.testing.assert_array_equal(counts, expected_counts)
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)

    snapshots = {32: None, 128: None}
    search.calls.clear()
    policies, _ = search.search_puct_batch(
        states, 128, rng, add_noise=False, budget_step=32,
        budget_callback=lambda _: [32] * n, root_snapshots=snapshots,
    )
    np.testing.assert_array_equal(policies, probe)
    assert len(search.calls) <= 33
    for before, after in zip(snapshots[32], snapshots[128]):
        np.testing.assert_array_equal(before[3], after[3])
    print("Dynamic budget checks passed for", n, "roots")


def check_invalid():
    search = Probe()
    states = positions(3)
    for invalid in ([2], [0, 1, 2], [-1, 2, 1], [1, 1, 1], [1., 1., 2.], [1, 2, 2**32 + 1]):
        with np.testing.assert_raises(ValueError):
            search.search_puct_batch(states, 2, np.random.default_rng(3), tree_budgets=invalid)
    assert not search.calls
    rng = np.random.default_rng(9)
    for bad in ([2], [1, 2, 4], [2, 3, 5], [2., 2., 2.], [2, 3, 2**32 + 3]):
        with np.testing.assert_raises(ValueError):
            search.search_puct_batch(states, 4, rng, budget_step=2, budget_callback=lambda _: bad)
    for step in (None, 0, 5, 1.5):
        with np.testing.assert_raises(ValueError):
            search.search_puct_batch(states, 4, rng, budget_step=step, budget_callback=lambda _: [4]*3)
    with np.testing.assert_raises(ValueError):
        search.search_puct_batch(states, 4, rng, budget_step=2, budget_callback=lambda _: [4]*3,
                                 tree_budgets=np.array([4]*3))


if __name__ == "__main__":
    check_invalid()
    check_mixed(7)
    check_mixed(24)
    check_callback(7)
    check_callback(24)
