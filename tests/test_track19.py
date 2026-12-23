"""Unit tests for Track 19 HalaliFormer, D4 tactical equivariance, and Gumbel MCTS."""
from __future__ import annotations

import copy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from agents.fast_neural_mcts import FastBatchedChanceMCTS
from agents.search_agents import ExpectiAlphaBetaAgent
from halali.constants import ACTION_SPACE_SIZE, BOARD_SIZE, DC, DR, NUM_SQUARES, decode_action
from halali.engine import _spatial_transform_2d, create_random_hidden_board, transform_obs_policy
from halali.fast_engine import FastHalaliEngine
from models.halaliformer import _build_d4_orbit_index, _build_dst_index_table
from models.networks import build_model, count_parameters
from models.track17 import augment, features
from scripts.eval_track8_matched import load_model


def test_halaliformer_zero_bn_and_shapes():
    for arch in ("halaliformer_base", "halaliformer_med", "halaliformer_base_notact"):
        m = build_model(arch)
        bn_count = sum(1 for mod in m.modules() if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)))
        assert bn_count == 0, f"{arch} must have zero BatchNorm layers, found {bn_count}"
        params = count_parameters(m)
        assert params > 1_000_000

        rng = np.random.default_rng(1901)
        envs = [FastHalaliEngine(hidden_board=create_random_hidden_board(rng)) for _ in range(4)]
        for e in envs:
            for _ in range(15):
                if not e.done:
                    e.step(int(rng.choice(e.get_legal_actions())))
        obs36 = np.stack([e.encode_obs() for e in envs], axis=0)

        m.eval()
        out_eval = m(torch.from_numpy(obs36))
        assert out_eval["policy_logits"].shape == (4, ACTION_SPACE_SIZE)
        assert out_eval["wdl_logits"].shape == (4, 3)
        assert out_eval["score_diff"].shape == (4,)
        assert out_eval["value"].shape == (4,)
        assert "st_val" not in out_eval  # aux skipped at inference

        # Pre-augmented 46-plane input must match 36-plane fallback identically
        if m.tactical_mode:
            obs46 = augment(obs36, 3)
            out_aug = m(torch.from_numpy(obs46))
            torch.testing.assert_close(out_eval["policy_logits"], out_aug["policy_logits"], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(out_eval["wdl_logits"], out_aug["wdl_logits"], atol=1e-5, rtol=1e-5)

        m.train()
        out_train = m(torch.from_numpy(obs36), return_aux=True)
        assert out_train["st_val"].shape == (4, 2)
        assert out_train["st_score"].shape == (4, 2)
        assert out_train["fate_logits"].shape == (4, 4, 7, 7)
        assert out_train["soft_policy_logits"].shape == (4, ACTION_SPACE_SIZE)
        assert out_train["opp_policy_logits"].shape == (4, ACTION_SPACE_SIZE)


def test_halaliformer_half_precision_search_replay_compat():
    """Verify Conv2d/Linear .half() casting (used by SearchReplay CUDA graphs) works cleanly."""
    m = build_model("halaliformer_base").eval()
    m_half = copy.deepcopy(m).eval()
    for layer in m_half.modules():
        if isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear)):
            layer.half()
    rng = np.random.default_rng(1902)
    env = FastHalaliEngine(hidden_board=create_random_hidden_board(rng))
    obs46 = torch.from_numpy(augment(env.encode_obs()[None], 3))
    with torch.no_grad():
        out_f32 = m(obs46)
        out_f16 = m_half(obs46)
    assert torch.isfinite(out_f16["policy_logits"]).all()
    assert torch.isfinite(out_f16["wdl_logits"]).all()
    torch.testing.assert_close(out_f16["policy_logits"], out_f32["policy_logits"], atol=2e-2, rtol=2e-2)


def test_dst_index_table_and_d4_orbits():
    dst = _build_dst_index_table()
    orbits = _build_d4_orbit_index().reshape(7, 7).numpy()
    for sym_id in range(8):
        np.testing.assert_array_equal(_spatial_transform_2d(orbits, sym_id), orbits)

    rng = np.random.default_rng(1903)
    env = FastHalaliEngine(hidden_board=create_random_hidden_board(rng))
    # Play to endgame so exits appear too
    while not env.done and env.ply_count < 200:
        for a in env.get_legal_actions():
            is_f, r, c, d, dist = decode_action(int(a))
            if is_f:
                continue
            sq = r * BOARD_SIZE + c
            plane = d * 7 + (dist - 1)
            nr, nc = r + DR[d] * dist, c + DC[d] * dist
            idx = int(dst[plane, sq])
            if 0 <= nr < 7 and 0 <= nc < 7:
                assert idx == nr * 7 + nc
            else:
                assert idx == 49
        env.step(int(rng.choice(env.get_legal_actions())))


def test_tactical_features_d4_equivariance():
    rng = np.random.default_rng(1904)
    envs = []
    for _ in range(6):
        e = FastHalaliEngine(hidden_board=create_random_hidden_board(rng))
        for _ in range(int(rng.integers(5, 80))):
            if not e.done:
                e.step(int(rng.choice(e.get_legal_actions())))
        if not e.done:
            envs.append(e)
    obs = np.stack([e.encode_obs() for e in envs], axis=0)
    base_f = features(obs, mode=3)
    for sym_id in range(1, 8):
        sym_obs = np.stack([transform_obs_policy(o, None, sym_id)[0] for o in obs], axis=0)
        sym_f = features(sym_obs, mode=3)
        expected = _spatial_transform_2d(base_f, sym_id)
        np.testing.assert_allclose(sym_f, expected, atol=1e-6, rtol=1e-6)


def test_gumbel_mcts_with_halaliformer_and_extra_candidates():
    m = build_model("halaliformer_base").eval()
    search = FastBatchedChanceMCTS(m, torch.device("cpu"), gumbel_m=8, score_weight=0.15)
    d4 = ExpectiAlphaBetaAgent(depth=2)
    rng = np.random.default_rng(1905)
    envs = []
    for i in range(3):
        e = FastHalaliEngine(hidden_board=create_random_hidden_board(np.random.default_rng(9000 + i)))
        for _ in range(12):
            e.step(int(rng.choice(e.get_legal_actions())))
        envs.append(e.to_belief_state())
    d4_moves = [d4.select_action(e, rng) for e in envs]
    chosen, pols, vals = search.search_gumbel_batch(
        envs, num_sims=16, rng=rng, add_gumbel=True, extra_candidates=d4_moves
    )
    assert len(chosen) == 3 and len(pols) == 3 and len(vals) == 3
    for e, a, p, v in zip(envs, chosen, pols, vals):
        mask = e.get_legal_mask()
        assert mask[a]
        assert np.isfinite(p).all() and abs(p.sum() - 1.0) < 1e-5
        assert not p[~mask].any()
        assert -1.05 <= v <= 1.05


def test_load_model_roundtrip(tmp_path):
    m = build_model("halaliformer_base").eval()
    ckpt = tmp_path / "test_hf.pt"
    torch.save({"arch": m.arch_name, "model_state_dict": m.state_dict()}, ckpt)
    loaded = load_model(ckpt, torch.device("cpu"))
    rng = np.random.default_rng(1906)
    obs = FastHalaliEngine(hidden_board=create_random_hidden_board(rng)).encode_obs()[None]
    with torch.no_grad():
        o1 = m(torch.from_numpy(obs))
        o2 = loaded(torch.from_numpy(obs))
    torch.testing.assert_close(o1["policy_logits"], o2["policy_logits"])
    torch.testing.assert_close(o1["wdl_logits"], o2["wdl_logits"])


def test_cuda_graph_bucketed_replay():
    if not torch.cuda.is_available():
        return
    from scripts.collect_track15 import BucketedReplay
    device = torch.device("cuda")
    m = build_model("halaliformer_med").to(device).eval().requires_grad_(False)

    class TacticalBucketedReplay(BucketedReplay):
        def __call__(self, obs):
            return super().__call__(augment(obs, self.reference.tactical_mode))

    rep = TacticalBucketedReplay(m, device, 0.08)
    rng = np.random.default_rng(1907)
    obs = np.stack([FastHalaliEngine(hidden_board=create_random_hidden_board(rng)).encode_obs() for _ in range(10)], axis=0)
    p, v = rep(obs)
    assert p.shape == (10, ACTION_SPACE_SIZE) and v.shape == (10,)
    assert np.isfinite(p).all() and np.isfinite(v).all()


if __name__ == "__main__":
    import tempfile
    test_halaliformer_zero_bn_and_shapes()
    test_halaliformer_half_precision_search_replay_compat()
    test_dst_index_table_and_d4_orbits()
    test_tactical_features_d4_equivariance()
    test_gumbel_mcts_with_halaliformer_and_extra_candidates()
    with tempfile.TemporaryDirectory() as td:
        test_load_model_roundtrip(Path(td))
    test_cuda_graph_bucketed_replay()
    print("ALL TRACK 19 UNIT TESTS PASSED!")
