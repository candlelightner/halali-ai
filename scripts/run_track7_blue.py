"""Six-iteration warm start with extra Blue league games and a paired comparison."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from agents.neural_mcts import NeuralMCTSAgent
from agents.search_agents import ExpectiAlphaBetaAgent
from eval.batched_arena import play_batched_duplicate_match
from scripts.benchmark_graphs import wrap_models
from scripts.run_track6_a100_large import load_frozen
from scripts.notify import send_ntfy
from training.pfsp_az_trainer import PFSPAlphaZeroTrainer

PARENT = "checkpoints/hybrid_large_a100_best.pt"
RIVAL = "checkpoints/pfsp_league_s5a_best.pt"
RUN = "track7_blue"
CHILD = f"checkpoints/{RUN}.pt"
RESULTS = Path(f"experiments/{RUN}.json")


class AlternatingLeague(PFSPAlphaZeroTrainer):
    """Cover both frozen opponents three times each, one per iteration."""

    def _finalize_game_samples(self, env, traj, fates_blue_view):
        if not env.done:
            self.capped += 1
        return super()._finalize_game_samples(env, traj, fates_blue_view)

    def generate_self_play_games(self, num_games):
        self.capped = 0
        samples, stats = super().generate_self_play_games(num_games)
        stats["ply_cap_games"] = self.capped
        stats["blue_policy_samples"] = sum(1 for s in samples if s.train_policy and s.obs[17, 0, 0])
        stats["brown_policy_samples"] = sum(1 for s in samples if s.train_policy and not s.obs[17, 0, 0])
        return samples, stats

    def _generate_league_games(self, num_games):
        pool = self.league
        self.league = [pool[self.round_index % len(pool)]]
        self.round_index += 1
        try:
            return super()._generate_league_games(num_games)
        finally:
            self.league = pool


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(data):
    tmp = RESULTS.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(RESULTS)


def train():
    if Path(CHILD).exists() or RESULTS.exists():
        raise FileExistsError("Track 7 already exists. Use --evaluate-only for a completed checkpoint.")
    specs = [("Track6", PARENT, 96), ("PFSP-5A", RIVAL, 96)]
    sources = {path: digest(path) for _, path, _ in specs}
    params = dict(
        arch="hybrid_attn_se_large", algorithm="puct", device="cuda",
        num_parallel_games=384, full_sims=200, fast_sims=48, full_search_prob=0.45,
        c_puct=1.5, lr=4e-5, eta_min=1e-5, weight_decay=1e-4, batch_size=512,
        replay_size=450_000, seed=70703, init_checkpoint=PARENT,
        temp_drop_ply=12, temp_early=0.60, temp_late=0.10, dirichlet_eps=0.14,
        value_blend=0.25, fate_loss_weight=0.25, policy_prune_eps=0.015,
        draw_contempt=0.25, league_specs=specs, league_fraction=0.45,
        league_blue_fraction=0.65, rand_open_prob=0.15, snapshot_every=0,
    )
    trainer = AlternatingLeague(**params)
    trainer.round_index = 0
    if len(trainer.league) != 2:
        raise RuntimeError("Both frozen opponents are required")
    result = trainer.train(num_iters=6, games_per_iter=384, train_steps_per_iter=240,
                           save_dir="checkpoints", run_name=RUN, save_every=1)
    result.update(params=params, sources=sources, candidate_sha256=digest(CHILD),
                  complete=False, evaluation={})
    save(result)
    send_ntfy("Track 7 completed 2,304 league and self-play games. Starting paired evaluation.")


def evaluate():
    data = json.loads(RESULTS.read_text())
    if data["candidate_sha256"] != digest(CHILD) or data["sources"][PARENT] != digest(PARENT):
        raise ValueError("Checkpoint changed since training")
    device = torch.device("cuda")
    models = wrap_models({k: load_frozen(p, device)[0] for k, p in
                          [("Track6", PARENT), ("Track7", CHILD)]})

    def agent(k, sims):
        return NeuralMCTSAgent(f"{k}-P{sims}", models[k], device, mode="puct", num_sims=sims)

    d4 = ExpectiAlphaBetaAgent(depth=4)
    for name, a, b, pairs, seed in [
        ("direct", agent("Track7", 128), agent("Track6", 128), 100, 8_100_001),
        ("parent_d4", agent("Track6", 256), d4, 40, 8_101_001),
        ("child_d4", agent("Track7", 256), d4, 40, 8_101_001),
    ]:
        if name in data["evaluation"]:
            continue
        summary, games = play_batched_duplicate_match(a, b, paired_boards=pairs, seed_offset=seed)
        scores = {}
        for game in games:
            blue = game.blue_name == a.name
            scores.setdefault(game.board_seed, {})["blue" if blue else "brown"] = (
                1 + (game.winner if blue else -game.winner)) / 2
        assert len(scores) == pairs and all(len(row) == 2 for row in scores.values())
        data["evaluation"][name] = dict(summary=asdict(summary), scores=scores)
        save(data)
        print(name, summary.a_wins, summary.a_draws, summary.a_losses, summary.a_win_rate, flush=True)
    data["complete"] = True
    save(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if not args.evaluate_only:
        train()
        torch.cuda.empty_cache()
    evaluate()
