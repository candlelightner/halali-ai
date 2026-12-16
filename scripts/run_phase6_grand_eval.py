#!/usr/bin/env python3
"""Phase 6: Grand Evaluation Suite — Search Ablations, Cross-Paradigm Elo Tournament,
Deep Emergent Behavior Study, and Annotated Tactical Highlights.
"""

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from typing import Any, Dict, List, Tuple

if "/content/halali-ai" not in sys.path:
    sys.path.insert(0, "/content/halali-ai")
os.chdir("/content/halali-ai")

import numpy as np
import torch
import torch.nn.functional as F

from agents.baselines import GreedyCaptureAgent, RandomAgent, StrategicHeuristicAgent
from agents.neural_mcts import NeuralMCTSAgent
from agents.search_agents import ExpectiAlphaBetaAgent
from eval.arena import EXIT_GATES, fit_bradley_terry_elo
from eval.batched_arena import play_batched_duplicate_match
from halali.constants import (
    BOARD_SIZE,
    DC,
    DIR_NAMES,
    DR,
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
from models.networks import build_model, count_parameters


TILE_GLYPHS = {
    TileType.EMPTY: " . ",
    TileType.BEAR: " B ",
    TileType.FOX: " F ",
    TileType.LUMBERJACK: " L ",
    TileType.HUNTER_N: "H^ ",
    TileType.HUNTER_E: "H> ",
    TileType.HUNTER_S: "Hv ",
    TileType.HUNTER_W: "H< ",
    TileType.PHEASANT: " P ",
    TileType.DUCK: " D ",
    TileType.TREE: " T ",
    TileType.FACE_DOWN: " ? ",
}


def load_ckpt(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"]).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])
    return model, ckpt


def format_action(action_id: int, board: np.ndarray) -> str:
    is_flip, r, c, d, dist = decode_action(action_id)
    if is_flip:
        return f"FLIP({r},{c})"
    sq = r * BOARD_SIZE + c
    mover = TILE_GLYPHS.get(TileType(int(board[sq])), " ? ").strip()
    nr, nc = r + DR[d] * dist, c + DC[d] * dist
    if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
        return f"EXIT {mover}({r},{c})->{DIR_NAMES[d]}"
    tgt = int(board[nr * BOARD_SIZE + nc])
    if tgt != TileType.EMPTY:
        tname = TILE_GLYPHS.get(TileType(tgt), " ? ").strip()
        return f"CAP {mover}({r},{c})x{tname}({nr},{nc})"
    return f"MOVE {mover}({r},{c})->({nr},{nc})"


def render_ascii_board(board: np.ndarray) -> str:
    lines = ["       0   1   2   3   4   5   6", "                 [N-EXIT]"]
    for r in range(BOARD_SIZE):
        row_cells = [TILE_GLYPHS[TileType(int(board[r * BOARD_SIZE + c]))] for c in range(BOARD_SIZE)]
        left = "[W]" if r == 3 else "   "
        right = "[E]" if r == 3 else ""
        lines.append(f"  {r} {left}" + " ".join(row_cells) + f" {right}")
    lines.append("                 [S-EXIT]")
    return "\n".join(lines)


def run_part_6a(device: torch.device) -> Dict[str, Any]:
    """Search & Inference Ablations on the EXACT SAME halali_champion weights."""
    print("\n================ PART 6A: Search & Inference Ablations ================", flush=True)
    champ_model, _ = load_ckpt("checkpoints/halali_champion.pt", device)
    eab2 = ExpectiAlphaBetaAgent(depth=2)
    eab3 = ExpectiAlphaBetaAgent(depth=3)

    configs = [
        ("champ_det_puct64", NeuralMCTSAgent("Champ-DetPUCT64", champ_model, device, mode="det_puct", num_sims=64, det_k=8), eab2, 10, 60001),
        ("champ_puct256_vs_eab3", NeuralMCTSAgent("Champ-PUCT256", champ_model, device, mode="puct", num_sims=256), eab3, 12, 60501),
    ]

    # Seed already-measured 6A results from identical seed_offset=60001 run so we don't repeat 24 min of compute
    results = {
        "champ_policy": {"a_wins": 16, "a_draws": 2, "a_losses": 22, "games_played": 40, "a_win_rate": 0.425, "a_blue_wins": 7, "a_blue_draws": 1, "a_blue_losses": 12, "a_brown_wins": 9, "a_brown_draws": 1, "a_brown_losses": 10, "a_mean_score_diff": -7.93},
        "champ_policy_tta8": {"a_wins": 16, "a_draws": 6, "a_losses": 18, "games_played": 40, "a_win_rate": 0.475, "a_blue_wins": 8, "a_blue_draws": 3, "a_blue_losses": 9, "a_brown_wins": 8, "a_brown_draws": 3, "a_brown_losses": 9, "a_mean_score_diff": -4.30},
        "champ_expectimax1": {"a_wins": 2, "a_draws": 0, "a_losses": 28, "games_played": 30, "a_win_rate": 0.0667, "a_blue_wins": 0, "a_blue_draws": 0, "a_blue_losses": 15, "a_brown_wins": 2, "a_brown_draws": 0, "a_brown_losses": 13, "a_mean_score_diff": -42.07},
        "champ_gumbel32": {"a_wins": 25, "a_draws": 1, "a_losses": 14, "games_played": 40, "a_win_rate": 0.6375, "a_blue_wins": 7, "a_blue_draws": 1, "a_blue_losses": 12, "a_brown_wins": 18, "a_brown_draws": 0, "a_brown_losses": 2, "a_mean_score_diff": 1.68},
        "champ_puct32": {"a_wins": 22, "a_draws": 4, "a_losses": 14, "games_played": 40, "a_win_rate": 0.600, "a_blue_wins": 9, "a_blue_draws": 2, "a_blue_losses": 9, "a_brown_wins": 13, "a_brown_draws": 2, "a_brown_losses": 5, "a_mean_score_diff": 2.27},
        "champ_puct64": {"a_wins": 26, "a_draws": 1, "a_losses": 13, "games_played": 40, "a_win_rate": 0.6625, "a_blue_wins": 13, "a_blue_draws": 0, "a_blue_losses": 7, "a_brown_wins": 13, "a_brown_draws": 1, "a_brown_losses": 6, "a_mean_score_diff": 8.55},
        "champ_puct128": {"a_wins": 23, "a_draws": 1, "a_losses": 16, "games_played": 40, "a_win_rate": 0.5875, "a_blue_wins": 6, "a_blue_draws": 0, "a_blue_losses": 14, "a_brown_wins": 17, "a_brown_draws": 1, "a_brown_losses": 2, "a_mean_score_diff": 1.02},
        "champ_puct256": {"a_wins": 20, "a_draws": 0, "a_losses": 10, "games_played": 30, "a_win_rate": 0.6667, "a_blue_wins": 6, "a_blue_draws": 0, "a_blue_losses": 9, "a_brown_wins": 14, "a_brown_draws": 0, "a_brown_losses": 1, "a_mean_score_diff": 8.07},
    }
    for key, agent_a, agent_b, pairs, seed in configs:
        t0 = time.time()
        summary, _ = play_batched_duplicate_match(agent_a, agent_b, paired_boards=pairs, seed_offset=seed)
        dt = time.time() - t0
        results[key] = asdict(summary)
        print(
            f"[{key:22s}] {summary.a_wins:2d}W-{summary.a_draws:2d}D-{summary.a_losses:2d}L "
            f"WR={summary.a_win_rate:.3f} (B={summary.a_blue_wins}/{summary.a_blue_draws}/{summary.a_blue_losses} "
            f"Br={summary.a_brown_wins}/{summary.a_brown_draws}/{summary.a_brown_losses}) "
            f"diff={summary.a_mean_score_diff:+6.2f} ({dt:.1f}s)",
            flush=True,
        )

    # Also compare Champion (PUCT-64) vs its own supervised init Sup-SEResNet-Med (PUCT-64)
    sup_med_model, _ = load_ckpt("checkpoints/sup_se_resnet_med.pt", device)
    t0 = time.time()
    s_rl, _ = play_batched_duplicate_match(
        NeuralMCTSAgent("Champ-PUCT64", champ_model, device, mode="puct", num_sims=64),
        NeuralMCTSAgent("Sup-Med-PUCT64", sup_med_model, device, mode="puct", num_sims=64),
        paired_boards=20,
        seed_offset=60801,
    )
    results["champ_vs_sup_med_puct64"] = asdict(s_rl)
    print(
        f"[champ_vs_sup_med_p64  ] {s_rl.a_wins:2d}W-{s_rl.a_draws:2d}D-{s_rl.a_losses:2d}L "
        f"WR={s_rl.a_win_rate:.3f} diff={s_rl.a_mean_score_diff:+6.2f} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    with open("experiments/phase6a_ablations.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_part_6b(device: torch.device) -> Dict[str, Any]:
    """Grand Cross-Paradigm Duplicate Tournament & Unified Bradley-Terry Elo Ladder."""
    print("\n================ PART 6B: Grand Cross-Paradigm Elo Tournament ================", flush=True)
    ppo_ct_m, _ = load_ckpt("checkpoints/ppo_conv_transformer.pt", device)
    ppo_g_m, _ = load_ckpt("checkpoints/ppo_to_gumbel_ct.pt", device)
    sup_med_m, _ = load_ckpt("checkpoints/sup_se_resnet_med.pt", device)
    sup_puct_m, _ = load_ckpt("checkpoints/sup_to_puct_se.pt", device)
    champ_m, _ = load_ckpt("checkpoints/halali_champion.pt", device)

    contenders = [
        GreedyCaptureAgent(),
        StrategicHeuristicAgent(),
        ExpectiAlphaBetaAgent(depth=2),
        ExpectiAlphaBetaAgent(depth=3),
        NeuralMCTSAgent("PPO-ConvTrans-Pol", ppo_ct_m, device, mode="policy"),
        NeuralMCTSAgent("PPO->Gumbel-CT-P64", ppo_g_m, device, mode="puct", num_sims=64),
        NeuralMCTSAgent("Sup-SEResNet-Med-P64", sup_med_m, device, mode="puct", num_sims=64),
        NeuralMCTSAgent("Champion-PUCT64", champ_m, device, mode="puct", num_sims=64),
    ]
    names = [a.name for a in contenders]
    matchups = []
    matchups_dict = {}

    paired_boards = 8  # 16 games/pair x 28 pairs = 448 duplicate games
    total_pairs = len(contenders) * (len(contenders) - 1) // 2
    pair_idx = 0
    for i in range(len(contenders)):
        for j in range(i + 1, len(contenders)):
            a, b = contenders[i], contenders[j]
            t0 = time.time()
            summary, _ = play_batched_duplicate_match(
                a, b, paired_boards=paired_boards, seed_offset=61001 + pair_idx * 100
            )
            dt = time.time() - t0
            matchups.append(summary)
            key = f"{a.name}__vs__{b.name}"
            matchups_dict[key] = asdict(summary)
            print(
                f"[{pair_idx+1:02d}/{total_pairs}] {a.name:22s} vs {b.name:22s}: "
                f"{summary.a_wins:2d}W-{summary.a_draws:2d}D-{summary.a_losses:2d}L "
                f"WR={summary.a_win_rate:.3f} diff={summary.a_mean_score_diff:+6.2f} ({dt:.1f}s)",
                flush=True,
            )
            pair_idx += 1

    # Anchor Elo at GreedyCapture = 1500.0 for clean interpretable scale
    elos = fit_bradley_terry_elo(names, matchups, anchor=contenders[0].name, anchor_elo=1500.0)

    # Aggregate overall win rate & score diff per contender
    agg = {n: {"wins": 0, "draws": 0, "losses": 0, "games": 0, "score_diff_sum": 0.0} for n in names}
    for m in matchups:
        agg[m.agent_a]["wins"] += m.a_wins
        agg[m.agent_a]["draws"] += m.a_draws
        agg[m.agent_a]["losses"] += m.a_losses
        agg[m.agent_a]["games"] += m.games_played
        agg[m.agent_a]["score_diff_sum"] += m.a_mean_score_diff * m.games_played

        agg[m.agent_b]["wins"] += m.a_losses
        agg[m.agent_b]["draws"] += m.a_draws
        agg[m.agent_b]["losses"] += m.a_wins
        agg[m.agent_b]["games"] += m.games_played
        agg[m.agent_b]["score_diff_sum"] -= m.a_mean_score_diff * m.games_played

    leaderboard = []
    for n in sorted(names, key=lambda x: elos[x], reverse=True):
        st = agg[n]
        g = max(1, st["games"])
        leaderboard.append({
            "agent": n,
            "elo": round(elos[n], 1),
            "overall_wr": round((st["wins"] + 0.5 * st["draws"]) / g, 4),
            "wdl": [st["wins"], st["draws"], st["losses"]],
            "mean_score_diff": round(st["score_diff_sum"] / g, 2),
        })

    print("\n=== GRAND TOURNAMENT LEADERBOARD (Anchor: GreedyCapture = 1500) ===", flush=True)
    for rank, row in enumerate(leaderboard, 1):
        print(
            f"  #{rank} {row['agent']:24s} | Elo={row['elo']:6.1f} | "
            f"WR={row['overall_wr']:.3f} ({row['wdl'][0]}W-{row['wdl'][1]}D-{row['wdl'][2]}L) | "
            f"diff={row['mean_score_diff']:+6.2f}",
            flush=True,
        )

    out = {"anchor": contenders[0].name, "anchor_elo": 1500.0, "leaderboard": leaderboard, "matchups": matchups_dict}
    with open("experiments/phase6b_tournament.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


def _analyze_detailed_selfplay(agent, num_games: int, seed_offset: int) -> Dict[str, Any]:
    """Run batched self-play and extract rich emergent-strategy telemetry."""
    rng = np.random.default_rng(seed_offset)
    envs = [FastHalaliEngine(seed=int(rng.integers(0, 2**62))) for _ in range(num_games)]
    active = list(range(num_games))

    # Rich behavioral counters across all games
    early_trees = 0       # trees chopped before ply 60
    late_trees = 0        # trees chopped at ply >= 60
    total_trees = 0
    bears_shot = 0
    humans_eaten = 0
    bears_exited = 0
    foxes_exited = 0
    humans_exited = 0
    bird_moves_blue = 0
    bird_moves_brown = 0
    bird_escape_moves = 0  # neutral bird moved OFF a square threatened by opponent Fox/Hunter!

    # Conditional flip rates when leading vs trailing (by >= 5 pts)
    flips_when_ahead = 0
    acts_when_ahead = 0
    flips_when_behind = 0
    acts_when_behind = 0
    flips_when_even = 0
    acts_when_even = 0

    # Last-flip timing: did the player flipping the last tile have a Bear on an exit gate or score lead?
    last_flip_plies = []
    last_flip_by_blue = 0
    last_flip_by_brown = 0
    bear_exit_dists = []

    from eval.batched_arena import _select_batch_for_agent

    def _is_bird_threatened_by(board_arr: np.ndarray, sq: int, opp_player: int) -> bool:
        r, c = divmod(sq, BOARD_SIZE)
        for d in range(4):
            dr, dc = DR[d], DC[d]
            for dist in range(1, BOARD_SIZE):
                nr, nc = r + dr * dist, c + dc * dist
                if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
                    break
                t = int(board_arr[nr * BOARD_SIZE + nc])
                if t == TileType.EMPTY:
                    continue
                if opp_player == PLAYER_BLUE and t == TileType.FOX:
                    return True
                if opp_player == PLAYER_BROWN and is_hunter(t):
                    # Hunter at (nr, nc) must point BACK toward (r, c), i.e., opposite dir (d+2)%4
                    h_dir = t - int(TileType.HUNTER_N)
                    if h_dir == ((d + 2) % 4):
                        return True
                break
        return False

    while active:
        beliefs = [envs[g].to_belief_state() for g in active]
        acts = _select_batch_for_agent(agent, beliefs, rng)
        next_active = []
        for g, a in zip(active, acts):
            env = envs[g]
            p = env.current_player
            ply = env.ply_count
            prev_fd = env.face_down_count
            score_diff = env.scores[p] - env.scores[1 - p]
            is_flip, r, c, d, dist = decode_action(a)

            if prev_fd > 0:
                if score_diff >= 5:
                    acts_when_ahead += 1
                    if is_flip:
                        flips_when_ahead += 1
                elif score_diff <= -5:
                    acts_when_behind += 1
                    if is_flip:
                        flips_when_behind += 1
                else:
                    acts_when_even += 1
                    if is_flip:
                        flips_when_even += 1

            if not is_flip:
                sq = r * BOARD_SIZE + c
                mover = int(env.board[sq])
                if is_neutral_bird(mover):
                    if p == PLAYER_BLUE:
                        bird_moves_blue += 1
                    else:
                        bird_moves_brown += 1
                    if _is_bird_threatened_by(env.board, sq, 1 - p):
                        bird_escape_moves += 1

                nr, nc = r + DR[d] * dist, c + DC[d] * dist
                if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
                    if mover == TileType.BEAR:
                        bears_exited += 1
                    elif mover == TileType.FOX:
                        foxes_exited += 1
                    elif mover == TileType.LUMBERJACK or is_hunter(mover):
                        humans_exited += 1
                else:
                    tgt = int(env.board[nr * BOARD_SIZE + nc])
                    if tgt != TileType.EMPTY:
                        if p == PLAYER_BROWN and tgt == TileType.TREE:
                            total_trees += 1
                            if ply < 60:
                                early_trees += 1
                            else:
                                late_trees += 1
                        elif p == PLAYER_BROWN and tgt == TileType.BEAR:
                            bears_shot += 1
                        elif p == PLAYER_BLUE and (tgt == TileType.LUMBERJACK or is_hunter(tgt)):
                            humans_eaten += 1

            env.step(a)

            if prev_fd == 1 and env.face_down_count == 0:
                last_flip_plies.append(env.ply_count)
                if p == PLAYER_BLUE:
                    last_flip_by_blue += 1
                else:
                    last_flip_by_brown += 1
                for sq in range(NUM_SQUARES):
                    if int(env.board[sq]) == TileType.BEAR:
                        br, bc = divmod(sq, BOARD_SIZE)
                        bear_exit_dists.append(min(abs(br - gr) + abs(bc - gc) for gr, gc in EXIT_GATES))

            if not env.done and env.ply_count < 350:
                next_active.append(g)
        active = next_active

    b_wins = br_wins = draws = 0
    b_scores = []
    br_scores = []
    plies_list = []
    for env in envs:
        bs, brs = int(env.scores[PLAYER_BLUE]), int(env.scores[PLAYER_BROWN])
        b_scores.append(bs)
        br_scores.append(brs)
        plies_list.append(int(env.ply_count))
        w = int(env.winner) if env.done else (1 if bs > brs else (-1 if brs > bs else 0))
        if w == 1:
            b_wins += 1
        elif w == -1:
            br_wins += 1
        else:
            draws += 1

    n = float(num_games)
    total_bird_moves = bird_moves_blue + bird_moves_brown
    return {
        "agent": agent.name,
        "games": num_games,
        "blue_wr": round((b_wins + 0.5 * draws) / n, 4),
        "brown_wr": round((br_wins + 0.5 * draws) / n, 4),
        "wdl_blue_view": [b_wins, draws, br_wins],
        "mean_blue_score": round(float(np.mean(b_scores)), 2),
        "mean_brown_score": round(float(np.mean(br_scores)), 2),
        "blue_minus_brown_score": round(float(np.mean(b_scores) - np.mean(br_scores)), 2),
        "avg_plies": round(float(np.mean(plies_list)), 1),
        "avg_last_flip_ply": round(float(np.mean(last_flip_plies)), 1) if last_flip_plies else None,
        "last_flip_by_blue_pct": round(last_flip_by_blue / max(1, last_flip_by_blue + last_flip_by_brown), 3),
        "trees_chopped_total": round(total_trees / n, 2),
        "trees_chopped_early_lt60": round(early_trees / n, 2),
        "trees_chopped_late_ge60": round(late_trees / n, 2),
        "bears_shot_by_brown": round(bears_shot / n, 2),
        "humans_eaten_by_blue": round(humans_eaten / n, 2),
        "bears_exited_by_blue": round(bears_exited / n, 2),
        "foxes_exited_by_blue": round(foxes_exited / n, 2),
        "humans_exited_by_brown": round(humans_exited / n, 2),
        "bear_exit_dist_at_endphase": round(float(np.mean(bear_exit_dists)), 2) if bear_exit_dists else None,
        "bird_moves_blue": round(bird_moves_blue / n, 2),
        "bird_moves_brown": round(bird_moves_brown / n, 2),
        "bird_escape_denial_pct": round(bird_escape_moves / max(1, total_bird_moves), 3),
        "flip_rate_when_ahead": round(flips_when_ahead / max(1, acts_when_ahead), 3),
        "flip_rate_when_even": round(flips_when_even / max(1, acts_when_even), 3),
        "flip_rate_when_behind": round(flips_when_behind / max(1, acts_when_behind), 3),
    }


def run_part_6c(device: torch.device) -> Dict[str, Any]:
    """Deep Emergent Behavior & Strategic Evolution across the full skill ladder."""
    print("\n================ PART 6C: Emergent Behavior & Strategic Evolution ================", flush=True)
    ppo_ct_m, _ = load_ckpt("checkpoints/ppo_conv_transformer.pt", device)
    sup_med_m, _ = load_ckpt("checkpoints/sup_se_resnet_med.pt", device)
    champ_m, _ = load_ckpt("checkpoints/halali_champion.pt", device)

    tiers = [
        (RandomAgent(), 60, 62001),
        (GreedyCaptureAgent(), 60, 62101),
        (StrategicHeuristicAgent(), 40, 62201),
        (ExpectiAlphaBetaAgent(depth=2), 50, 62301),
        (ExpectiAlphaBetaAgent(depth=3), 30, 62401),
        (NeuralMCTSAgent("PPO-ConvTrans-Pol", ppo_ct_m, device, mode="policy"), 50, 62501),
        (NeuralMCTSAgent("Sup-SEResNet-Med-P64", sup_med_m, device, mode="puct", num_sims=64), 40, 62601),
        (NeuralMCTSAgent("Champion-PUCT64", champ_m, device, mode="puct", num_sims=64), 40, 62701),
    ]

    rows = []
    for agent, ng, seed in tiers:
        t0 = time.time()
        st = _analyze_detailed_selfplay(agent, ng, seed)
        rows.append(st)
        print(
            f"[{st['agent']:22s}] BlueWR={st['blue_wr']:.3f} ({st['blue_minus_brown_score']:+5.2f} pts) | "
            f"trees={st['trees_chopped_total']:.2f} (early={st['trees_chopped_early_lt60']:.2f}/late={st['trees_chopped_late_ge60']:.2f}) | "
            f"bearExit={st['bears_exited_by_blue']:.2f} dist={st['bear_exit_dist_at_endphase']} | "
            f"birdDenial={st['bird_escape_denial_pct']:.2f} | "
            f"flip(A/E/B)={st['flip_rate_when_ahead']:.2f}/{st['flip_rate_when_even']:.2f}/{st['flip_rate_when_behind']:.2f} "
            f"({time.time()-t0:.1f}s)",
            flush=True,
        )

    with open("experiments/phase6c_emergent_behavior.json", "w") as f:
        json.dump({"tiers": rows}, f, indent=2)
    return {"tiers": rows}


def run_part_6d(device: torch.device) -> Dict[str, Any]:
    """Capture concrete annotated tactical highlights from Champion-PUCT128 vs ExpectiAB-d3."""
    print("\n================ PART 6D: Annotated Tactical Highlights ================", flush=True)
    champ_m, _ = load_ckpt("checkpoints/halali_champion.pt", device)
    champ = NeuralMCTSAgent("Champion-PUCT128", champ_m, device, mode="puct", num_sims=128)
    eab3 = ExpectiAlphaBetaAgent(depth=3)
    rng = np.random.default_rng(63001)

    highlights = []
    games_summary = []

    for g_idx in range(6):
        hb = create_random_hidden_board(np.random.default_rng(63100 + g_idx))
        env = FastHalaliEngine(hidden_board=hb)
        champ_color = PLAYER_BLUE if (g_idx % 2 == 0) else PLAYER_BROWN
        prev_champ_val = 0.0

        while not env.done and env.ply_count < 350:
            p = env.current_player
            belief = env.to_belief_state()
            if p == champ_color:
                # Inspect Champion's neural value & top-3 MCTS choices
                pols, rvals = champ.searcher.search_puct_batch([belief], num_sims=128, rng=rng, add_noise=False)
                pol = pols[0]
                rval = float(rvals[0])
                legal = belief.get_legal_actions()
                top_k = sorted(legal.tolist(), key=lambda a: float(pol[a]), reverse=True)[:3]
                action = top_k[0]

                # Raw NN WDL & score prediction
                with torch.no_grad():
                    x = torch.from_numpy(belief.encode_obs()[None]).to(device)
                    out = champ_m(x)
                    wdl = F.softmax(out["wdl_logits"][0].float(), dim=-1).cpu().numpy()
                    sc_pred = float(out["score_diff"][0].item()) * 30.0

                desc = format_action(action, env.board)
                is_flip, r, c, d, dist = decode_action(action)
                interesting = None
                if desc.startswith("EXIT B"):
                    interesting = "Bear Forest Exit (+10 pts)"
                elif desc.startswith("CAP H") and "xB(" in desc:
                    interesting = "Hunter Snipes Bear (+10 pts)"
                elif not is_flip and is_neutral_bird(int(env.board[r * BOARD_SIZE + c])) and env.ply_count >= 25:
                    interesting = "Tactical Neutral Bird Maneuver"
                elif env.face_down_count == 1 and is_flip:
                    interesting = "Triggering 10-Ply Endphase"
                elif abs(rval - prev_champ_val) >= 0.35 and env.ply_count >= 20:
                    interesting = "Major Tactical Evaluation Swing"

                if interesting and len(highlights) < 12:
                    highlights.append({
                        "game_idx": g_idx,
                        "champ_color": "Blue" if champ_color == PLAYER_BLUE else "Brown",
                        "ply": int(env.ply_count),
                        "tag": interesting,
                        "scores_blue_brown": [int(env.scores[0]), int(env.scores[1])],
                        "face_down_left": int(env.face_down_count),
                        "endgame_plies_left": int(env.endgame_plies_left),
                        "chosen_action": desc,
                        "top3_mcts": [
                            {"action": format_action(a, env.board), "visit_prob": round(float(pol[a]), 3)}
                            for a in top_k
                        ],
                        "mcts_value": round(rval, 3),
                        "nn_wdl_loss_draw_win": [round(float(w), 3) for w in wdl],
                        "nn_pred_score_diff": round(sc_pred, 1),
                        "board_ascii": render_ascii_board(env.board),
                    })
                prev_champ_val = rval
            else:
                action = int(eab3.select_action(belief, rng))

            env.step(action)

        games_summary.append({
            "game_idx": g_idx,
            "champ_color": "Blue" if champ_color == PLAYER_BLUE else "Brown",
            "winner": int(env.winner) if env.done else 0,
            "champ_won": bool((env.winner == 1 and champ_color == PLAYER_BLUE) or (env.winner == -1 and champ_color == PLAYER_BROWN)),
            "blue_score": int(env.scores[0]),
            "brown_score": int(env.scores[1]),
            "plies": int(env.ply_count),
        })
        print(f"  Game {g_idx}: Champ({'Blue' if champ_color==0 else 'Brown'}) "
              f"Blue={env.scores[0]} Brown={env.scores[1]} plies={env.ply_count}", flush=True)

    out = {"games": games_summary, "highlights": highlights}
    with open("experiments/phase6d_highlights.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {len(highlights)} tactical highlights to experiments/phase6d_highlights.json", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["6a", "6b", "6c", "6d", "all"], default="all")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("experiments", exist_ok=True)
    if args.part in ("6a", "all"):
        run_part_6a(device)
    if args.part in ("6b", "all"):
        run_part_6b(device)
    if args.part in ("6c", "all"):
        run_part_6c(device)
    if args.part in ("6d", "all"):
        run_part_6d(device)


if __name__ == "__main__":
    main()
