"""Track 19 Stage 3: Bugfixed P256 Gumbel RL + ExpectiAB-Pro-d5-q2 League + Draw-Preserving WDL/TD.

Upgrades over Stage 2 (directly addressing HALALI_GAME_THEORY_V41.md):
  1. Uses fixed fast_mcts.cpp where true draws (including 100-ply no-progress) always score 0.0.
  2. Draw-preserving WDL + scalar TD loss: wdl_logits trains on pure categorical terminal WDL
     (never zeroing draw mass!) while a dedicated MSE(value_from_wdl, td_v) gives low-variance TD(0.85).
  3. 100% retention of rare critical states (fd <= 3 endgame or own_count <= 1 elimination/cash-out).
  4. Stronger P256 Gumbel teacher (exact integer 4/8/16/32 halving visits, c_visit=16, c_scale=0.13).
  5. Upgraded classical league boss: ExpectiAB-Pro-d5-q2 (+5.9 margin over d4 + exact d10 endgame)
     alongside ExpectiAB-d4-V2, past snapshots, and 80-85% self-play.
  6. Blue vs Brown color splits logged on every periodic P128 gate.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ["HALALI_CHANCE_MODE"] = "baseline"

import numpy as np
import torch
import torch.nn.functional as F

from agents.fast_neural_mcts import FastBatchedChanceMCTS, load_fast_mcts_lib
from agents.search_agents import ExpectiAlphaBetaAgent, ExpectiAlphaBetaProAgent
from eval.batched_arena import play_batched_duplicate_match
from halali.constants import ACTION_SPACE_SIZE
from models.networks import build_model, count_parameters, value_from_wdl
from scripts.eval_track8_matched import SAFETY_LIMIT, board_values, bootstrap, load_model, record_match
from scripts.eval_track13 import Player
from scripts.eval_track16 import Classical
from scripts.probe_track19 import run_probes
from scripts.run_track9_distill import atomic, digest
from scripts.track19_stage1 import _apply_d4_batch_gpu, collect_arm
from scripts.track19_stage2 import make_replay_evaluator, pack_rows_to_arrays

PARENT = ROOT / "checkpoints/track15_extended.pt"
PFSP5A = ROOT / "checkpoints/pfsp_league_s5a.pt"


def stage3_schedule(gen: int, games_per_gen: int, smoke: bool) -> List[Tuple[str, int, str]]:
    if smoke:
        return [("self", 4, "self"), ("pro5", 2, "pro5"), ("past", 2, "track15")]
    if gen < 6:
        # 80% P256 self-play + 6% ExpectiAB-Pro-d5-q2 + 4% d4-V2 + 10% past/champion league
        n_pro = int(round(games_per_gen * 0.06))
        n_v2 = int(round(games_per_gen * 0.04))
        n_past = int(round(games_per_gen * 0.10))
        n_self = games_per_gen - n_pro - n_v2 - n_past
    else:
        # Late scaling: 85% self-play + 5% ExpectiAB-Pro-d5-q2 anti-forgetting + 10% past snapshots
        n_pro = int(round(games_per_gen * 0.05))
        n_v2 = 0
        n_past = int(round(games_per_gen * 0.10))
        n_self = games_per_gen - n_pro - n_v2 - n_past
    return [
        ("self", n_self, "self"),
        ("pro5", n_pro, "pro5"),
        ("d4v2", n_v2, "d4v2"),
        ("league", n_past, "league"),
    ]


def run_gate_with_colors(
    ema_model: torch.nn.Module,
    t15_search: FastBatchedChanceMCTS,
    device: torch.device,
    pairs: int,
    sims: int,
    depth: int,
    seed_base: int,
) -> dict:
    cand_search = FastBatchedChanceMCTS(ema_model, device, fpu_reduction=0.15, score_weight=0.08)
    cand_search.puct_evaluator = make_replay_evaluator(ema_model, device, cand_search.score_weight)

    class EvalPlayer(Player):
        def __init__(self, name, search, cfg):
            super().__init__(name, search, cfg)
            self.adaptive = False

    out = {}
    for mname, opp_kind, s_off in [("vs_track15", "t15", 0), ("vs_d4", "d4", 50_000)]:
        seed = seed_base + s_off
        cfg = dict(seed=seed, pairs=pairs, classical_depth=depth, schedule=dict(base=sims))
        pa = EvalPlayer("cand", cand_search, cfg)
        pb = Classical(cfg) if opp_kind == "d4" else EvalPlayer("track15", t15_search, cfg)
        if opp_kind == "d4":
            pb.name = "d4"
        snaps = {}
        try:
            summary, games = play_batched_duplicate_match(
                pa, pb, paired_boards=pairs, seed_offset=seed, max_plies_safety=SAFETY_LIMIT, scores_at_350=snaps
            )
        finally:
            if isinstance(pb, Classical):
                pb.pool.shutdown()
        full = record_match(summary, games, snaps)
        vals = board_values(full, "cand", pb.name, seed, pairs)
        est = bootstrap(vals)["natural"]
        ov, bl, br = est["overall"], est["blue"], est["brown"]
        margins = [((g.blue_score - g.brown_score) if g.blue_name == "cand" else (g.brown_score - g.blue_score)) for g in games]
        outcomes = [((1.0 + g.winner) / 2.0 if g.blue_name == "cand" else (1.0 - g.winner) / 2.0) for g in games]
        l_m = [m for m, o in zip(margins, outcomes) if o == 0.0]
        out[mname] = dict(
            score=round(ov["score"], 4),
            ci95=[round(x, 4) for x in ov["score_ci95"]],
            margin=round(ov["margin"], 2),
            blue_score=round(bl["score"], 4),
            brown_score=round(br["score"], 4),
            blow50=sum(1 for m in l_m if m <= -50),
            losses=len(l_m),
            mean_plies=round(float(np.mean([g.plies for g in games])), 1),
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-ckpt", required=True)
    p.add_argument("--run-name", default="track19_s3_p256")
    p.add_argument("--gens", type=int, default=16)
    p.add_argument("--games-per-gen", type=int, default=512)
    p.add_argument("--batch-games", type=int, default=128)
    p.add_argument("--sims", type=int, default=256)
    p.add_argument("--steps-per-gen", type=int, default=450)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=9e-5)
    p.add_argument("--eta-min", type=float, default=2e-5)
    p.add_argument("--kl-anchor", type=float, default=0.01)
    p.add_argument("--window-gens", type=int, default=4)
    p.add_argument("--gumbel-c-visit", type=float, default=16.0)
    p.add_argument("--gumbel-c-scale", type=float, default=0.13)
    p.add_argument("--seed", type=int, default=19_500_001)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    assert load_fast_mcts_lib().mcts_chance_mode() == 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    init_path = Path(args.init_ckpt)
    ckpt_obj = torch.load(init_path, map_location="cpu", weights_only=False)
    arch = ckpt_obj["arch"]
    model = build_model(arch).to(device)
    model.load_state_dict(ckpt_obj["model_state_dict"], strict=True)
    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    print(f"Loaded Stage-3 init {init_path} ({arch}, {count_parameters(model):,} params) on {device}", flush=True)

    t15_model = load_model(PARENT, device)
    t15_search = FastBatchedChanceMCTS(t15_model, device, fpu_reduction=0.15, score_weight=0.08)
    t15_search.puct_evaluator = make_replay_evaluator(t15_model, device, t15_search.score_weight)

    pro5 = ExpectiAlphaBetaProAgent(depth=2 if args.smoke else 5, max_flips_root=5, eval_mode=0, q_depth=2, node_limit=2_000_000)
    d4_v1 = ExpectiAlphaBetaAgent(depth=2 if args.smoke else 4, eval_mode=1)

    n_gens = 2 if args.smoke else args.gens
    games_per_gen = 8 if args.smoke else args.games_per_gen
    sims = 16 if args.smoke else args.sims
    steps_per_gen = 15 if args.smoke else args.steps_per_gen
    batch_size = 64 if args.smoke else args.batch_size
    batch_g = 8 if args.smoke else args.batch_games
    max_plies = 120 if args.smoke else 450
    max_rows = 40 if args.smoke else 150

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-4, betas=(0.9, 0.95))
    total_steps = n_gens * steps_per_gen
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    window_bufs: List[dict] = []
    past_snapshots: List[dict] = [copy.deepcopy(ema_model.state_dict())]
    out_dir = ROOT / ("logs" if args.smoke else "checkpoints")
    exp_dir = ROOT / ("logs" if args.smoke else "experiments")
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_out = out_dir / f"{args.run_name}.pt"
    best_ckpt_out = out_dir / f"{args.run_name}_best.pt"
    report_out = exp_dir / f"{args.run_name}.json"

    rng = np.random.default_rng(args.seed + 100)
    history = []
    best_gate_score = -1.0
    gstep = 0
    t_all = time.monotonic()

    def sample_batch_from_buf(buf: dict, k: int):
        idxs = rng.integers(0, buf["n"], size=k)
        pi = np.zeros((k, ACTION_SPACE_SIZE), dtype=np.float32)
        offs, acts, prs = buf["offsets"], buf["actions"], buf["probs"]
        for j, i in enumerate(idxs):
            s, e = offs[i], offs[i + 1]
            pi[j, acts[s:e]] = prs[s:e].astype(np.float32)
        syms = rng.integers(0, 8, size=k)
        x_np, pi_np, opp_np, fate_np = _apply_d4_batch_gpu(
            buf["obs46"][idxs].astype(np.float32), pi, buf["opp_action"][idxs], buf["fate"][idxs], syms
        )
        return (
            x_np, pi_np, buf["wdl_cls"][idxs], buf["td_v"][idxs],
            buf["final_margin"][idxs], buf["st_val"][idxs], buf["st_score"][idxs], opp_np, fate_np,
        )

    for gen in range(n_gens):
        gen_t0 = time.monotonic()
        ema_model.eval()
        # Consistent score_weight=0.08 matching eval + exact 0.0 terminal draw value!
        gen_search = FastBatchedChanceMCTS(
            ema_model, device, fpu_reduction=0.15, score_weight=0.08, gumbel_m=16,
            gumbel_c_visit=args.gumbel_c_visit, gumbel_c_scale=args.gumbel_c_scale,
        )
        gen_search.puct_evaluator = make_replay_evaluator(ema_model, device, gen_search.score_weight)

        sched = stage3_schedule(gen, games_per_gen, args.smoke)
        gen_rows = []
        arm_reports = []
        gid_off = gen * 10_000

        for aid, (aname, ng, okind) in enumerate(sched):
            if ng <= 0:
                continue
            sbase = args.seed + gen * 1_000_000 + aid * 100_000
            if okind == "self":
                rows, st = collect_arm(
                    aname, aid, ng, sbase, gen_search, "self", None, sims, 0, None,
                    batch_g, max_plies, max_rows, 0.15, gid_off,
                )
            elif okind == "pro5":
                rows, st = collect_arm(
                    aname, aid, ng, sbase, gen_search, "classical", pro5, sims, 0, None,
                    batch_g, max_plies, max_rows, 0.15, gid_off,
                )
            elif okind == "d4v2":
                rows, st = collect_arm(
                    aname, aid, ng, sbase, gen_search, "classical", d4_v1, sims, 0, None,
                    batch_g, max_plies, max_rows, 0.15, gid_off,
                )
            else:
                # 50% past snapshots, 50% Track 15 anchor
                if gen % 2 == 0:
                    snap_m = build_model(arch).to(device).eval().requires_grad_(False)
                    snap_m.load_state_dict(past_snapshots[int(rng.integers(0, len(past_snapshots)))], strict=True)
                    opp_s = FastBatchedChanceMCTS(snap_m, device, fpu_reduction=0.15, score_weight=0.08)
                    opp_s.puct_evaluator = make_replay_evaluator(snap_m, device, opp_s.score_weight)
                    rows, st = collect_arm(
                        "league_past", aid, ng, sbase, gen_search, "pfsp", opp_s, sims, 16 if args.smoke else 128, None,
                        batch_g, max_plies, max_rows, 0.15, gid_off,
                    )
                    del opp_s, snap_m
                else:
                    rows, st = collect_arm(
                        "league_t15", aid, ng, sbase, gen_search, "pfsp", t15_search, sims, 16 if args.smoke else 128, None,
                        batch_g, max_plies, max_rows, 0.15, gid_off,
                    )
            gen_rows.extend(rows)
            arm_reports.append(st)
            gid_off += ng

        del gen_search
        if device.type == "cuda":
            torch.cuda.empty_cache()

        gen_buf = pack_rows_to_arrays(gen_rows)
        window_bufs.append(gen_buf)
        if len(window_bufs) > args.window_gens:
            window_bufs.pop(0)

        offs, prs = gen_buf["offsets"], gen_buf["probs"]
        ents = []
        for i in range(min(2000, gen_buf["n"])):
            pr = prs[offs[i] : offs[i + 1]].astype(np.float64)
            pr = pr[pr > 1e-9]
            ents.append(float(-np.sum(pr * np.log(pr))))
        gen_pi_ent = round(float(np.mean(ents)), 4)

        ref_model = copy.deepcopy(ema_model).eval().requires_grad_(False)
        model.train()
        loss_acc = {k: 0.0 for k in ("pol", "soft", "opp", "wdl", "td", "score", "stv", "fate", "kl")}

        for _ in range(steps_per_gen):
            prog = gstep / max(1, total_steps - 1)
            cur_lr = args.eta_min + 0.5 * (args.lr - args.eta_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            parts = []
            if len(window_bufs) == 1:
                parts.append(sample_batch_from_buf(window_bufs[0], batch_size))
            else:
                k_new = int(round(batch_size * 0.42))
                k_old = batch_size - k_new
                parts.append(sample_batch_from_buf(window_bufs[-1], k_new))
                old_list = window_bufs[:-1]
                per_old = [k_old // len(old_list)] * len(old_list)
                for r_i in range(k_old % len(old_list)):
                    per_old[r_i] += 1
                for ob, ko in zip(old_list, per_old):
                    if ko > 0:
                        parts.append(sample_batch_from_buf(ob, ko))

            x_t = torch.from_numpy(np.concatenate([q[0] for q in parts], axis=0)).to(device, non_blocking=True)
            pi_t = torch.from_numpy(np.concatenate([q[1] for q in parts], axis=0)).to(device, non_blocking=True)
            wdl_cls_t = torch.from_numpy(np.concatenate([q[2] for q in parts], axis=0)).long().to(device, non_blocking=True)
            td_t = torch.from_numpy(np.concatenate([q[3] for q in parts], axis=0)).to(device, non_blocking=True)
            m_t = torch.from_numpy(np.concatenate([q[4] for q in parts], axis=0)).to(device, non_blocking=True)
            stv_t = torch.from_numpy(np.concatenate([q[5] for q in parts], axis=0)).to(device, non_blocking=True)
            sts_t = torch.from_numpy(np.concatenate([q[6] for q in parts], axis=0)).to(device, non_blocking=True)
            opp_t = torch.from_numpy(np.concatenate([q[7] for q in parts], axis=0)).long().to(device, non_blocking=True)
            fate_t = torch.from_numpy(np.concatenate([q[8] for q in parts], axis=0)).long().to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                out = model(x_t, return_aux=True)
                logp = F.log_softmax(out["policy_logits"], dim=-1)
                l_pol = -(pi_t * logp).sum(dim=-1).mean()
                pi_soft = torch.where(pi_t > 0, pi_t.clamp_min(1e-8).pow(0.25), torch.zeros_like(pi_t))
                pi_soft = pi_soft / pi_soft.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                l_soft = -(pi_soft * F.log_softmax(out["soft_policy_logits"], dim=-1)).sum(dim=-1).mean()
                valid_opp = opp_t >= 0
                l_opp = F.cross_entropy(out["opp_policy_logits"][valid_opp], opp_t[valid_opp]) if valid_opp.any() else logp.new_zeros(())

                # Draw-preserving WDL + scalar TD(0.85) value loss!
                l_wdl = F.cross_entropy(out["wdl_logits"], wdl_cls_t)
                l_td = F.mse_loss(value_from_wdl(out["wdl_logits"]), td_t.clamp(-1.0, 1.0))

                l_score = F.smooth_l1_loss(out["score_diff"], m_t, beta=0.5)
                l_stv = F.mse_loss(out["st_val"].tanh(), stv_t)
                l_sts = F.smooth_l1_loss(out["st_score"], sts_t, beta=0.3)
                l_fate = F.cross_entropy(out["fate_logits"], fate_t)

                with torch.no_grad():
                    ref_p = F.softmax(ref_model(x_t)["policy_logits"].float(), dim=-1)
                l_kl = -(ref_p * logp.float()).sum(dim=-1).mean() + (ref_p * ref_p.clamp_min(1e-8).log()).sum(dim=-1).mean()

                loss = (
                    1.0 * l_pol
                    + 0.4 * l_soft
                    + 0.25 * l_opp
                    + 0.65 * l_wdl
                    + 0.70 * l_td
                    + 0.35 * l_score
                    + 0.30 * l_stv
                    + 0.20 * l_sts
                    + 0.25 * l_fate
                    + args.kl_anchor * l_kl
                )

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            with torch.no_grad():
                for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                    p_ema.lerp_(p_cur, 1.0 - 0.995)

            for k, v in zip(loss_acc.keys(), (l_pol, l_soft, l_opp, l_wdl, l_td, l_score, l_stv, l_fate, l_kl)):
                loss_acc[k] += float(v.detach())
            gstep += 1

        del ref_model
        ema_model.eval()

        payload = dict(
            arch=arch,
            params=count_parameters(ema_model),
            model_state_dict={k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
            generation=gen,
            total_games=(gen + 1) * games_per_gen,
        )
        atomic(ckpt_out, lambda f: torch.save(payload, f))

        if (gen + 1) % 2 == 0:
            past_snapshots.append(copy.deepcopy(ema_model.state_dict()))
            if len(past_snapshots) > 6:
                past_snapshots.pop(0)

        gate_res = None
        probe_res = None
        if (gen + 1) % 2 == 0 or gen == n_gens - 1:
            probe_res = run_probes(str(ckpt_out), device.type)
            gate_res = run_gate_with_colors(
                ema_model, t15_search, device,
                pairs=4 if args.smoke else 64,
                sims=8 if args.smoke else 128,
                depth=2 if args.smoke else 4,
                seed_base=198_500_001 + gen * 200_000,
            )
            g_t15 = gate_res["vs_track15"]
            g_d4 = gate_res["vs_d4"]
            esc = probe_res["long_range_hunter_escape"]
            sht = probe_res["long_range_hunter_capture"]
            fl = probe_res["open_ray_flip_risk"]
            print(
                f"  [GATE gen {gen}] vs_T15={g_t15['score']*100:.1f}% (B:{g_t15['blue_score']*100:.0f}% R:{g_t15['brown_score']*100:.0f}%, m={g_t15['margin']:+.1f}) "
                f"| vs_d4={g_d4['score']*100:.1f}% (B:{g_d4['blue_score']*100:.0f}% R:{g_d4['brown_score']*100:.0f}%, m={g_d4['margin']:+.1f}, blow50={g_d4['blow50']}/{g_d4['losses']}) "
                f"| esc_d4={esc['4']['mass']*100:.0f}% shoot_d4={sht['4']['mass']*100:.0f}% flip_risk={fl['risk_share_of_flips']*100:.1f}%",
                flush=True,
            )
            comb = 0.65 * g_t15["score"] + 0.35 * g_d4["score"]
            if comb > best_gate_score:
                best_gate_score = comb
                atomic(best_ckpt_out, lambda f: torch.save(payload, f))

        row = dict(
            gen=gen,
            new_games=games_per_gen,
            total_games=(gen + 1) * games_per_gen,
            gen_rows=gen_buf["n"],
            gen_pi_ent=gen_pi_ent,
            lr=round(cur_lr, 6),
            losses={k: round(v / max(1, steps_per_gen), 4) for k, v in loss_acc.items()},
            arms=arm_reports,
            gate=gate_res,
            probe_summary=None if probe_res is None else dict(
                esc_d4=probe_res["long_range_hunter_escape"]["4"]["mass"],
                esc_d5=probe_res["long_range_hunter_escape"]["5"]["mass"],
                shoot_d4=probe_res["long_range_hunter_capture"]["4"]["mass"],
                shoot_d5=probe_res["long_range_hunter_capture"]["5"]["mass"],
                flip_risk=probe_res["open_ray_flip_risk"]["risk_share_of_flips"],
            ),
            seconds=round(time.monotonic() - gen_t0, 1),
        )
        history.append(row)
        print(
            f"[gen {gen:02d}/{n_gens-1}] rows={gen_buf['n']} pi_ent={gen_pi_ent:.3f} "
            f"pol={row['losses']['pol']:.3f} wdl={row['losses']['wdl']:.3f} td={row['losses']['td']:.3f} kl={row['losses']['kl']:.4f} ({row['seconds']:.1f}s)",
            flush=True,
        )

        report = dict(
            run_name=args.run_name,
            arch=arch,
            init_ckpt=str(init_path),
            gens_completed=gen + 1,
            total_games=(gen + 1) * games_per_gen,
            ckpt_sha256=digest(ckpt_out),
            best_ckpt_sha256=digest(best_ckpt_out) if best_ckpt_out.is_file() else None,
            history=history,
            total_seconds=round(time.monotonic() - t_all, 1),
        )
        atomic(report_out, lambda f: f.write(json.dumps(report, indent=2).encode()))

    print(f"Stage 3 completed {n_gens} gens ({n_gens * games_per_gen} games) in {time.monotonic()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
