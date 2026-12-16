#!/usr/bin/env python3
"""Track 2: Architecture Scaling — HalaliHybridAttnSEResNet + 49x4 Tile-Fate Auxiliary Head.

Stage 2A (Pure Self-Play Distillation, ~10 min):
  Distills `hybrid_attn_se_med` (2.73M params: KataGo Global-Pooling SE-ResNet +
  2 Spatial 2D-RelPos Attention blocks + 49x4 Tile-Fate Auxiliary Head) from
  Track 1's pure self-play dataset (`data/gen2_selfplay_200k.npz` — zero classical
  teacher ceiling!), with exact 8x D4 symmetry and Tile-Fate dense supervision.

Stage 2B (Chance-Node AlphaZero Self-Play Scaling, ~2-2.5 hours):
  Runs 40 iters x 128 games = 5,120 new self-play games (`128/32 sims`, root-value
  blending 0.25, Tile-Fate loss 0.25, policy pruning 0.015), periodically benchmarking
  against `ExpectiAB-d2`, `ExpectiAB-d3`, and Track 1's `champion_gen2_best`!
"""

import argparse
import json
import os
import sys
import time
from dataclasses import asdict

if "/content/halali-ai" not in sys.path:
    sys.path.insert(0, "/content/halali-ai")
os.chdir("/content/halali-ai")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.neural_mcts import NeuralMCTSAgent
from agents.search_agents import ExpectiAlphaBetaAgent
from eval.batched_arena import play_batched_duplicate_match
from halali.engine import transform_obs_batch, transform_policy_batch
from models.networks import build_model, count_parameters, value_from_wdl
from scripts.notify import send_ntfy
from training.az_trainer import AlphaZeroTrainer, transform_grid_batch


def load_frozen(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    m = build_model(ckpt["arch"]).to(device).eval()
    m.load_state_dict(ckpt["model_state_dict"])
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def distill_from_selfplay_npz(
    npz_path: str,
    arch: str,
    save_path: str,
    device: torch.device,
    epochs: int = 16,
    batch_size: int = 256,
    lr: float = 1.2e-3,
    value_blend: float = 0.25,
    fate_loss_weight: float = 0.25,
    seed: int = 20262,
):
    print(f"\n=== Stage 2A: Pure Self-Play Distillation ({arch}) from {npz_path} ===", flush=True)
    d = np.load(npz_path)
    obs_all = d["obs"]              # (N, 36, 7, 7) float16
    mask_all = d["mask"]            # (N, 1421) bool
    pol_all = d["policy"]           # (N, 1421) float16
    wdl_all = d["wdl"]              # (N,) int8
    score_all = d["score"]          # (N,) float32
    rval_all = d["root_val"]        # (N,) float32
    fate_all = d["fate"]            # (N, 7, 7) uint8
    tpol_all = d["train_policy"]    # (N,) bool

    n = obs_all.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(2048, int(0.05 * n))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    model = build_model(arch).to(device)
    print(
        f"[Distill] arch={arch} params={count_parameters(model):,} "
        f"train={len(tr_idx):,} val={len(val_idx):,} epochs={epochs}",
        flush=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history = []
    t0 = time.time()
    best_val_loss = 1e9

    for ep in range(1, epochs + 1):
        model.train()
        ep_perm = rng.permutation(tr_idx)
        n_batches = len(ep_perm) // batch_size
        tot = {"pi": 0.0, "wdl": 0.0, "vb": 0.0, "sc": 0.0, "fate": 0.0, "loss": 0.0}

        for bi in range(n_batches):
            idxs = ep_perm[bi * batch_size : (bi + 1) * batch_size]
            syms = rng.integers(0, 8, size=batch_size)

            obs_b = transform_obs_batch(obs_all[idxs].astype(np.float32), syms)
            mask_b = transform_policy_batch(mask_all[idxs], syms)
            pol_b = transform_policy_batch(pol_all[idxs].astype(np.float32), syms)
            fate_b = transform_grid_batch(fate_all[idxs].astype(np.int64), syms)

            obs = torch.from_numpy(obs_b).to(device, non_blocking=True)
            mask = torch.from_numpy(mask_b).to(device, non_blocking=True)
            pol_tgt = torch.from_numpy(pol_b).to(device, non_blocking=True)
            wdl_tgt = torch.from_numpy(wdl_all[idxs].astype(np.int64)).to(device, non_blocking=True)
            score_tgt = torch.from_numpy(score_all[idxs]).to(device, non_blocking=True)
            rval_tgt = torch.from_numpy(rval_all[idxs]).to(device, non_blocking=True)
            fate_tgt = torch.from_numpy(fate_b).to(device, non_blocking=True)
            tpol = torch.from_numpy(tpol_all[idxs]).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                out = model(obs)
                masked_logits = out["policy_logits"].float().masked_fill(~mask, -1e9)
                log_p = F.log_softmax(masked_logits, dim=-1)
                per_sample_pi = -(pol_tgt * log_p.masked_fill(~mask, 0.0)).sum(dim=-1)
                pi_loss = per_sample_pi[tpol].mean() if tpol.any() else per_sample_pi.mean() * 0.0

                wdl_logits = out["wdl_logits"].float()
                wdl_loss = F.cross_entropy(wdl_logits, wdl_tgt)
                score_loss = F.smooth_l1_loss(out["score_diff"].float(), score_tgt)

                term_v = wdl_tgt.float() - 1.0
                blended_v = (1.0 - value_blend) * term_v + value_blend * rval_tgt
                val_blend_loss = F.smooth_l1_loss(value_from_wdl(wdl_logits), blended_v)

                fate_loss = F.cross_entropy(out["fate_logits"].float(), fate_tgt)
                loss = (
                    pi_loss
                    + 0.8 * wdl_loss
                    + 0.6 * val_blend_loss
                    + 0.5 * score_loss
                    + fate_loss_weight * fate_loss
                )

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(opt)
            scaler.update()

            tot["pi"] += float(pi_loss.item())
            tot["wdl"] += float(wdl_loss.item())
            tot["vb"] += float(val_blend_loss.item())
            tot["sc"] += float(score_loss.item())
            tot["fate"] += float(fate_loss.item())
            tot["loss"] += float(loss.item())

        sched.step()
        for k in tot:
            tot[k] /= max(1, n_batches)

        # Validation
        model.eval()
        val_pi, val_wdl, val_fate, val_top1, val_pol_cnt = 0.0, 0.0, 0.0, 0, 0
        v_batches = 0
        with torch.no_grad():
            for vi in range(0, len(val_idx), batch_size):
                idxs = val_idx[vi : vi + batch_size]
                obs = torch.from_numpy(obs_all[idxs].astype(np.float32)).to(device)
                mask = torch.from_numpy(mask_all[idxs]).to(device)
                pol_tgt = torch.from_numpy(pol_all[idxs].astype(np.float32)).to(device)
                wdl_tgt = torch.from_numpy(wdl_all[idxs].astype(np.int64)).to(device)
                fate_tgt = torch.from_numpy(fate_all[idxs].astype(np.int64)).to(device)
                tpol = torch.from_numpy(tpol_all[idxs]).to(device)

                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    out = model(obs)
                ml = out["policy_logits"].float().masked_fill(~mask, -1e9)
                lp = F.log_softmax(ml, dim=-1)
                ps = -(pol_tgt * lp.masked_fill(~mask, 0.0)).sum(dim=-1)
                if tpol.any():
                    val_pi += float(ps[tpol].mean().item())
                    pred_a = ml[tpol].argmax(dim=-1)
                    tgt_a = pol_tgt[tpol].argmax(dim=-1)
                    val_top1 += int((pred_a == tgt_a).sum().item())
                    val_pol_cnt += int(tpol.sum().item())
                val_wdl += float(F.cross_entropy(out["wdl_logits"].float(), wdl_tgt).item())
                val_fate += float(F.cross_entropy(out["fate_logits"].float(), fate_tgt).item())
                v_batches += 1

        val_pi /= max(1, v_batches)
        val_wdl /= max(1, v_batches)
        val_fate /= max(1, v_batches)
        val_acc = val_top1 / max(1, val_pol_cnt)
        val_comb = val_pi + 0.8 * val_wdl + fate_loss_weight * val_fate
        row = {
            "epoch": ep,
            "elapsed_s": round(time.time() - t0, 1),
            "tr_pi": round(tot["pi"], 4),
            "tr_wdl": round(tot["wdl"], 4),
            "tr_fate": round(tot["fate"], 4),
            "val_pi": round(val_pi, 4),
            "val_wdl": round(val_wdl, 4),
            "val_fate": round(val_fate, 4),
            "val_top1": round(val_acc, 4),
        }
        history.append(row)
        print(
            f"[Distill ep {ep:02d}/{epochs}] {row['elapsed_s']:5.1f}s | "
            f"tr(pi={tot['pi']:.3f} wdl={tot['wdl']:.3f} fate={tot['fate']:.3f}) | "
            f"val(pi={val_pi:.3f} wdl={val_wdl:.3f} fate={val_fate:.3f} top1={val_acc*100:.1f}%)",
            flush=True,
        )
        if val_comb < best_val_loss:
            best_val_loss = val_comb
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(
                {
                    "arch": arch,
                    "run_name": "hybrid_attn_se_distilled",
                    "epoch": ep,
                    "model_state_dict": model.state_dict(),
                    "val": row,
                },
                save_path,
            )

    return history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="hybrid_attn_se_med")
    p.add_argument("--npz-path", default="/content/halali-ai/data/gen2_selfplay_200k.npz")
    p.add_argument("--distill-epochs", type=int, default=16)
    p.add_argument("--skip-distill", action="store_true")
    p.add_argument("--init-ckpt", default=None)
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--games-per-iter", type=int, default=128)
    p.add_argument("--parallel-games", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--full-sims", type=int, default=128)
    p.add_argument("--fast-sims", type=int, default=32)
    p.add_argument("--steps-per-iter", type=int, default=220)
    p.add_argument("--lr", type=float, default=1.8e-4)
    p.add_argument("--eval-every", type=int, default=8)
    p.add_argument("--run-name", default="hybrid_attn_se")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    distill_ckpt = args.init_ckpt or f"/content/halali-ai/checkpoints/{args.run_name}_distilled.pt"

    distill_hist = []
    if not args.skip_distill:
        distill_hist = distill_from_selfplay_npz(
            npz_path=args.npz_path,
            arch=args.arch,
            save_path=distill_ckpt,
            device=device,
            epochs=args.distill_epochs,
        )

    # Load reference opponents
    gen2_path = "/content/halali-ai/checkpoints/champion_gen2_best.pt"
    if not os.path.exists(gen2_path):
        gen2_path = "/content/halali-ai/checkpoints/champion_gen2.pt"
    gen2_model = load_frozen(gen2_path, device)
    gen2_p64 = NeuralMCTSAgent("Gen2-Champ-P64", gen2_model, device, mode="puct", num_sims=64)
    gen2_p128 = NeuralMCTSAgent("Gen2-Champ-P128", gen2_model, device, mode="puct", num_sims=128)

    eab2 = ExpectiAlphaBetaAgent(depth=2)
    eab3 = ExpectiAlphaBetaAgent(depth=3)
    eab3_v2 = ExpectiAlphaBetaAgent(depth=3, eval_mode=1)
    eab4 = ExpectiAlphaBetaAgent(depth=4)

    # Evaluate distilled checkpoint before Stage 2B RL (skip if resuming from RL checkpoint)
    distill_eval = {}
    if not args.skip_distill:
        dist_model = load_frozen(distill_ckpt, device)
        d_pol = NeuralMCTSAgent("Hybrid-Dist-Pol", dist_model, device, mode="policy")
        d_p64 = NeuralMCTSAgent("Hybrid-Dist-P64", dist_model, device, mode="puct", num_sims=64)
        sd_pol, _ = play_batched_duplicate_match(d_pol, eab2, paired_boards=20, seed_offset=81001)
        sd_d3, _ = play_batched_duplicate_match(d_p64, eab3, paired_boards=15, seed_offset=81101)
        sd_g2, _ = play_batched_duplicate_match(d_p64, gen2_p64, paired_boards=15, seed_offset=81201)
        distill_eval = {
            "pol_vs_eab2_wr": round(sd_pol.a_win_rate, 4),
            "p64_vs_eab3_wr": round(sd_d3.a_win_rate, 4),
            "p64_vs_gen2_wr": round(sd_g2.a_win_rate, 4),
        }
        print(f"[Stage 2A Distilled Eval] {distill_eval}", flush=True)
        send_ntfy(
            f"Track 2 Stage 2A Distilled Hybrid-Attn-SE ({args.arch}):\n"
            f"- Raw Policy vs EAB-d2: {sd_pol.a_win_rate*100:.1f}%\n"
            f"- PUCT-64 vs EAB-d3: {sd_d3.a_win_rate*100:.1f}%\n"
            f"- PUCT-64 vs Gen-2 Champ: {sd_g2.a_win_rate*100:.1f}%\n"
            f"Starting Stage 2B self-play ({args.iters}x{args.games_per_iter} games)!",
            title="Halali Track 2 Stage 2A Done",
            tags="brain",
        )

    trainer = AlphaZeroTrainer(
        arch=args.arch,
        algorithm="puct",
        device=str(device),
        num_parallel_games=args.parallel_games,
        full_sims=args.full_sims,
        fast_sims=args.fast_sims,
        full_search_prob=0.40,
        c_puct=1.5,
        lr=args.lr,
        eta_min=2.5e-5,
        weight_decay=1e-4,
        batch_size=args.batch_size,
        replay_size=400_000,
        seed=20263,
        init_checkpoint=distill_ckpt,
        temp_drop_ply=12,
        temp_early=0.60,
        temp_late=0.05,
        dirichlet_eps=0.15,
        value_blend=0.25,
        fate_loss_weight=0.25,
        policy_prune_eps=0.015,
    )

    best_score = -1.0
    t_start = time.time()

    def eval_cb(model, it):
        nonlocal best_score
        model.eval()
        out = {}

        pol = NeuralMCTSAgent(f"Hybrid-i{it}-Pol", model, device, mode="policy")
        s_pol, _ = play_batched_duplicate_match(pol, eab2, paired_boards=20, seed_offset=82001)
        out["pol_vs_eab2_wr"] = round(s_pol.a_win_rate, 4)
        out["pol_vs_eab2_diff"] = round(s_pol.a_mean_score_diff, 2)

        p64 = NeuralMCTSAgent(f"Hybrid-i{it}-P64", model, device, mode="puct", num_sims=64)
        s_d3, _ = play_batched_duplicate_match(p64, eab3, paired_boards=15, seed_offset=82101)
        out["p64_vs_eab3_wr"] = round(s_d3.a_win_rate, 4)
        out["p64_vs_eab3_diff"] = round(s_d3.a_mean_score_diff, 2)
        out["p64_vs_eab3_wdl"] = [s_d3.a_wins, s_d3.a_draws, s_d3.a_losses]

        s_g2, _ = play_batched_duplicate_match(p64, gen2_p64, paired_boards=15, seed_offset=82201)
        out["p64_vs_gen2_wr"] = round(s_g2.a_win_rate, 4)
        out["p64_vs_gen2_diff"] = round(s_g2.a_mean_score_diff, 2)
        out["p64_vs_gen2_wdl"] = [s_g2.a_wins, s_g2.a_draws, s_g2.a_losses]

        composite = 0.5 * s_d3.a_win_rate + 0.5 * s_g2.a_win_rate
        if composite > best_score:
            best_score = composite
            torch.save(
                {
                    "arch": args.arch,
                    "algorithm": "puct",
                    "run_name": f"{args.run_name}_best",
                    "iter": it,
                    "model_state_dict": model.state_dict(),
                    "total_games": trainer.total_games,
                    "eval": out,
                },
                f"/content/halali-ai/checkpoints/{args.run_name}_best.pt",
            )
            out["new_best"] = True

        hrs = (time.time() - t_start) / 3600.0
        send_ntfy(
            f"Track 2 Hybrid-Attn-SE iter {it}/{args.iters} ({trainer.total_games} games, {hrs:.1f}h):\n"
            f"- Raw Policy vs EAB-d2: {out['pol_vs_eab2_wr']*100:.1f}% ({out['pol_vs_eab2_diff']:+.1f})\n"
            f"- PUCT-64 vs EAB-d3: {out['p64_vs_eab3_wr']*100:.1f}% ({out['p64_vs_eab3_diff']:+.1f})\n"
            f"- PUCT-64 vs Gen-2 Champ: {out['p64_vs_gen2_wr']*100:.1f}% ({out['p64_vs_gen2_diff']:+.1f})",
            title=f"Halali Track 2 Hybrid (iter {it}/{args.iters})",
            tags="sparkles",
        )
        return out

    res = trainer.train(
        num_iters=args.iters,
        games_per_iter=args.games_per_iter,
        train_steps_per_iter=args.steps_per_iter,
        save_dir="/content/halali-ai/checkpoints",
        run_name=args.run_name,
        eval_callback=eval_cb,
        eval_every=args.eval_every,
        save_every=4,
    )

    best_path = f"/content/halali-ai/checkpoints/{args.run_name}_best.pt"
    eval_model = load_frozen(best_path if os.path.exists(best_path) else res["checkpoint"], device)

    p64 = NeuralMCTSAgent("Hybrid-PUCT64", eval_model, device, mode="puct", num_sims=64)
    p128 = NeuralMCTSAgent("Hybrid-PUCT128", eval_model, device, mode="puct", num_sims=128)
    p256 = NeuralMCTSAgent("Hybrid-PUCT256", eval_model, device, mode="puct", num_sims=256)

    headline = {}
    gauntlet = [
        ("hybrid_p64_vs_gen2_p64", p64, gen2_p64, 25, 83001),
        ("hybrid_p128_vs_gen2_p128", p128, gen2_p128, 25, 83051),
        ("hybrid_p64_vs_eab3", p64, eab3, 25, 83101),
        ("hybrid_p128_vs_eab3", p128, eab3, 25, 83201),
        ("hybrid_p128_vs_eab3_v2", p128, eab3_v2, 20, 83301),
        ("hybrid_p256_vs_eab3", p256, eab3, 20, 83401),
        ("hybrid_p256_vs_eab4", p256, eab4, 15, 83501),
    ]
    print("\n=== Track 2 Hybrid-Attn-SE Final Gauntlet ===", flush=True)
    for k, a, b, pairs, seed in gauntlet:
        t0 = time.time()
        s, _ = play_batched_duplicate_match(a, b, paired_boards=pairs, seed_offset=seed)
        headline[k] = asdict(s)
        print(
            f"[{k:26s}] {s.a_wins:2d}W-{s.a_draws:2d}D-{s.a_losses:2d}L "
            f"WR={s.a_win_rate:.3f} (B={s.a_blue_wins}/{s.a_blue_draws}/{s.a_blue_losses} "
            f"Br={s.a_brown_wins}/{s.a_brown_draws}/{s.a_brown_losses}) "
            f"diff={s.a_mean_score_diff:+6.2f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    out_json = {
        "args": vars(args),
        "distill_history": distill_hist,
        "distill_eval": distill_eval,
        "checkpoint": res["checkpoint"],
        "best_checkpoint": best_path,
        "history": res["history"],
        "headline": headline,
    }
    os.makedirs("experiments", exist_ok=True)
    with open("experiments/track2_hybrid_arch.json", "w") as f:
        json.dump(out_json, f, indent=2)

    send_ntfy(
        f"Track 2 Hybrid-Attn-SE COMPLETE ({trainer.total_games} self-play games)!\n"
        f"- P64 vs Gen-2 Champ: {headline['hybrid_p64_vs_gen2_p64']['a_win_rate']*100:.1f}%\n"
        f"- P128 vs Gen-2 Champ: {headline['hybrid_p128_vs_gen2_p128']['a_win_rate']*100:.1f}%\n"
        f"- P64 vs EAB-d3: {headline['hybrid_p64_vs_eab3']['a_win_rate']*100:.1f}%\n"
        f"- P128 vs EAB-d3: {headline['hybrid_p128_vs_eab3']['a_win_rate']*100:.1f}%\n"
        f"- P128 vs EAB-d3-V2: {headline['hybrid_p128_vs_eab3_v2']['a_win_rate']*100:.1f}%\n"
        f"- P256 vs EAB-d4: {headline['hybrid_p256_vs_eab4']['a_win_rate']*100:.1f}%",
        title="Halali Track 2 Hybrid Complete!",
        tags="trophy",
    )
    print("Saved experiments/track2_hybrid_arch.json", flush=True)


if __name__ == "__main__":
    main()
