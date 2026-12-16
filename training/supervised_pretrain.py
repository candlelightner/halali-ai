"""Supervised behavioral cloning + value/score pretraining from strong classical search teachers.

Generates self-play datasets from C++ Expecti-AlphaBeta / Chance-MCTS teachers and trains
a game-state neural network with 8x D4 symmetry augmentation as a warm-start baseline
for downstream AlphaZero / Gumbel AlphaZero fine-tuning comparisons.
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from halali.constants import ACTION_SPACE_SIZE, OBS_SHAPE, PLAYER_BLUE, PLAYER_BROWN
from halali.engine import transform_obs_policy
from halali.fast_engine import FastHalaliEngine
from models.networks import build_model, count_parameters


def generate_teacher_dataset(
    teacher_agent,
    num_games: int = 800,
    seed: int = 1234,
    epsilon_random: float = 0.05,
) -> Dict[str, np.ndarray]:
    """Play `num_games` teacher-vs-teacher games and collect (obs, mask, action, wdl, score)."""
    rng = np.random.default_rng(seed)
    obs_list: List[np.ndarray] = []
    mask_list: List[np.ndarray] = []
    act_list: List[int] = []
    wdl_list: List[int] = []
    score_list: List[float] = []

    t0 = time.time()
    blue_w = brown_w = draws = 0

    for g in range(num_games):
        env = FastHalaliEngine(seed=int(rng.integers(0, 2**62)))
        teacher_agent.reset()
        ep_obs = []
        ep_mask = []
        ep_act = []
        ep_player = []

        while not env.done:
            belief = env.to_belief_state()
            legal = belief.get_legal_actions()
            if len(legal) == 0:
                break
            teacher_a = int(teacher_agent.select_action(belief, rng))
            ep_obs.append(belief.encode_obs())
            ep_mask.append(belief.get_legal_mask().astype(np.bool_))
            ep_act.append(teacher_a)
            ep_player.append(env.current_player)

            # Small exploratory epsilon only for state diversity (still label with teacher_a!)
            if epsilon_random > 0.0 and rng.random() < epsilon_random:
                play_a = int(rng.choice(legal))
            else:
                play_a = teacher_a
            env.step(play_a)

        w = env.winner if env.done else 0
        if w == 1:
            blue_w += 1
        elif w == -1:
            brown_w += 1
        else:
            draws += 1

        bs = env.scores[PLAYER_BLUE]
        brs = env.scores[PLAYER_BROWN]
        for o, m, a, p in zip(ep_obs, ep_mask, ep_act, ep_player):
            sw = w if p == PLAYER_BLUE else -w
            wdl_cls = 2 if sw > 0 else (0 if sw < 0 else 1)
            sd = (bs - brs) if p == PLAYER_BLUE else (brs - bs)
            obs_list.append(o)
            mask_list.append(m)
            act_list.append(a)
            wdl_list.append(wdl_cls)
            score_list.append(float(sd) / 30.0)

        if (g + 1) % max(1, num_games // 5) == 0 or (g + 1) == num_games:
            dt = time.time() - t0
            print(
                f"[SupData] {g+1}/{num_games} games ({dt:.1f}s) | samples={len(obs_list)} "
                f"| B/Br/D={blue_w}/{brown_w}/{draws}",
                flush=True,
            )

    return {
        "obs": np.stack(obs_list, axis=0),
        "mask": np.stack(mask_list, axis=0),
        "actions": np.array(act_list, dtype=np.int64),
        "wdl": np.array(wdl_list, dtype=np.int64),
        "score": np.array(score_list, dtype=np.float32),
    }


def train_supervised(
    dataset: Dict[str, np.ndarray],
    arch: str = "se_resnet_small",
    save_dir: str = "checkpoints",
    run_name: str = "sup_se_resnet",
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    device: str = "cuda",
    seed: int = 42,
) -> Dict:
    """Train a game-state neural network via supervised distillation + 8x D4 symmetry."""
    os.makedirs(save_dir, exist_ok=True)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    model = build_model(arch).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

    n = len(dataset["actions"])
    # 90/10 train/val split
    perm_all = rng.permutation(n)
    n_val = max(256, n // 10)
    val_idx = perm_all[:n_val]
    tr_idx = perm_all[n_val:]

    print(
        f"[SupTrain:{run_name}] arch={arch} params={count_parameters(model):,} "
        f"train={len(tr_idx)} val={len(val_idx)} epochs={epochs}",
        flush=True,
    )

    history = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(tr_idx)
        tr_pi = tr_wdl = tr_sc = tr_acc = 0.0
        nb = 0

        for start in range(0, len(tr_idx), batch_size):
            b_idx = tr_idx[start : start + batch_size]
            bs = len(b_idx)
            obs_b = np.empty((bs, *OBS_SHAPE), dtype=np.float32)
            mask_b = np.empty((bs, ACTION_SPACE_SIZE), dtype=np.bool_)
            act_b = np.empty(bs, dtype=np.int64)

            for i, gi in enumerate(b_idx):
                sym = int(rng.integers(0, 8))
                o = dataset["obs"][gi]
                m = dataset["mask"][gi]
                a = int(dataset["actions"][gi])
                if sym == 0:
                    obs_b[i] = o
                    mask_b[i] = m
                    act_b[i] = a
                else:
                    one_hot = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
                    one_hot[a] = 1.0
                    t_o, t_p = transform_obs_policy(o, one_hot, sym)
                    _, t_m = transform_obs_policy(o, m.astype(np.float32), sym)
                    obs_b[i] = t_o
                    mask_b[i] = t_m > 0.5
                    act_b[i] = int(np.argmax(t_p))

            x = torch.from_numpy(obs_b).to(dev, non_blocking=True)
            mk = torch.from_numpy(mask_b).to(dev, non_blocking=True)
            y_act = torch.from_numpy(act_b).to(dev, non_blocking=True)
            y_wdl = torch.from_numpy(dataset["wdl"][b_idx]).to(dev, non_blocking=True)
            y_sc = torch.from_numpy(dataset["score"][b_idx]).to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, enabled=(dev.type == "cuda")):
                out = model(x)
                logits = out["policy_logits"].float().masked_fill(~mk, -1e9)
                pi_loss = F.cross_entropy(logits, y_act)
                wdl_loss = F.cross_entropy(out["wdl_logits"].float(), y_wdl)
                sc_loss = F.smooth_l1_loss(out["score_diff"].float(), y_sc)
                loss = pi_loss + 1.0 * wdl_loss + 0.5 * sc_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                acc = (logits.argmax(dim=-1) == y_act).float().mean().item()
            tr_pi += float(pi_loss.item())
            tr_wdl += float(wdl_loss.item())
            tr_sc += float(sc_loss.item())
            tr_acc += acc
            nb += 1

        scheduler.step()

        # Validation pass
        model.eval()
        val_pi = val_wdl = val_acc = 0.0
        vnb = 0
        with torch.no_grad():
            for start in range(0, len(val_idx), batch_size):
                b_idx = val_idx[start : start + batch_size]
                x = torch.from_numpy(dataset["obs"][b_idx]).to(dev)
                mk = torch.from_numpy(dataset["mask"][b_idx]).to(dev)
                y_act = torch.from_numpy(dataset["actions"][b_idx]).to(dev)
                y_wdl = torch.from_numpy(dataset["wdl"][b_idx]).to(dev)
                with torch.amp.autocast(device_type=dev.type, enabled=(dev.type == "cuda")):
                    out = model(x)
                    logits = out["policy_logits"].float().masked_fill(~mk, -1e9)
                    val_pi += float(F.cross_entropy(logits, y_act).item())
                    val_wdl += float(F.cross_entropy(out["wdl_logits"].float(), y_wdl).item())
                    val_acc += float((logits.argmax(dim=-1) == y_act).float().mean().item())
                vnb += 1

        row = {
            "epoch": ep,
            "elapsed_s": round(time.time() - t0, 1),
            "tr_pi": round(tr_pi / max(1, nb), 4),
            "tr_wdl": round(tr_wdl / max(1, nb), 4),
            "tr_sc": round(tr_sc / max(1, nb), 4),
            "tr_acc": round(tr_acc / max(1, nb), 4),
            "val_pi": round(val_pi / max(1, vnb), 4),
            "val_wdl": round(val_wdl / max(1, vnb), 4),
            "val_acc": round(val_acc / max(1, vnb), 4),
        }
        history.append(row)
        print(
            f"[Sup {ep:02d}/{epochs}] {row['elapsed_s']:5.1f}s | "
            f"tr_pi={row['tr_pi']:.3f} tr_acc={row['tr_acc']:.3f} | "
            f"val_pi={row['val_pi']:.3f} val_wdl={row['val_wdl']:.3f} val_acc={row['val_acc']:.3f}",
            flush=True,
        )

    ckpt_path = os.path.join(save_dir, f"{run_name}.pt")
    torch.save(
        {
            "arch": arch,
            "algorithm": "supervised",
            "run_name": run_name,
            "model_state_dict": model.state_dict(),
            "num_samples": n,
            "history": history,
        },
        ckpt_path,
    )
    print(f"[SupTrain:{run_name}] Saved to {ckpt_path}", flush=True)
    return {"checkpoint": ckpt_path, "history": history}
