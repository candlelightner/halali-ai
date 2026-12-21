"""Fine-tune Track 6 on paired decisions and empirical outcomes of their child states."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from halali.engine import transform_action_batch, transform_obs_batch, transform_policy_batch
from models.networks import build_model
from scripts.collect_track12 import save, PARENT
from scripts.label_track13 import benefits, heldout, read_sources
from scripts.paired_track12 import digest
from scripts.track12_states import unpack, determinize


def extract(ids, rows, states, labels):
    """Recreate public children of each move, never passing a private deal to the model."""
    cfg = labels["config"]
    outcomes = {(r["id"], r["draw"]): r for r in labels["records"]}
    root, actions, children, targets, margins = [], [], [], [], []
    for i in ids:
        env = states[i]
        pair = [rows[i][k]["action"] for k in ("base", "deep")]
        assert pair[0] != pair[1] and all(a in env.legal_actions() for a in pair)
        root.append(env.encode_obs())
        actions.append(pair)
        for d in range(cfg["draws"]):
            full = determinize(env, np.random.default_rng([cfg["seed"], i, d]))
            for k, branch in enumerate(("base", "deep")):
                world = full.clone()
                done = world.step(pair[k])
                outcome, margin, plies = outcomes[i, d][branch]
                assert done == (plies == 1)
                # Positions drawn here have multiple hidden tiles. Terminal children
                # (if any) have no value loss, but still contribute to the root preference.
                public = world.to_belief_state()
                assert done or public.current_player != env.current_player
                children.append(public.encode_obs())
                targets.append(1 - outcome)
                margins.append(-margin / 30)
    n = len(ids)
    t = np.asarray(targets).reshape(n, -1, 2)
    delta = (t[:, :, 0] - t[:, :, 1]).mean(axis=1) / 2
    measured = benefits(labels["records"])
    np.testing.assert_allclose(delta, [measured[i] for i in ids])
    valid = np.array([outcomes[i, d][b][2] > 1 for i in ids for d in range(cfg["draws"])
                      for b in ("base", "deep")]).reshape(n, -1)
    return dict(root=np.stack(root), pair=np.asarray(actions), delta=delta.astype(np.float32),
                child=np.stack(children).reshape(n, -1, *root[0].shape), valid=valid,
                wdl=t.reshape(n, -1), score=np.asarray(margins, dtype=np.float32).reshape(n, -1))


def gpu(array):
    return torch.as_tensor(array, device="cuda")


def batches(data, anchor, epochs, batch, seed):
    # Shuffle matched phase/side slots identically. One pair of child states per
    # layout, sampled in blocks of four. Cycle through all available layouts.
    rng = np.random.default_rng(seed)
    n, draws = len(data["root"]), data["child"].shape[1] // 2
    anchor_obs, anchor_mask = anchor
    for epoch in range(epochs):
        order = rng.permutation(n)
        for offset in range(0, n, batch):
            ix = order[offset:offset+batch]
            size = len(ix)
            sym = rng.integers(8, size=size)
            pair = np.stack([transform_action_batch(a, sym) for a in data["pair"][ix].T], axis=1)
            copies = min(4, draws)
            slots = (np.arange(copies) + epoch * copies) % draws
            child = np.column_stack((slots * 2, slots * 2 + 1)).reshape(-1)
            idx = (np.repeat(ix, len(child)), np.tile(child, size))
            anchors = rng.integers(len(anchor_obs), size=8*size)
            asym = rng.integers(8, size=len(anchors))
            yield dict(root=gpu(transform_obs_batch(data["root"][ix], sym)), pair=gpu(pair),
                       delta=gpu(data["delta"][ix]), valid=gpu(data["valid"][idx]),
                       child=gpu(transform_obs_batch(data["child"][idx], np.repeat(sym, len(child)))),
                       wdl=gpu(data["wdl"][idx]), score=gpu(data["score"][idx]),
                       anchor=gpu(transform_obs_batch(anchor_obs[anchors], asym)),
                       mask=gpu(transform_policy_batch(anchor_mask[anchors], asym)))


def keep_close(student, reference):
    return F.kl_div(student.log_softmax(1), reference.softmax(1), reduction="none").sum(1).mean()


def objective(model, parent, b):
    # Fixed BN running statistics protect the pretrained model on small batches.
    n = len(b["root"])
    j = n + len(b["child"])
    with torch.no_grad():
        teacher = parent(b["anchor"])
    out = model(torch.cat([b["root"], b["child"], b["anchor"]]))
    pair_logits = out["policy_logits"][:n].float().gather(1, b["pair"])
    delta = b["delta"]
    # A tie gives no directional gradient. Never automatically prefer P512.
    target = torch.sigmoid(6 * delta)
    preference = F.binary_cross_entropy_with_logits(
        pair_logits[:, 1] - pair_logits[:, 0], target, reduction="none")
    preference = (preference * (4 * delta.abs()).clamp(max=1)).mean()
    wdl = F.cross_entropy(out["wdl_logits"][n:j].float(), b["wdl"], reduction="none")
    score = F.smooth_l1_loss(out["score_diff"][n:j].float(), b["score"], reduction="none")
    value = ((wdl + .4*score) * b["valid"]).sum() / b["valid"].sum().clamp_min(1)
    anchor = keep_close(out["policy_logits"][j:].float().masked_fill(~b["mask"], -1e9),
                        teacher["policy_logits"].float().masked_fill(~b["mask"], -1e9))
    anchor = anchor + keep_close(out["wdl_logits"][j:].float(), teacher["wdl_logits"].float())
    anchor = anchor + .4 * F.smooth_l1_loss(out["score_diff"][j:].float(), teacher["score_diff"].float())
    anchor = anchor + .25 * keep_close(out["fate_logits"][j:].float(), teacher["fate_logits"].float())
    loss = .65 * preference + value + 2 * anchor
    return loss, torch.stack((preference, value, anchor)).detach()


def train(arm, ids, states, rows, labels, anchor, parent, arch, cfg, dest):
    data = extract(ids, rows, states, labels)
    net = copy.deepcopy(parent).requires_grad_(True).eval()
    steps = cfg["epochs"] * ((len(ids)+cfg["batch"]-1)//cfg["batch"])
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=2e-6)
    stats = []
    start = time.monotonic()
    for b in batches(data, anchor, cfg["epochs"], cfg["batch"], cfg["seed"]):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, terms = objective(net, parent, b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.5, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        stats.append(terms)
    assert len(stats) == steps
    history = torch.stack(stats).reshape(cfg["epochs"], -1, 3).mean(1).cpu().tolist()
    assert np.isfinite(history).all()
    # Check that all major branches actually received updates, including shared features.
    moved = {}
    for branch in ("stem", "attn_blocks", "heads.policy_head", "heads.wdl_out",
                   "heads.score_out", "fate_head"):
        m, p = net.get_submodule(branch), parent.get_submodule(branch)
        moved[branch] = float(sum((a.detach()-b).square().sum() for a,b in
                                  zip(m.parameters(), p.parameters())).sqrt())
    assert all(v > 0 for v in moved.values())
    path = dest / f"track13_{arm}.pt"
    tmp = path.with_suffix(".tmp")
    torch.save(dict(arch=arch, model_state_dict=net.state_dict()), tmp)
    saved = torch.load(tmp, weights_only=False, map_location="cpu")
    check = build_model(arch)
    check.load_state_dict(saved["model_state_dict"])
    check.cuda().eval()
    with torch.inference_mode():
        pred = check(b["root"])
        for k, v in net(b["root"]).items():
            torch.testing.assert_close(pred[k], v)
            assert v.isfinite().all()
    tmp.replace(path)
    print("Verified", arm, steps, "steps", round(time.monotonic()-start, 1), "s")
    return dict(steps=steps, hash=digest(path), size=path.stat().st_size,
                parameter_change=moved, losses=history)


def main(smoke):
    samples, rows, fingerprint = read_sources()
    folder = ROOT / ("logs" if smoke else "experiments")
    dest = ROOT / ("logs" if smoke else "checkpoints")
    labels = json.loads((folder / "track13_labels.json").read_text())
    screen = json.loads((folder / "track13_screen.json").read_text())
    inputs = labels["config"]
    arms = ("target", "control")
    assert labels["complete"] and screen["complete"] and inputs["source"] == fingerprint
    assert inputs["screen"] == digest(folder / "track13_screen.json")
    assert inputs["smoke"] == smoke and inputs["seed"] != screen["config"]["seed"]
    assert len(labels["records"]) == len(labels["ids"])*inputs["draws"]
    states = [unpack(s["state"]) for s in samples]
    excluded = heldout()
    used = set(labels["ids"])
    assert not any(samples[i]["state"] in excluded for i in used)
    anchor_ids = [i for i in range(len(samples)) if i not in used and samples[i]["state"] not in excluded]
    anchor = (np.stack([states[i].encode_obs() for i in anchor_ids]),
              np.stack([states[i].get_legal_mask() for i in anchor_ids]))
    cfg = dict(seed=13_450_001, epochs=2 if smoke else 16, batch=4 if smoke else 16, lr=1e-5,
               parent=digest(PARENT), inputs=digest(folder / "track13_labels.json"),
               anchor_positions=len(anchor_ids), checkpoint_smoke=smoke,
               loss_order=["paired preference", "child outcome and score", "parent preservation"])
    torch.manual_seed(cfg["seed"])
    ckpt = torch.load(PARENT, weights_only=False, map_location="cpu")
    parent = build_model(ckpt["arch"])
    parent.load_state_dict(ckpt["model_state_dict"])
    parent.cuda().requires_grad_(False).eval()
    output = dict(config=cfg, arms={}, overlap=len(set(inputs["target"]) & set(inputs["control"])))
    discovery, fresh = benefits(screen["records"]), benefits(labels["records"])
    for arm in arms:
        ids = inputs[arm]
        assert len(set(ids)) == len(ids) == inputs["per_group"] * 4
        stats = train(arm, ids, states, rows, labels, anchor, parent, ckpt["arch"], cfg, dest)
        stats.update(positions=len(ids),
                     screen_abs_gain=float(np.mean([abs(discovery[i]) for i in ids])),
                     fresh_abs_gain=float(np.mean([abs(fresh[i]) for i in ids])),
                     aligned_gain=float(np.mean([fresh[i]*np.sign(discovery[i]) for i in ids])),
                     deeper_better=sum(fresh[i] > 0 for i in ids),
                     shallower_better=sum(fresh[i] < 0 for i in ids))
        output["arms"][arm] = stats
    save(folder / "track13_training.json", output)
    print("Saved training results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args().smoke)
