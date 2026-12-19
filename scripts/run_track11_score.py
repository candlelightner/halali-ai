"""Track 11. Matched fine-tunes of Track 6 on completed Track 10 games."""
import argparse
import io
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from halali.engine import transform_obs_batch, transform_policy_batch
from models.networks import build_model, MAX_MARGIN, MARGIN_BINS, DistributionSearch
from scripts.run_track8_matched import atomic_write, digest, PARENT
from training.az_trainer import transform_grid_batch

SOURCE = "checkpoints/track8_extended_resume.pt"
SEED = 11023


def replay():
    state = torch.load(ROOT / SOURCE, map_location="cpu", weights_only=False)
    assert state["iter"] == 12 and state["config"]["ply_cap"] is None
    with np.load(io.BytesIO(state["replay_npz"]), allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    assert {len(a) for a in data.values()} == {450000}
    raw = data["score_diff"] * 30
    np.testing.assert_allclose(raw, np.rint(raw), atol=1e-5)
    assert np.abs(raw).max() <= MAX_MARGIN
    data["bin"] = np.rint(raw).astype(np.int64) + MAX_MARGIN
    return data


def sample(data, rng, n):
    ix = rng.integers(len(data["bin"]), size=n)
    syms = rng.integers(8, size=n)
    batch = dict(obs=transform_obs_batch(data["obs"][ix], syms).astype(np.float32),
                 mask=transform_policy_batch(data["legal_mask"][ix], syms),
                 policy=transform_policy_batch(data["policy"][ix], syms).astype(np.float32),
                 fate=transform_grid_batch(data["fate_grid"][ix], syms).astype(np.int64),
                 wdl=data["wdl_cls"][ix], score=data["score_diff"][ix].astype(np.float32),
                 root=data["root_val"][ix].astype(np.float32), train=data["train_policy"][ix],
                 target=data["bin"][ix])
    return {k: torch.from_numpy(v).cuda(non_blocking=True) for k, v in batch.items()}


def objective(out, b):
    # Same policy pruning, draw contempt, blended root target and weights as Track 10.
    mask = b["mask"]
    logp = out["policy_logits"].float().masked_fill(~mask, -1e9).log_softmax(-1)
    pi = -(b["policy"] * logp.masked_fill(~mask, 0.)).sum(-1)
    pi = (pi * b["train"]).sum() / b["train"].sum().clamp_min(1)
    wdl = (b["wdl"][:, None] == torch.arange(3, device="cuda")).float()
    wdl = wdl + wdl[:, 1:2] * (torch.arange(3, device="cuda") == 0).float() * .25
    wdl[:, 1] *= .75
    outcome = F.cross_entropy(out["wdl_logits"].float(), wdl)
    value = out["wdl_logits"].float().softmax(-1)
    blend = F.smooth_l1_loss(value[:, 2] - value[:, 0], .75*(wdl[:, 2]-wdl[:, 0]) + .25*b["root"])
    score = F.smooth_l1_loss(out["score_diff"].float(), b["score"])
    fate = F.cross_entropy(out["fate_logits"].float(), b["fate"])
    loss = pi + .8*outcome + .6*blend + .5*score + .25*fate
    stats = dict(pi=pi, wdl=outcome, blend=blend, score=score, fate=fate)
    if "margin_logits" in out:
        logits = out["margin_logits"].float()
        nll = F.cross_entropy(logits, b["target"])
        cdf = logits.softmax(-1).cumsum(-1)
        actual = torch.arange(MARGIN_BINS, device=logits.device) >= b["target"][:, None]
        crps = (cdf - actual.float()).square().sum(-1).mean()
        loss = loss + .25*(nll + crps/30)
        stats.update(nll=nll, crps=crps)
    return loss, {k: v.detach() for k, v in stats.items()}


def initialize(parent, hist, arm, steps):
    arch = parent["arch"]
    if arm == "distribution":
        arch += "_distribution"
    model = build_model(arch)
    params = parent["model_state_dict"].copy()
    if arm == "distribution":
        model.heads.margin_head[-1].bias.data.copy_(hist.log())
        params.update({k: v for k, v in model.state_dict().items() if k.startswith("heads.margin_head.")})
    model.load_state_dict(params, strict=True)
    model.cuda().train()
    groups = [dict(params=[v for k, v in model.named_parameters() if not k.startswith("heads.margin_head.")], lr=4e-5)]
    if arm == "distribution":
        groups.append(dict(params=model.heads.margin_head.parameters(), lr=.0015))
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-5)
    return arch, model, optimizer, scheduler, torch.amp.GradScaler("cuda", init_scale=1024)


@torch.no_grad()
def verify(path, obs, model):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    copy = build_model(saved["arch"])
    copy.load_state_dict(saved["model_state_dict"])
    copy.cuda().eval()
    pred = copy(obs)
    for k, v in model.eval()(obs).items():
        torch.testing.assert_close(pred[k], v)
        assert v.isfinite().all()
    if "margin_logits" in pred:
        probs = pred["margin_logits"].softmax(-1)
        torch.testing.assert_close(probs.sum(-1), torch.ones_like(pred["score_diff"]))
        util = (probs * (torch.arange(-MAX_MARGIN, MAX_MARGIN+1, device="cuda") / 30).tanh()).sum(-1)
        wrapped = DistributionSearch(copy)(obs)
        torch.testing.assert_close(wrapped["score_diff"].tanh(), util)
        torch.testing.assert_close(wrapped["wdl_logits"], pred["wdl_logits"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    steps, n = (3, 32) if args.smoke else (2000, 512)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    print("Reading completed games on", torch.cuda.get_device_name())
    data = replay()
    hist = torch.tensor(np.bincount(data["bin"], minlength=MARGIN_BINS) + .5, dtype=torch.float32)
    parent = torch.load(ROOT / PARENT, map_location="cpu", weights_only=False)
    arms = {arm: initialize(parent, hist / hist.sum(), arm, steps) for arm in ("control", "distribution")}
    summary = dict(steps=steps, batch_size=n, seed=SEED, n_positions=len(data["bin"]),
                   inputs={k: digest(ROOT / k) for k in (PARENT, SOURCE)},
                   gpu=torch.cuda.get_device_name(), history=[], checkpoints={})
    print(f"Loaded {len(data['bin'])} samples, starting {steps} paired steps")
    start = time.monotonic()
    totals = {}
    count = 0
    for step in range(1, steps+1):
        batch = sample(data, rng, n)
        count += 1
        for arm, (_, model, optimizer, scheduler, scaler) in arms.items():
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                out = model(batch["obs"])
            loss, stats = objective(out, batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            for name, value in stats.items():
                key = arm + "_" + name
                totals[key] = totals.get(key, 0.) + value
        if step == 1 or step % 100 == 0 or step == steps:
            row = {k: round(float(v) / count, 6) for k, v in totals.items()}
            row.update(step=step, seconds=round(time.monotonic() - start, 1))
            summary["history"].append(row)
            print(json.dumps(row, allow_nan=False))
            totals, count = {}, 0
    for arm, (arch, model, _, _, scaler) in arms.items():
        path = ROOT / ("logs" if args.smoke else "checkpoints") / f"track11_{arm}.pt"
        atomic_write(path, lambda f: torch.save(dict(arch=arch, model_state_dict=model.state_dict()), f))
        verify(path, batch["obs"][:16], model)
        summary["checkpoints"][arm] = dict(arch=arch, sha256=digest(path), size=path.stat().st_size,
                                           params=sum(p.numel() for p in model.parameters()),
                                           final_scale=scaler.get_scale())
    path = ROOT / ("logs" if args.smoke else "experiments") / "track11_training.json"
    atomic_write(path, lambda f: f.write(json.dumps(summary, indent=2, allow_nan=False).encode()))
    print("Verified both checkpoints and search utility", summary["checkpoints"])


if __name__ == "__main__":
    main()
