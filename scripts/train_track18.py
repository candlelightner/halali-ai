"""Track 18 matched end-to-end retraining, with fixed updates and untouched test games."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from agents.neural_mcts import _combined_value
from halali.engine import SYM_ACT_MAP, SYM_OBS_MAP, transform_obs_batch
from models.flip_forecast import PublicInput
from scripts.collect_track17 import PARENT
from scripts.eval_track8_matched import load_model
from scripts.reanalyse_track18 import fingerprint
from scripts.run_track9_distill import atomic, digest, restore_state

TRACK6 = ROOT / "checkpoints/hybrid_large_a100_best.pt"
ARMS = ("base", "surprise", "td", "reset", "carry", "refresh", "counts", "odds")
PAIRS = (("base", "parent"), ("surprise", "base"), ("td", "base"),
         ("carry", "reset"), ("refresh", "base"), ("odds", "counts"))
DEVICE = torch.device("cuda")


def save(path, result):
    atomic(path, lambda f: f.write(json.dumps(result, indent=2, allow_nan=False).encode()))


def read(path, fresh, smoke, expected_parent=None):
    with np.load(path, allow_pickle=False) as src:
        cfg = json.loads(src["config"].item())
        if cfg["smoke"] != smoke or cfg["parent"] != (expected_parent or digest(PARENT)) or cfg["add_noise"]:
            raise ValueError("Unexpected search configuration")
        if fresh:
            states = [restore_state(row) for row in src["states"]]
            obs = np.stack([s.encode_obs() for s in states])
            mask = np.stack([s.get_legal_mask() for s in states])
            ids, td = src["ids"], src["td"]
            sign = np.where(obs[:, 17, 0, 0] > 0, 1, -1)
            np.testing.assert_array_equal(sign, [1 - 2*s.current_player for s in states])
            result = (src["winner"][ids] * sign + 1).astype(np.int64)
            margin = (src["margin"][ids] * sign / 30).astype(np.float32)
        else:
            obs, mask = src["obs"].astype(np.float32), src["mask"]
            result, margin = src["result"], src["margin"]
            ids, td = np.full(len(obs), -1), np.zeros(len(obs), np.float32)
        policy = src["counts"].astype(np.float32) / cfg["teacher_sims"]
        root = (policy * src["targets"].astype(np.float32)).sum(1)
    if (policy[~mask].any() or not np.allclose(policy.sum(1), 1.) or
            not np.isin(result, [0, 1, 2]).all() or not np.all(np.abs(root) <= 1)):
        raise ValueError("Invalid training labels")
    end = (.92 * (result - 1) + .08 * np.tanh(margin)).astype(np.float32)
    return cfg, ids, dict(obs=obs, mask=mask, pi=policy, result=result, margin=margin,
                          td=td, root=root, blend=.75*end + .25*root)


def prepare(fresh, archive, rep, smoke):
    cfg, ids, data = read(fresh, True, smoke)
    if cfg["replicate"] != rep or cfg["seed"] != 18_400_001 + 10_000*rep:
        raise ValueError("Unexpected replica or game seed")
    hold = cfg["holdout"]
    test = np.flatnonzero(ids < hold)
    tune = np.flatnonzero((ids >= hold) & (ids < 2*hold))
    # Exclude all orientations of validation inputs, even from historical replay.
    exclude = set()
    for chunk in np.array_split(data["obs"][ids < 2*hold].astype(np.float16), 10):
        if len(chunk):
            for sym in range(8):
                exclude.update(map(fingerprint, transform_obs_batch(chunk, np.full(len(chunk), sym))))
    valid = np.array([fingerprint(row) not in exclude for row in data["obs"].astype(np.float16)])
    split = (cfg["games"] + 2*hold)//2
    first = np.flatnonzero(valid & (ids >= 2*hold) & (ids < split))
    second = np.flatnonzero(valid & (ids >= split))
    train = np.r_[first, second]
    # Allocate disjoint subsets across replicas. Match number of replaced rows exactly.
    ix = np.arange(rep, len(archive["obs"]), 3)
    ix = np.array([i for i in ix if fingerprint(archive["obs"][i].astype(np.float16)) not in exclude])
    n = min(len(first), len(ix))
    if (not smoke and n < .75*len(first)) or not n or not len(second):
        raise ValueError("Insufficient replay coverage")
    replace = np.random.default_rng(cfg["seed"]).choice(len(first), n, replace=False)
    mixed = train.copy()
    mixed[replace] = len(ids) + np.arange(n)
    pools = dict(train=train, first=first, second=second, mixed=mixed, tune=tune, test=test)
    tensors = {k: torch.from_numpy(np.concatenate([v, archive[k][ix[:n]]])).cuda()
               for k, v in data.items()}
    stats = dict(seed=cfg["seed"], split_game=split, refreshed=n,
                 held_out_overlap_removed=int(((ids >= 2*hold) & ~valid).sum()),
                 sizes={k: len(v) for k, v in pools.items()})
    return tensors, pools, ids, stats


@torch.no_grad()
def surprise(data, train, ids, net):
    # Frozen clean prior. Each retained game's mean multiplier stays exactly one.
    parts = []
    for rows in np.array_split(train, (len(train)+255)//256):
        out = net(data["obs"][rows])
        logp = out["policy_logits"].float().masked_fill(~data["mask"][rows], -1e9).log_softmax(1)
        parts.append(F.kl_div(logp, data["pi"][rows], reduction="none").sum(1).clamp_min(0))
    kl = torch.cat(parts).cpu().numpy().astype(np.float64)
    group = ids[train]
    mean = np.bincount(group, weights=kl)[group] / np.bincount(group)[group]
    weight = .5 + .5*np.divide(kl, mean, out=np.ones_like(kl), where=mean > 1e-8)
    np.testing.assert_allclose(np.bincount(group, weights=weight), np.bincount(group), atol=1e-5)
    data["weight"] = torch.ones_like(data["root"])
    data["weight"][train] = torch.as_tensor(weight, device=DEVICE, dtype=torch.float32)
    return dict(mean_kl=float(kl.mean()), max_weight=float(weight.max()),
                ess_fraction=float(weight.mean()**2 / np.mean(weight**2)))


def predict(net, obs, mask):
    out = net(obs)
    lp = out["policy_logits"].float().masked_fill(~mask, -1e9).log_softmax(1)
    return lp, out["wdl_logits"].float(), out["score_diff"].float()


@torch.no_grad()
def evaluate(net, data, indices):
    net.eval()
    rows = []
    for ix in np.array_split(indices, (len(indices)+255)//256):
        lp, wdl, margin = predict(net, data["obs"][ix], data["mask"][ix])
        pi, result = data["pi"][ix], data["result"][ix]
        choice = lp.argmax(1, keepdim=True)
        rows.append(dict(policy_ce=-(lp*pi).sum(1),
                         agreement=(pi.gather(1, choice)[:, 0] == pi.amax(1)).float(),
                         brier=(wdl.softmax(1)-F.one_hot(result, 3)).square().sum(1),
                         outcome_ce=F.cross_entropy(wdl, result, reduction="none"),
                         margin_mae_points=(margin-data["margin"][ix]).abs()*30,
                         root_mse=(_combined_value(wdl, margin)-data["root"][ix]).square()))
    return {k: float(torch.cat([row[k] for row in rows]).mean()) for k in rows[0]}


def schedule(arm, pools, cfg, seed):
    # Independent RNGs ensure exactly matched transformations, even when pool sizes change.
    order, aug = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    steps, bs = cfg["steps"], cfg["batch"]
    names = {"carry": ("first", "train"), "reset": ("first", "second"),
             "refresh": ("mixed", "mixed")}.get(arm, ("train", "train"))
    blocks = []
    n = steps//2 * bs
    for name in names:
        pool = pools[name]
        blocks.append(np.concatenate([order.permutation(pool) for _ in range((n+len(pool)-1)//len(pool))])[:n])
    return (torch.as_tensor(np.concatenate(blocks).reshape(steps, bs), device=DEVICE),
            torch.as_tensor(aug.integers(8, size=(steps, bs)), device=DEVICE))


def loss(net, arm, data, ix, sym, obs_map, action_map):
    obs = data["obs"][ix]
    obs = obs.flatten(1).gather(1, obs_map[sym]).view_as(obs)
    actions = action_map[sym]
    mask = data["mask"][ix].gather(1, actions)
    pi = data["pi"][ix].gather(1, actions)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lp, wdl, margin = predict(net, obs, mask)
    policy = -(pi*lp).sum(1)
    if arm == "surprise":
        policy = policy * data["weight"][ix]
    outcome = F.one_hot(data["result"][ix], 3).float()
    # Retain incumbent draw penalty for WDL only. TD requires antisymmetric utilities.
    penalty = .25 * outcome[:, 1].clone()
    outcome[:, 0] += penalty
    outcome[:, 1] -= penalty
    target = data["td" if arm == "td" else "blend"][ix]
    return (policy.mean() + .8*F.cross_entropy(wdl, outcome)
            + .6*F.smooth_l1_loss(_combined_value(wdl, margin), target)
            + .5*F.smooth_l1_loss(margin, data["margin"][ix]))


def fit(arm, rep, cfg, data, pools, path, early=None):
    start = time.monotonic()
    seed = cfg["seed"] + rep
    torch.manual_seed(seed)
    mode = {"counts": "counts", "odds": "probabilities"}.get(arm)
    net = load_model(TRACK6 if mode else PARENT, DEVICE)
    arch = "hybrid_attn_se_large_" + (mode or "probabilities")
    probe = data["obs"][pools["tune"][:12]]
    if mode:
        with torch.no_grad(), torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            before = net(probe)
            net.stem[0] = PublicInput(net.stem[0].cpu(), mode).cuda()
            for k, v in net(probe).items():
                torch.testing.assert_close(v, before[k], atol=2e-4, rtol=2e-4)
    net.requires_grad_(True)
    obs_map = torch.as_tensor(SYM_OBS_MAP, device=DEVICE, dtype=torch.long)
    action_map = torch.as_tensor(SYM_ACT_MAP, device=DEVICE, dtype=torch.long)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=1e-4, fused=True)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["steps"], eta_min=5e-6)
    indices, transforms = schedule(arm, pools, cfg, seed)
    history = []
    for step, (ix, sym) in enumerate(zip(indices, transforms), 1):
        net.train()
        opt.zero_grad(set_to_none=True)
        loss(net, arm, data, ix, sym, obs_map, action_map).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        lr.step()
        if early is not None and step == early[0]:
            atomic(early[1], lambda f: torch.save(dict(arch=arch, model_state_dict=net.state_dict(),
                                                       rep=rep, arm=arm, seed=seed, step=step, config=cfg), f))
        if step % (cfg["steps"]//4) == 0:
            metrics = evaluate(net, data, pools["tune"])
            history.append(dict(step=step, **metrics))
            print(rep, arm, step, round(metrics["policy_ce"], 5), round(metrics["brier"], 5), flush=True)
    test = evaluate(net, data, pools["test"])
    atomic(path, lambda f: torch.save(dict(arch=arch, model_state_dict=net.state_dict(),
                                          rep=rep, arm=arm, seed=seed, config=cfg), f))
    restored = load_model(path, DEVICE)
    with torch.no_grad():
        for k, v in restored(probe).items():
            torch.testing.assert_close(v, net(probe)[k])
    return dict(arm=arm, rep=rep, seed=seed, history=history, test=test,
                parameters=sum(p.numel() for p in net.parameters()), sha256=digest(path),
                seconds=round(time.monotonic()-start, 3))


def run(smoke, arena=False):
    inputs = ROOT / ("logs" if smoke else "data")
    dest = ROOT / ("logs" if smoke else "checkpoints")
    reports = ROOT / ("logs" if smoke else "experiments")
    path = reports / "track18_training.json"
    report = None
    if path.exists() and (arena or not smoke):
        report = json.loads(path.read_text())
        if report["config"]["smoke"] != smoke or report["config"]["inputs"][PARENT.name] != digest(PARENT):
            raise ValueError("Unexpected parent checkpoint or mode")
    if arena and report is None:
        raise ValueError("Missing training report")
    roster = {"parent": PARENT}
    for rep in range(3):
        for arm in ARMS:
            name = f"{arm}_{rep}"
            roster[name] = dest / f"track18_{name}.pt"
            if report and name in report["fits"] and digest(roster[name]) != report["fits"][name]["sha256"]:
                raise ValueError("Missing or modified fit " + name)
    if arena:
        from scripts.arena_track18 import play
        if not report["complete"] or len(report["fits"]) != len(ARMS)*3:
            raise ValueError("Missing trained models")
        specs = [dict(a=f"{a}_{rep}", b="parent" if b == "parent" else f"{b}_{rep}",
                      seed=(18_700_001 if smoke else 18_800_001) + 10_000*rep, pairs=2 if smoke else 128,
                      sims=4 if smoke else 64, group=a+"_vs_"+b, replicate=rep)
                 for rep in range(3) for a, b in PAIRS]
        return play(reports / "track18_direct.json", roster, specs, smoke)
    files = [inputs / f"track18_fresh_{i}.npz" for i in range(3)]
    archive = inputs / "track18_reanalysis.npz"
    cfg = dict(version=1, smoke=smoke, seed=18_600_001, steps=8 if smoke else 512,
               batch=8 if smoke else 256, lr=4e-5, arms=list(ARMS),
               inputs={p.name: digest(p) for p in [PARENT, TRACK6, *files, archive]},
               selection="Fixed final update. Tuning metrics every quarter, frozen test games.",
               value="Huber on .75 final + .25 root utility vs TD(.7). WDL draw penalty .25 for both.",
               surprise="Half uniform, half KL(target || frozen clean prior) per retained game, policy only.",
               replay="First half of train games then all (carry) or only second (reset).",
               refresh="Replace first-half rows with disjoint P128 historical samples. Equal learner steps.",
               inputs_test="Track 6 with zero-initialized expansion. Same Track 15 teacher targets for both.")
    if report is None:
        report = dict(config=cfg, replicas={}, fits={}, complete=False)
    elif cfg != report["config"]:
        raise ValueError("Different training configuration")
    games = json.loads((reports / "track18_fresh.json").read_text())
    replay = json.loads((reports / "track18_reanalysis.json").read_text())
    if (not games["complete"] or not replay["complete"]
            or [r["sha256"] for r in games["replicates"]] != [cfg["inputs"][f.name] for f in files]
            or replay["sha256"] != cfg["inputs"][archive.name]):
        raise ValueError("Inputs differ from completed collection reports")
    old_cfg, _, old = read(archive, False, smoke)
    if len(old["obs"]) != old_cfg["positions"]:
        raise ValueError("Incomplete reanalysis")
    for rep, fresh in enumerate(files):
        if all(f"{arm}_{rep}" in report["fits"] for arm in ARMS):
            continue
        data, pools, ids, stats = prepare(fresh, old, rep, smoke)
        parent = load_model(PARENT, DEVICE)
        stats["parent"] = evaluate(parent, data, pools["test"])
        stats["track6"] = evaluate(load_model(TRACK6, DEVICE), data, pools["test"])
        start = time.monotonic()
        stats["surprise"] = surprise(data, pools["train"], ids, parent)
        stats["surprise_seconds"] = time.monotonic()-start
        report["replicas"][str(rep)] = stats
        print("Prepared", rep, stats, flush=True)
        for arm in ARMS:
            name = f"{arm}_{rep}"
            if name in report["fits"]:
                continue
            report["fits"][name] = fit(arm, rep, cfg, data, pools, roster[name])
            save(path, report)
            print("Saved fit", name, report["fits"][name]["seconds"], flush=True)
        del data, parent
    report["complete"] = True
    save(path, report)
    print("Complete", path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--arena", action="store_true")
    args = parser.parse_args()
    run(args.smoke, args.arena)
