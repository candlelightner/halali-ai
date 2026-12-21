"""Matched end-to-end Track 17 fine-tunes and blind evaluation on reserved games."""
import argparse
import copy
import gc
import importlib.util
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
from halali.engine import transform_obs_batch, transform_policy_batch
from models.track17 import MODES, MapReplay, augment, configure, load_candidate
from scripts.collect_track17 import PARENT
from scripts.uncertainty_track17 import signal, reassess
from scripts.run_track9_distill import atomic, digest, restore_state

SEED = 17_200_001


def save(path, data):
    atomic(path, lambda f: f.write(json.dumps(data, allow_nan=False, indent=2).encode()))


def read_data(path, smoke):
    with np.load(path, allow_pickle=False) as src:
        cfg = json.loads(src["config"].item())
        assert cfg["smoke"] == smoke and cfg["parent"] == digest(PARENT)
        ids, counts, q = src["ids"], src["counts"], src["targets"]
        raw_states = src["states"]
        states = [restore_state(row) for row in raw_states]
        obs = np.stack([s.encode_obs() for s in states])
        mask = np.stack([s.get_legal_mask() for s in states])
        sign = np.where(obs[:,17,0,0]>0, 1, -1)
        result = (src["winner"][ids]*sign+1).astype(np.int64)
        margin = (src["margin"][ids]*sign/30).astype(np.float32)
    assert len(states)==len(ids)==len(counts)==len(q)
    assert not counts[~mask].any() and np.all(counts.sum(1)==cfg["teacher_sims"])
    assert np.isfinite(q).all() and np.abs(q).max() <= 1
    assert len({hash(x.tobytes()) for x in obs}) == len(obs)
    h = cfg["holdout"]
    splits = {k:np.flatnonzero(ix) for k,ix in dict(train=ids>=2*h, tune=(ids>=h)&(ids<2*h), test=ids<h).items()}
    assert len(np.unique(ids)) == cfg["games"]
    # Independent transition and symmetry tests include positions near the last reveal.
    spec = importlib.util.spec_from_file_location("check_track17", ROOT / "tests/check_track17.py")
    test = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(test)
    probes = []
    for group in (lambda n:n>=30, lambda n:2<=n<30, lambda n:n==1, lambda n:n==0):
        probes.extend([s for s in states if group(s.face_down_count)][:8 if smoke else 48])
    checks = test.check(probes)
    print("Map tests",checks)
    return dict(obs=obs, states=raw_states, mask=mask, pi=counts.astype(np.float32)/cfg["teacher_sims"],
                q=q.astype(np.float32), result=result, margin=margin, ids=ids), splits, checks, cfg


def batch(data, ix, mode, syms=None):
    arrays = {}
    for key in ("obs","pi","mask","q","result","margin"):
        x = data[key][ix]
        if syms is not None and key in ("obs","pi","mask","q"):
            x = (transform_obs_batch if key=="obs" else transform_policy_batch)(x,syms)
        if key=="obs":
            x = augment(x,mode)
        arrays[key] = torch.from_numpy(x).cuda()
    return arrays


def metrics(net, b, training=False):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=training):
        out = net(b["obs"])
    logits = out["policy_logits"].float().masked_fill(~b["mask"],-1e9)
    pi = b["pi"]
    loss = -(pi * logits.log_softmax(1)).sum(1)
    wdl = out["wdl_logits"].float()
    margin = out["score_diff"].float()
    utility = _combined_value(wdl,margin)
    target = (pi*b["q"]).sum(1)
    weights = pi.sqrt()
    weights = weights/weights.sum(1,keepdim=True)
    q = out.get("action_value", utility[:,None])
    q_mse = (weights*(q-b["q"]).square()).sum(1)
    end = F.cross_entropy(wdl,b["result"],reduction="none")
    root_mse = (utility-target).square()
    if training:
        # Keep the whole-game labels at low weight because many turns share an outcome.
        total = loss + .8*root_mse + .08*end + .04*F.smooth_l1_loss(margin,b["margin"],reduction="none")
        if "action_value" in out:
            total = total + q_mse
        if "weight" in b:
            total = total*b["weight"]
        return total.mean()
    chosen = logits.argmax(1,keepdim=True)
    return dict(policy_ce=loss, agreement=(pi.gather(1,chosen)[:,0]==pi.amax(1)).float(),
                root_mse=root_mse, action_mse=q_mse, outcome_ce=end,
                chosen_mass=pi.gather(1,chosen)[:,0])


@torch.no_grad()
def evaluate(net, data, indices, bs):
    net.eval()
    rows = [metrics(net,batch(data,indices[i:i+bs],net.map_mode))
            for i in range(0,len(indices),bs)]
    result = {k:torch.cat([r[k] for r in rows]).cpu().numpy() for k in rows[0]}
    assert all(np.isfinite(v).all() for v in result.values())
    return result


def estimate(arrays, ids):
    _, group = np.unique(ids, return_inverse=True)
    n = group.max()+1
    draws = np.random.default_rng(SEED+1).multinomial(n, np.full(n,1/n), size=5000)
    denom = draws @ np.bincount(group)
    out = {}
    for arm, metrics_ in arrays.items():
        out[arm] = {}
        for k, x in metrics_.items():
            delta = x-arrays["control"][k]
            samples = (draws @ np.bincount(group,weights=delta))/denom
            out[arm][k] = dict(mean=float(x.mean()), minus_control=float(delta.mean()),
                               ci95=np.quantile(samples,[.025,.975]).tolist())
    return out


@torch.no_grad()
def speed(net, data, test, smoke):
    replay = MapReplay(net, torch.device("cuda"), .08)
    result = {}
    for n in (1, 128):
        chunks = [data["obs"][np.take(test,np.arange(n)+i*n,mode="wrap")] for i in range(8)]
        for x in chunks:
            replay(x)
        ms = []
        for j in range(3 if smoke else 7):
            count = 8 if smoke else 64
            start = time.perf_counter()
            for step in range(count):
                replay(chunks[step%len(chunks)])
            ms.append(1000*(time.perf_counter()-start)/count)
        result[str(n)] = dict(median_ms=float(np.median(ms)), runs_ms=ms)
    return result


def fit(arm, base, data, split, epochs, bs, path):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = configure(copy.deepcopy(base).cpu(),arm).cuda().requires_grad_(True)
    obs = data["obs"][split["train"][:16]]
    with torch.no_grad(), torch.backends.cudnn.flags(enabled=True,allow_tf32=False):
        original = base(torch.from_numpy(obs).cuda())
        outputs = net.eval()(torch.from_numpy(augment(obs,net.map_mode)).cuda())
        for k in original:
            torch.testing.assert_close(original[k],outputs[k],atol=2e-4,rtol=2e-4)
    indices = split["train"]
    steps = epochs*((len(indices)+bs-1)//bs)
    opt = torch.optim.AdamW(net.parameters(),lr=4e-5,weight_decay=1e-4,fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=5e-6)
    best = float("inf")
    history = []
    start = time.monotonic()
    routing = {}
    weight = data["weights"] if arm=="weighted" else None
    for epoch in range(1,epochs+1):
        if arm=="mismatch" and epoch in ((2,) if epochs==2 else (4,7)):
            weight, routing[epoch] = reassess(net,data,indices)
            print("Reweighted",epoch,routing[epoch])
        order = rng.permutation(indices)
        net.train()
        for i in range(0,len(order),bs):
            ix = order[i:i+bs]
            b = batch(data,ix,net.map_mode,rng.integers(8,size=len(ix)))
            if weight is not None:
                b["weight"] = torch.from_numpy(weight[ix]).cuda()
            opt.zero_grad(set_to_none=True)
            metrics(net,b,True).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.5,error_if_nonfinite=True)
            opt.step()
            scheduler.step()
        tune = evaluate(net,data,split["tune"],bs)
        row = dict(epoch=epoch, **{k:float(v.mean()) for k,v in tune.items()},
                   seconds=round(time.monotonic()-start,2))
        history.append(row)
        print(arm,epoch,row["policy_ce"],row["action_mse"],row["seconds"])
        if epoch >= (2 if epochs==2 else 4) and row["policy_ce"] < best:
            best, selected = row["policy_ce"], epoch
            atomic(path,lambda f:torch.save(dict(arm=arm, model_state_dict=net.state_dict()),f))
            reloaded = load_candidate(path, torch.device("cuda"))
            with torch.no_grad():
                for k,v in reloaded(b["obs"][:8]).items():
                    torch.testing.assert_close(v,net(b["obs"][:8])[k])
            del reloaded
    return dict(history=history, routing=routing, selected=selected, sha256=digest(path),
                parameters=sum(p.numel() for p in net.parameters()), steps=steps)


def main(smoke):
    inputs = ROOT / ("logs" if smoke else "data") / "track17_targets.npz"
    report = ROOT / ("logs" if smoke else "experiments") / "track17_training.json"
    dest = ROOT / ("logs" if smoke else "checkpoints")
    data, split, checks, source = read_data(inputs,smoke)
    bs, epochs = (16,2) if smoke else (256,8)
    cfg = dict(source=source, source_sha256=digest(inputs), batch=bs, epochs=epochs, seed=SEED,
               split={k:len(v) for k,v in split.items()}, selection="minimum tuning policy cross-entropy from epoch 4 onward (epoch 2 smoke)",
               test="Game IDs below holdout, tune on next holdout games. 5000 whole game bootstrap draws.",
               action="PUCT root utility per visited move weighted by square root visits. Fallback is state utility.",
               timing="End-to-end search evaluator milliseconds including feature extraction, padding and transfers")
    result = dict(config=cfg, checks=checks, training={}, timing={}, complete=False)
    if report.exists() and not smoke:
        result = json.loads(report.read_text())
        if cfg != result["config"]:
            raise ValueError("Incompatible training report")
    device = torch.device("cuda")
    base = load_candidate(PARENT,device)
    data["weights"], result["uncertainty"] = signal(base,data,split)
    paths = {arm:dest/f"track17_{arm}.pt" for arm in MODES}
    for arm, path in paths.items():
        if arm not in result["training"]:
            result["training"][arm] = fit(arm,base,data,split,epochs,bs,path)
            save(report,result)
            print("Stage saved",arm)
        assert digest(path)==result["training"][arm]["sha256"]
    scores = {}
    for arm, path in dict(parent=PARENT,**paths).items():
        net = load_candidate(path,device)
        scores[arm] = evaluate(net,data,split["test"],bs)
        if arm=="mismatch":
            _, result["successors"] = reassess(net,data,split["test"],summarize=True)
        result["timing"][arm] = speed(net,data,split["test"],smoke)
        del net
        gc.collect()
        torch.cuda.empty_cache()
    result["test"] = estimate(scores,data["ids"][split["test"]])
    result["complete"] = True
    save(report,result)
    print("Stage complete",report)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    main(parser.parse_args().smoke)
