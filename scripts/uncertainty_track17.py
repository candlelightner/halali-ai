"""Cross-fit the parent's own uncertainty as a training signal before fine-tuning."""
import numpy as np
import torch

from agents.neural_mcts import _combined_value


def _fit(x, y, train, predict):
    # All rows of a source game stay on one side of the fit/predict split.
    design = np.column_stack((np.ones(len(y)), x))
    mat = design[train]
    penalty = np.eye(mat.shape[1])
    penalty[0,0] = 0
    coef = np.linalg.solve(mat.T @ mat + penalty, mat.T @ y[train])
    return design[predict] @ coef


@torch.no_grad()
def signal(base, data, splits):
    """Predict absolute P512 utility error using outputs available before search."""
    rows = []
    for i in range(0,len(data["obs"]),256):
        sl = slice(i,i+256)
        x = torch.from_numpy(data["obs"][sl]).cuda()
        out = base(x)
        mask = torch.from_numpy(data["mask"][sl]).cuda()
        p = out["policy_logits"].float().masked_fill(~mask,-1e9).softmax(1)
        wdl = out["wdl_logits"].float().softmax(1)
        v = _combined_value(out["wdl_logits"].float(),out["score_diff"].float())
        top = p.topk(2,dim=1).values
        h = -(p*p.clamp_min(1e-20).log()).sum(1)/mask.sum(1).float().log()
        wdl_h = -(wdl*wdl.clamp_min(1e-20).log()).sum(1)/np.log(3)
        rows.append(torch.stack((top[:,0],top[:,0]-top[:,1],h,wdl.amax(1),wdl_h,
                                 v.abs(),v,p.argmax(1).float(),wdl.argmax(1).float()),dim=1).cpu().numpy())
    out = np.concatenate(rows)
    err = np.abs(out[:,6]-(data["pi"]*data["q"]).sum(1))
    changed = (out[:,7]!=data["pi"].argmax(1))
    missed = (out[:,8]!=data["result"])
    game = data["ids"]
    train, test = splits["train"], splits["test"]
    signals = dict(policy=out[:,:3], value=out[:,3:6], both=out[:,:6])
    summary = dict(target="Absolute difference between parent utility and P512 search utility",
                   training="Four folds by game. Frozen parent outputs, weights 0.75 to 1.25 by predicted error rank.",
                   test={}, test_games=int(len(np.unique(game[test]))))
    # Neither a high-entropy outcome nor a close policy necessarily means a value error.
    # Compare both predictions to the constant predictor on untouched test games.
    const = float(err[train].mean())
    summary["constant_mse"] = float(np.mean((err[test]-const)**2))
    predictions = {}
    for key, x in signals.items():
        pred = _fit(x,err,train,test)
        summary["test"][key] = dict(mse=float(np.mean((pred-err[test])**2)))
        predictions[key] = pred
    for name, predictor in dict(policy_uncertainty=1-out[test,0], outcome_uncertainty=1-out[test,3],
                                estimated_error=predictions["both"]).items():
        groups = []
        for subset in np.array_split(test[np.argsort(predictor,kind="stable")],4):
            groups.append(dict(n=len(subset), mean_abs_error=float(err[subset].mean()),
                               policy_changed=float(changed[subset].mean()), outcome_missed=float(missed[subset].mean())))
        summary[name] = groups
    confident = test[out[test,0]>=.75]
    summary["strong_preference"] = dict(n=len(confident), changed=int(changed[confident].sum()))
    train_pred = np.empty(len(train))
    for fold in range(4):
        hold = game[train]%4==fold
        train_pred[hold] = _fit(signals["both"],err,train[~hold],train[hold])
    weights = np.ones(len(err),np.float32)
    weights[train[np.argsort(train_pred)]] = np.linspace(.75,1.25,len(train))
    return weights, summary
@torch.no_grad()
def reassess(net, data, indices, summarize=False):
    """Use the same model on the two leading successor distributions at an epoch boundary."""
    from scripts.flip_targets import enumerate_actions
    from scripts.run_track9_distill import restore_state

    net.eval()
    flags = [p.requires_grad for p in net.parameters()]
    net.requires_grad_(False)
    probs, actions, values = [], [], []
    try:
        for i in range(0,len(indices),512):
            ix = indices[i:i+512]
            x = torch.from_numpy(data["obs"][ix]).cuda()
            legal = torch.from_numpy(data["mask"][ix]).cuda()
            p = net(x)["policy_logits"].float().masked_fill(~legal,-1e9).softmax(1)
            top, pair = p.topk(2,dim=1)
            pair = pair.cpu().numpy()
            probs.append(top.cpu().numpy())
            actions.append(pair)
            states = [restore_state(row) for row in data["states"][ix]]
            estimates = enumerate_actions(net,states,pair)
            values.extend([[row[int(a)]["mean"] for a in ab] for row,ab in zip(estimates,pair)])
    finally:
        for p,flag in zip(net.parameters(),flags):
            p.requires_grad_(flag)
    p1,p2 = np.concatenate(probs).T
    first,second = np.asarray(values).T
    gap = first-second
    close = p1-p2 <= .15
    similar = np.abs(gap)<.025
    mismatch = (gap<=-.05) | (close & (gap>=.05))
    # Preserve ordinary supervision. The model routes attention but cannot label itself.
    raw = np.where(mismatch,1.75,np.where(close & similar,.75,1.))
    weights = np.ones(len(data["ids"]),np.float32)
    weights[indices] = raw/raw.mean()
    stats = dict(n=len(indices), close=int(close.sum()), close_similar=int((close & similar).sum()),
                 upweighted=int(mismatch.sum()), strong_reversal=int((gap<=-.05).sum()))
    if summarize:
        # Diagnostic only. Never expose the test search values to the weight calculation.
        a,b = np.concatenate(actions).T
        enough = np.minimum(data["pi"][indices,a],data["pi"][indices,b])>=4/512
        diff = (data["q"][indices,a]-data["q"][indices,b])*.5
        for key, group in dict(close_similar=close & similar, close_separated=close & (np.abs(gap)>=.05),
                               reversal=gap<=-.05).items():
            ok = group & enough
            stats[key+"_test"] = dict(n=int(group.sum()), supported=int(ok.sum()),
                deep_mean_abs_half_gap=float(np.abs(diff[ok]).mean()) if ok.any() else None,
                deep_prefers_second=float((diff[ok]<0).mean()) if ok.any() else None)
    return weights, stats
