"""Evaluate the four interventions against a matched control and frozen Track 15."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import torch

from agents.fast_neural_mcts import FastBatchedChanceMCTS, load_fast_mcts_lib
from eval.batched_arena import play_batched_duplicate_match
from models.track17 import MODES, MapReplay, load_candidate
from scripts.collect_track17 import PARENT
from scripts.eval_track8_matched import (
    BOOTSTRAPS, BOOTSTRAP_SEED, SAFETY_LIMIT, board_values, bootstrap, record_match,
)
from scripts.eval_track13 import Player
from scripts.run_track9_distill import atomic, digest

ARMS = ("combined","mobility","action","risk")
PLAN = [(a,"control") for a in ARMS] + [(a,"parent") for a in ("control",*ARMS)] + [("mismatch","control"),("weighted","control"),("confidence","parent"),("prior","parent")]


class PriorReplay(MapReplay):
    """Reuse the actual root logits before the graph overwrites its output buffer."""
    roots = None

    def __call__(self, obs):
        logits, values = super().__call__(obs)
        if self.roots is not None:
            assert len(logits)==len(self.roots)
            gaps = []
            for state, logit in zip(self.roots, logits):
                x = logit[state.get_legal_actions()].astype(np.float64)
                p = np.exp(x-x.max())
                p /= p.sum()
                gaps.append(1. if len(p)==1 else p.max()-np.partition(p,-2)[-2])
            self.gaps = gaps
            self.roots = None
        return logits, values


class TrialPlayer(Player):
    def __init__(self, name, search, cfg):
        super().__init__(name,search,cfg)
        # The Track 13 player used "combined" for a different adaptive schedule.
        self.adaptive = name in ("confidence","prior")

    def search_limits(self, states, stages, banks):
        if not self.adaptive:
            return super().search_limits(states, stages, banks)
        base = self.schedule["base"]
        probe = base//2
        limits = [2*base if balance >= base else base for balance in banks]

        if self.name=="prior":
            self.search.puct_evaluator.roots = states

        def decide(policies):
            pair = np.partition(policies,-2,axis=1)[:,-2:]
            gaps = (self.search.puct_evaluator.gaps if self.name=="prior" else pair[:,1]-pair[:,0])
            for i,gap in enumerate(gaps):
                if gap >= .5:
                    limits[i] = probe
                elif gap > .125:
                    limits[i] = base
            return np.asarray(limits)
        return limits, dict(budget_step=probe,budget_callback=decide)


def calibration(path):
    with np.load(path,allow_pickle=False) as src:
        cfg = json.loads(src["config"].item())
        keep = src["ids"] < cfg["holdout"]
        gap, top, regular, policy, peak, spread, certainty = src["probes"][keep].T
        final = src["counts"][keep].argmax(1)
    probe = cfg["play_sims"]//2
    result = {}
    for name, ix in (("close",gap<=probe/8),("middle",(gap>probe/8)&(gap<probe/2)),("clear",gap>=probe/2)):
        if ix.any():
            result[name] = dict(n=int(ix.sum()), probe_agrees=float((top[ix]==final[ix]).mean()),
                                regular_agrees=float((regular[ix]==final[ix]).mean()))
    # AUC here compares the ranking of stable vs changed choices. Count ties as half.
    def auc(signal, correct):
        if correct.all() or not correct.any():
            return None
        wrong = np.sort(signal[~correct])
        x = signal[correct]
        return float(((wrong.searchsorted(x)+wrong.searchsorted(x,"right"))*.5).mean()/len(wrong))

    result["ranking"] = {name:dict(policy_auc=auc(x,policy==final), probe_auc=auc(x,top==final))
                         for name,x in dict(peak=peak, spread=spread, one_minus_entropy=certainty,
                                            visit_gap=gap).items()}
    result["policy_bins"] = []
    for lo,hi in zip((0,.25,.5,.75,.9),(.25,.5,.75,.9,1.01)):
        ix = (peak>=lo)&(peak<hi)
        if ix.any():
            result["policy_bins"].append(dict(lower=lo, upper=min(hi,1.), n=int(ix.sum()),
                                              mean_peak=float(peak[ix].mean()),
                                              policy_agrees=float((policy[ix]==final[ix]).mean()),
                                              probe_agrees=float((top[ix]==final[ix]).mean())))
    return result


def interval(scores):
    """Bonferroni percentile intervals for the four direct trials, by board."""
    x = scores[:,:,0,0].mean(axis=1)
    n = len(x)
    w = np.random.default_rng(BOOTSTRAP_SEED).multinomial(n, np.full(n,1/n), size=40000)
    tail = .025 / len(ARMS)
    return np.quantile(w @ x/n, [tail, 1-tail]).tolist()


def run(smoke):
    os.environ["HALALI_CHANCE_MODE"] = "baseline"
    assert load_fast_mcts_lib().mcts_chance_mode() == 0
    base = ROOT / ("logs" if smoke else "experiments")
    dest = ROOT / ("logs" if smoke else "checkpoints")
    report = json.loads((base/"track17_training.json").read_text())
    path = base / "track17_eval.json"
    files = {a:dest/f"track17_{a}.pt" for a in MODES}
    files["parent"] = PARENT
    hashes = {a:digest(f) for a,f in files.items()}
    assert report["complete"] and hashes["parent"] == report["config"]["source"]["parent"]
    for a in MODES:
        assert hashes[a]==report["training"][a]["sha256"]
    cfg = dict(version=3, pairs=2 if smoke else 128, seed=17_399_001 if smoke else 17_300_001,
               schedule=dict(base=4 if smoke else 64), smoke=smoke, sha256=hashes,
               plan=[list(p) for p in PLAN], chance_mode="baseline", safety_limit=SAFETY_LIMIT,
               bootstrap=dict(draws=BOOTSTRAPS, seed=BOOTSTRAP_SEED, unit="whole board", method="percentile"),
               prior="Same budget rule, use legal policy gap before search instead of probe visits.",
               confidence="Track 15 extended. At half-budget stop on gap >=50%, double if <=12.5% and funded.",
               primary="combined vs control. Secondary validation against frozen Track 15 extended.",
               multiplicity="Also report Bonferroni 98.75% intervals for four direct trials, 40000 draws.")
    data = dict(config=cfg, matches={}, comparisons={}, complete=False)
    data["stability"] = calibration(ROOT/("logs" if smoke else "data")/"track17_targets.npz")
    if path.exists() and not smoke:
        data = json.loads(path.read_text())
        if cfg != data["config"]:
            raise ValueError("Incompatible evaluation settings or checkpoints")

    def save():
        atomic(path, lambda f:f.write(json.dumps(data,allow_nan=False,separators=(",",":")).encode()))

    def player(name):
        device = torch.device("cuda")
        net = load_candidate(files["parent" if name in ("confidence","prior") else name],device)
        search = FastBatchedChanceMCTS(net,device)
        search.puct_evaluator = PriorReplay(net,device,search.score_weight)
        return TrialPlayer(name,search,cfg)

    scores = {}
    defender = None
    for a,b in PLAN:
        key = f"{a}_vs_{b}"
        if key not in data["matches"]:
            print("Starting",key)
            if defender is None or defender.name != b:
                defender = player(b)
            challenger = player(a)
            start = time.monotonic()
            snapshots = {}
            summary, games = play_batched_duplicate_match(
                challenger,defender,paired_boards=cfg["pairs"],seed_offset=cfg["seed"],
                max_plies_safety=SAFETY_LIMIT,scores_at_350=snapshots)
            row = record_match(summary,games,snapshots)
            row["seconds"] = round(time.monotonic()-start,2)
            row["compute"] = {p.name:p.report(row["records"]) for p in (challenger,defender)}
            data["matches"][key] = row
            # Reuse frozen defender graphs but reset the per-game move counters.
            defender = TrialPlayer(b,defender.search,cfg)
            del challenger
            gc.collect()
            torch.cuda.empty_cache()
        row = data["matches"][key]
        values = board_values(row,a,b,cfg["seed"],cfg["pairs"])
        assert np.isclose(values[:,:,0,0].mean(),row["summary"]["a_win_rate"])
        for name, v in row["compute"].items():
            if name in ("confidence","prior"):
                assert v["sims_per_move"]<=cfg["schedule"]["base"]
            else:
                assert v["sims_per_move"]==cfg["schedule"]["base"]
        scores[a,b] = values
        row["estimates"] = bootstrap(values)["natural"]
        if b=="control" and a in ARMS:
            row["family_interval"] = interval(values)
        elif a in ARMS:
            data["comparisons"][a] = bootstrap(values-scores["control",b])["natural"]
        save()
        print("Saved",key,row["estimates"]["overall"],row["seconds"])
    data["complete"] = True
    save()
    print("Complete",path)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    run(parser.parse_args().smoke)
