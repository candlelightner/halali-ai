"""Six equal-budget matches isolating the effect of explicit odds on flip priors."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from models.flip_forecast import FlipForecast
from scripts.eval_track8_matched import load_model
from scripts.eval_track13 import configuration, run_matches
from scripts.paired_track12 import digest, PARENT
from scripts.train_track14 import MODES, SEEDS


def augmented(path, device):
    model = load_model(PARENT, device)
    if path == PARENT:
        return model
    saved = torch.load(path, map_location="cpu", weights_only=True)
    mode = saved["mode"]
    if (path.stem != f"track14_{mode}" or saved["parent"] != digest(PARENT)
            or saved["seed"] != SEEDS[0] or saved["bias_scale"] != 4.):
        raise ValueError(f"Incompatible forecast {path}")
    head = FlipForecast(mode)
    head.load_state_dict(saved["weights"])
    model.flip_forecast = head.to(device).eval().requires_grad_(False)
    model.flip_scale = saved["bias_scale"]
    return model


def main(smoke):
    cfg = configuration(smoke)
    cfg.update(seed=14_399_001 if smoke else 14_300_001,
               networks={k:k for k in ("parent", *MODES)}, forecast_seed=SEEDS[0],
               logit_change="4 times predicted score change clipped to +/-0.25 before multiplication")
    checkpoints = dict(parent=PARENT.name, **{m:f"track14_{m}.pt" for m in MODES})
    path = ROOT / ("logs/track14_eval_smoke.json" if smoke else "experiments/track14_eval.json")
    plan = [("probabilities","counts"), ("conditional","counts"), ("conditional","probabilities"),
            ("counts","parent"), ("probabilities","parent"), ("conditional","parent")]
    contrasts = [("probabilities","counts"), ("conditional","counts"), ("conditional","probabilities")]
    run_matches(cfg, path, plan, contrasts, checkpoints=checkpoints, loader=augmented)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args().smoke)
