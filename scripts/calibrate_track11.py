"""Calibrate Track 11 on the first 256 boards and evaluate on 256 new boards.

Fit temperatures by log loss and a mixture of the calibrated forecasts by
CRPS. Neither the benchmark games nor the second set of boards affect fits.
"""
from pathlib import Path
import sys
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from models.score_forecast import apply_calibration, phase, temper, residual_pmf
from scripts.score_metrics import (
    FILES, FIXED, SUPPORT, smooth_residual, distribution_metrics, paired_differences,
    predict, summarize, training_sample,
)

CONFIRM = ROOT / "data/score_confirm.npz"
TEMPERATURES = np.arange(60, 301, 5) / 100


def fit_temperature(p, y):
    losses = [-np.log(temper(p, t)[np.arange(len(y)), y - SUPPORT[0]]).mean() for t in TEMPERATURES]
    return float(TEMPERATURES[np.argmin(losses)])


def fit(obs, stages, y, neural, residual):
    groups = phase(obs)
    params = {}
    for group in np.unique(groups):
        # One sample per last reveal, ignoring any overlapping fixed-ply record.
        select = (groups == group) & (stages == -1 if group == "0" else stages != -1)
        if not select.any():
            raise ValueError(f"No fitting data for {group} hidden tiles")
        target = y[select]
        t_head = fit_temperature(neural[select], target)
        t_res = fit_temperature(residual[select], target)
        a = temper(neural[select], t_head).cumsum(axis=1)
        b = temper(residual[select], t_res).cumsum(axis=1)
        truth = SUPPORT[None, :] >= target[:, None]
        w = ((a - b) * (truth - b)).sum() / max(1e-12, ((a - b) ** 2).sum())
        params[str(group)] = dict(n=len(target), head=t_head, residual=t_res,
                                  head_weight=float(np.clip(w, 0, 1)))
    return params


def read(path):
    with np.load(path, allow_pickle=False) as data:
        obs, y, games, stages = [data[k] for k in ("obs", "margin", "game", "stage")]
    if (len(np.unique(games[stages != -1])) != 256 or not np.isin(stages, (*FIXED, -1)).all()
            or np.any(np.abs(y) > SUPPORT[-1]) or len(set(zip(games, stages))) != len(y)):
        raise ValueError(f"Bad game records in {path}")
    return obs, y.astype(int), games, stages


def main():
    device = torch.device("cuda")
    train, labels = training_sample()
    train_control, _ = predict("control", train, device)

    smoothed = smooth_residual(labels, train_control)

    def inputs(path):
        obs, y, games, stages = read(path)
        control, _ = predict("control", obs, device)
        _, neural = predict("distribution", obs, device)
        residual = residual_pmf(smoothed, control)
        return obs, stages, y, neural, residual, games

    params = fit(*inputs(FILES["holdout"])[:-1])
    print("Frozen parameters by remaining hidden tiles", params, flush=True)
    obs, stages, y, neural, residual, games = inputs(CONFIRM)
    forecasts = apply_calibration(obs, neural, residual, params)
    forecasts.update(raw=neural, residual=residual)
    metrics = {k: distribution_metrics(y, p) for k, p in forecasts.items()}
    fixed = stages != -1
    pooled = summarize(fixed, metrics, y, games)
    groups = phase(obs)
    output = dict(
        config=dict(
            files={name: hashlib.sha256(path.read_bytes()).hexdigest()
                   for name, path in dict(FILES, confirm=CONFIRM).items()},
            fit="score_holdout.npz", confirm="score_confirm.npz",
            temperature_grid=TEMPERATURES.tolist(), objective="temperature NLL, mixture CRPS",
            grouping="public count of face-down tiles", bootstrap="10,000 paired whole games",
            pooled="fixed plies only, equal positions", event="margin <= -20",
        ),
        parameters=params, smoothed_residual=smoothed.tolist(), pooled_fixed=pooled,
        by_hidden_fixed={g: summarize(fixed & (groups == g), metrics, y, games) for g in params},
        final_flip=summarize(~fixed, metrics, y, games),
        paired_fixed=paired_differences(metrics, games, fixed, pooled["models"]),
    )
    path = ROOT / "experiments/track11_calibration.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(output, indent=2, allow_nan=False))
    tmp.replace(path)
    print("CRPS on fresh boards", {k: m["crps"] for k, m in pooled["models"].items()})
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
