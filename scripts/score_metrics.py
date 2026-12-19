"""Score Track 11 margin forecasts on independent, fully played Track 6 games.

Run python scripts/score_metrics.py after score_holdout.py. Only training replay
is used to fit the two histogram baselines. All labels and predictions are in
points from the perspective of the player to move.
"""

import hashlib
import io
from itertools import combinations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from models.networks import build_model
from models.score_forecast import residual_pmf


FILES = {
    "track6": ROOT / "checkpoints/hybrid_large_a100_best.pt",
    "control": ROOT / "checkpoints/track11_control.pt",
    "distribution": ROOT / "checkpoints/track11_distribution.pt",
    "training": ROOT / "checkpoints/track8_extended_resume.pt",
    "holdout": ROOT / "data/score_holdout.npz",
}
FIXED = (12, 13, 60, 61, 120, 121, 200, 201)
SUPPORT = np.arange(-168, 169)
SAMPLE_SIZE = 16_384
FIT_SEED = 110_321
BOOT_SEED = 110_322
DRAWS = 10_000
INTERVALS = (50, 80, 90, 95)


def training_sample():
    payload = torch.load(FILES["training"], map_location="cpu", weights_only=False)["replay_npz"]
    with np.load(io.BytesIO(payload), allow_pickle=False) as replay:
        scores = replay["score_diff"] * 30.0
        indices = np.random.default_rng(FIT_SEED).choice(len(scores), SAMPLE_SIZE, replace=False)
        obs = replay["obs"][indices]
    return obs, np.rint(scores[indices]).astype(np.int64)


@torch.inference_mode()
def predict(name, obs, device):
    checkpoint = torch.load(FILES[name], map_location="cpu", weights_only=False)
    model = build_model(checkpoint["arch"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    scores, probabilities = [], []
    for start in range(0, len(obs), 512):
        x = torch.as_tensor(obs[start:start + 512], dtype=torch.float32, device=device)
        out = model(x)
        scores.append((out["score_diff"].float() * 30).cpu().numpy())
        if name == "distribution":
            probabilities.append(out["margin_logits"].float().softmax(-1).cpu().numpy())
    return (np.concatenate(scores).astype(np.float64),
            np.concatenate(probabilities).astype(np.float64) if probabilities else None)


def baselines(training_y, training_control, control):
    """Translate a shared training-error distribution by each control prediction."""
    if np.any(np.abs(training_y) > 168):
        raise ValueError("Training margin outside the configured support")
    hist = np.bincount(training_y + 168, minlength=len(SUPPORT)) + 0.01
    marginal = np.broadcast_to(hist / hist.sum(), (len(control), len(SUPPORT)))

    return marginal, residual_pmf(smooth_residual(training_y, training_control), control)


def smooth_residual(training_y, training_control):
    errors = training_y - training_control
    frequency = np.histogram(errors, bins=np.arange(-336.5, 337.5))[0]
    if frequency.sum() != len(errors):
        raise ValueError("Training residual outside the configured support")
    kernel = np.exp(-0.5 * (np.arange(-6, 7) / 1.5) ** 2)
    return np.convolve(frequency, kernel / kernel.sum(), mode="same")


def point_metrics(y, prediction):
    errors = prediction - y
    # Keep squared errors until after averaging, including in every bootstrap.
    return {"mae": np.abs(errors), "rmse": errors**2}


def distribution_metrics(y, probabilities):
    if probabilities.shape != (len(y), len(SUPPORT)) or np.any(probabilities < 0):
        raise ValueError("Expected one probability per integer margin from -168 to 168")
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    p = probabilities / probabilities.sum(axis=1, keepdims=True)
    metrics = point_metrics(y, p @ SUPPORT)
    cdf = p.cumsum(axis=1)
    tail = cdf[:, np.searchsorted(SUPPORT, -20)]
    metrics.update(
        crps=((cdf[:, :-1] - (SUPPORT[None, :-1] >= y[:, None])) ** 2).sum(axis=1),
        nll=-np.log(np.maximum(p[np.arange(len(y)), y + 168], 1e-12)),
        brier_le_minus20=(tail - (y <= -20)) ** 2,
        predicted_le_minus20=tail,
    )
    for level in INTERVALS:
        q = (100 - level) / 200
        lo = SUPPORT[(cdf >= q).argmax(axis=1)]
        hi = SUPPORT[(cdf >= 1 - q).argmax(axis=1)]
        metrics[f"coverage_{level}"] = ((y >= lo) & (y <= hi)).astype(np.float64)
        metrics[f"width_{level}"] = hi - lo
    return metrics


def reduce_metric(key, average):
    return np.sqrt(average) if key == "rmse" else average


def summarize(select, metrics, y, games):
    if not select.any():
        return {"positions": 0, "games": 0}
    return dict(
        positions=int(select.sum()), games=int(len(np.unique(games[select]))),
        observed_le_minus20=float((y[select] <= -20).mean()),
        models={name: {key: float(reduce_metric(key, values[select].mean()))
                       for key, values in rows.items()} for name, rows in metrics.items()},
    )


def paired_differences(metrics, games, fixed, pooled):
    # A sampled game contributes every one of its observed fixed-ply positions.
    # Use the same game multiplicities and denominator for every model.
    ids, inverse = np.unique(games[fixed], return_inverse=True)
    n = len(ids)
    weights = np.random.default_rng(BOOT_SEED).multinomial(n, np.full(n, 1 / n), size=DRAWS)
    denominators = weights @ np.bincount(inverse, minlength=n)
    columns = [(name, key) for name, rows in metrics.items() for key in rows]
    sums = np.column_stack([np.bincount(inverse, weights=metrics[name][key][fixed], minlength=n)
                            for name, key in columns])
    means = (weights @ sums) / denominators[:, None]
    estimates = {pair: reduce_metric(pair[1], means[:, i]) for i, pair in enumerate(columns)}
    differences = {}
    for left, right in combinations(metrics, 2):
        pair = {}
        for key in metrics[left]:
            if key not in metrics[right]:
                continue
            draws = estimates[left, key] - estimates[right, key]
            pair[key] = dict(delta=pooled[left][key] - pooled[right][key],
                             ci95=np.quantile(draws, [0.025, 0.975]).tolist())
        differences[f"{left}_minus_{right}"] = pair
    return differences


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(FILES["holdout"], allow_pickle=False) as data:
        obs, y, games, stages, ply = (data[k] for k in ("obs", "margin", "game", "stage", "ply"))
    y = y.astype(np.int64)
    fixed = np.isin(stages, FIXED)
    blue = obs[:, 17, 0, 0] == 1
    if (np.any(np.abs(y) > 168) or np.any(stages[~fixed] != -1) or np.any(ply[fixed] != stages[fixed])
            or not set(FIXED).issubset(np.unique(stages)) or len(np.unique(games[fixed])) != 256
            or len(set(zip(games, stages))) != len(y)):
        raise ValueError("Expected 256 games with distinct scheduled stages and valid margins")

    train_obs, train_y = training_sample()
    combined = np.concatenate((obs, train_obs), axis=0)
    control_all, _ = predict("control", combined, device)
    control = control_all[:len(obs)]
    marginal, residual = baselines(train_y, control_all[len(obs):], control)
    scalar, distribution = predict("distribution", obs, device)
    track6, _ = predict("track6", obs, device)
    metrics = {
        "distribution": distribution_metrics(y, distribution),
        "control": point_metrics(y, control),
        "scalar": point_metrics(y, scalar),
        "track6": point_metrics(y, track6),
        "control_residual": distribution_metrics(y, residual),
        "training_histogram": distribution_metrics(y, marginal),
    }

    def summary(select):
        return summarize(select, metrics, y, games)

    pooled = summary(fixed)
    output = dict(
        config=dict(
            files={key: dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                   for key, path in FILES.items()},
            fixed_plies=FIXED, final_flip_stage=-1, side="player to move, channel 17 equals 1 for Blue",
            pooling="equal position weights, excluding final-flip rows",
            point="probability mean for distributions, score_diff times 30 for scalar heads",
            scalar="scalar head of track11_distribution.pt", control="scalar head of track11_control.pt",
            support=[-168, 168], crps="sum of squared CDF errors at integer thresholds",
            nll="natural logarithm, probability floor 1e-12", event="margin <= -20",
            intervals="inclusive central integer quantiles, width in points",
            baselines=dict(n=SAMPLE_SIZE, seed=FIT_SEED, sampling="without replacement from training replay",
                           pseudocount=0.01, residual="observed minus control on training replay, "
                           "integer bins, Gaussian sigma 1.5 radius 6, linearly shifted and renormalized"),
            bootstrap=dict(seed=BOOT_SEED, draws=DRAWS, unit="game", method="paired percentile"),
        ),
        pooled_fixed=pooled,
        by_stage={str(stage): summary(stages == stage) for stage in (*FIXED, -1)},
        by_side_fixed={"blue": summary(fixed & blue), "brown": summary(fixed & ~blue)},
        by_side_final_flip={"blue": summary(~fixed & blue), "brown": summary(~fixed & ~blue)},
        paired_fixed=paired_differences(metrics, games, fixed, pooled["models"]),
    )
    target = ROOT / "experiments/track11_metrics.json"
    target.parent.mkdir(exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(output, indent=2, allow_nan=False))
    tmp.replace(target)
    print(json.dumps(pooled, indent=2))
    print(f"Saved {target}", flush=True)


if __name__ == "__main__":
    main()
