"""Post-game analysis helpers for the calibrated Track 11 forecasts."""
import numpy as np
import torch

from models.networks import MAX_MARGIN


def residual_pmf(smoothed, control):
    """Shift the smoothed training error distribution by each predicted score."""
    support = np.arange(-MAX_MARGIN, MAX_MARGIN + 1)
    grid = np.arange(-2 * MAX_MARGIN, 2 * MAX_MARGIN + 1)
    shifted = np.interp(support[None, :] - control[:, None], grid, smoothed, left=0, right=0)
    shifted += 0.01
    return shifted / shifted.sum(axis=1, keepdims=True)


def phase(obs):
    """Public tile counts distinguish the fully revealed endgame from long midgames."""
    hidden = np.rint(obs[:, 21, 0, 0] * 48).astype(int)
    return np.select([hidden == 0, hidden < 10, hidden < 30], ["0", "1-9", "10-29"], default="30-48")


def temper(p, t):
    weighted = np.maximum(p, 1e-30) ** (1 / t)
    return weighted / weighted.sum(axis=1, keepdims=True)


def apply_calibration(obs, neural, residual, params):
    groups = phase(obs)
    head, base, mixed = [np.empty_like(neural) for _ in range(3)]
    for group in np.unique(groups):
        sel = groups == group
        param = params[group]
        head[sel] = temper(neural[sel], param["head"])
        base[sel] = temper(residual[sel], param["residual"])
        w = param["head_weight"]
        mixed[sel] = w * head[sel] + (1 - w) * base[sel]
    return dict(calibrated=head, calibrated_residual=base, mixed=mixed)


@torch.inference_mode()
def mixed_forecast(obs, distribution, control, calibration):
    """Return one PMF per public observation, ordered from −168 to +168.

    Supply a float32 tensor (batch, 36, 7, 7) on both models' device, the two
    frozen Track 11 models, and the parsed track11_calibration.json. This
    analysis function uses NumPy and is separate from the CUDA search path.
    """
    if distribution.training or control.training:
        raise ValueError("Call eval() on both models before forecasting")
    neural = distribution(obs)["margin_logits"].float().softmax(-1).cpu().numpy().astype(float)
    scalar = (control(obs)["score_diff"].float() * 30).cpu().numpy().astype(float)
    residual = residual_pmf(calibration["smoothed_residual"], scalar)
    return apply_calibration(obs.cpu().numpy(), neural, residual, calibration["parameters"])["mixed"]
