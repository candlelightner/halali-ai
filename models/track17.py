"""Track 17 extensions for the frozen input format of the Track 15 model."""
import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from agents.neural_mcts import _combined_value
from halali.constants import OBS_CHANNELS, OBS_SHAPE, TOTAL_ACTION_PLANES
from models.flip_forecast import _odds
from models.networks import build_model
from scripts.collect_track15 import BucketedReplay

MODES = dict(control=0, mobility=1, action=0, risk=2, combined=3, weighted=0, mismatch=0)
EXTRA = {0:0, 1:7, 2:3, 3:10}


@lru_cache(maxsize=1)
def _extractor():
    lib = Path(__file__).resolve().parents[1] / "halali/libtrack17_features.so"
    op = ctypes.CDLL(str(lib)).track17_features
    op.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    op.restype = None
    return op


def features(obs, mode=3):
    obs = np.ascontiguousarray(obs, dtype=np.float32)
    if mode not in EXTRA or obs.ndim != 4 or obs.shape[1:] != OBS_SHAPE:
        raise ValueError("Invalid feature mode or observation shape")
    result = np.empty((len(obs), 10, 7, 7), np.float32)
    _extractor()(obs.ctypes.data, len(obs), mode, result.ctypes.data)
    return result


def augment(obs, mode):
    if not mode:
        return obs
    maps = features(obs, mode)
    part = {1:slice(0,7), 2:slice(7,10), 3:slice(None)}[mode]
    return np.concatenate((obs, maps[:, part]), axis=1)


class MapInput(nn.Module):
    def __init__(self, base, extra):
        super().__init__()
        self.register_buffer("initial", base.initial.clone(), persistent=False)
        old = base.conv
        self.conv = nn.Conv2d(old.in_channels+extra, old.out_channels, 3, padding=1, bias=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, :old.in_channels].copy_(old.weight)

    def forward(self, x):
        odds = _odds(x[:, 25:32, 0, 0], self.initial)
        planes = odds[:, :, None, None].expand(-1, -1, 7, 7)
        return self.conv(torch.cat((x[:, :OBS_CHANNELS], planes, x[:, OBS_CHANNELS:]), dim=1))


class ActionHeads(nn.Module):
    """Learn utility relative to the mover's baseline. Give priors a bounded correction."""
    def __init__(self, original, channels):
        super().__init__()
        self.original = original
        self.delta = nn.Sequential(nn.Conv2d(channels, 64, 1, bias=False), nn.BatchNorm2d(64),
                                   nn.SiLU(), nn.Conv2d(64, TOTAL_ACTION_PLANES, 1))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, feat, cls_tok):
        out = self.original(feat, cls_tok)
        delta = self.delta(feat).flatten(1).float()
        baseline = _combined_value(out["wdl_logits"].float(), out["score_diff"].float()).detach()
        out["action_value"] = baseline[:,None] + delta
        out["policy_logits"] = out["policy_logits"].float() + 1.5*delta.detach().clamp(-.3,.3)
        return out


def configure(net, arm):
    mode = MODES[arm]
    if arm in ("action", "combined"):
        net.heads = ActionHeads(net.heads, net.channels)
    if mode:
        net.stem[0] = MapInput(net.stem[0], EXTRA[mode])
    net.map_mode = mode
    return net


def load_candidate(path, device):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    net = build_model("hybrid_attn_se_large_probabilities")
    if "arm" in obj:
        net = configure(net, obj["arm"])
    else:
        net.map_mode = 0
    net.load_state_dict(obj["model_state_dict"], strict=True)
    return net.to(device).eval().requires_grad_(False)


class MapReplay(BucketedReplay):
    """Append maps on the host before the single asynchronous upload."""
    def __call__(self, obs):
        return super().__call__(augment(obs, self.reference.map_mode))
