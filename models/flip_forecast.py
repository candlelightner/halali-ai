"""Public flip odds and square-level forecasts on frozen Track 6 features."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from halali.constants import INITIAL_TILE_COUNTS, OBS_CHANNELS, TileType


_NUM_OUTCOMES = int(TileType.TREE)  # Contiguous tile IDs 1..10, indexed by tile - 1.


def _odds(fractions: torch.Tensor, initial: torch.Tensor) -> torch.Tensor:
    # Each public count plane was divided by its own initial count. Rounding
    # restores the integers even when observations were stored in half precision.
    counts = (fractions.float() * initial).round()
    total = counts.sum(dim=1, keepdim=True).clamp_min(1)
    base = counts / total
    hunters = (base[:, 3:4] * 0.25).expand(-1, 4)
    return torch.cat((base[:, :3], hunters, base[:, 4:]), dim=1)


def flip_probabilities(obs: torch.Tensor) -> torch.Tensor:
    """Return float32 (B, 10) public reveal probabilities in TileType order.

    All face-down squares share the same distribution. Fully revealed boards
    return ten zeros. Hunter directions are north, east, south and west.
    """
    initial = obs.new_tensor(INITIAL_TILE_COUNTS, dtype=torch.float32)
    return _odds(obs[:, 25:32, 0, 0], initial)


class FlipForecast(nn.Module):
    """Predict the mover's match score change for each face-down square.

    The two direct heads differ only in the ten broadcast input planes.
    Conditional predictions are averaged over the exact public flip odds.
    """

    def __init__(self, mode: str, channels: int = 176):
        super().__init__()
        if mode not in ("counts", "probabilities", "conditional"):
            raise ValueError(f"Unknown flip forecast mode {mode!r}")
        self.mode = mode
        self.register_buffer("initial", torch.tensor(INITIAL_TILE_COUNTS), persistent=False)
        self.head = nn.Sequential(
            nn.Conv2d(channels + OBS_CHANNELS + _NUM_OUTCOMES, 128, 1),
            nn.SiLU(),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, _NUM_OUTCOMES if mode == "conditional" else 1, 1),
        )

    def forward(self, feat: torch.Tensor, obs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return delta (B, 49) and by_tile (B, 10, 49), both row-major.

        Direct heads repeat their single forecast along the tile axis. Only the
        conditional head estimates separate values by tile. Unflippable squares
        and impossible conditional outcomes have zero output.
        """
        fractions = obs[:, 25:32, 0, 0]
        if self.mode == "counts":
            extra = F.pad(fractions, (0, 3))
        else:
            extra = _odds(fractions, self.initial)
        planes = extra[:, :, None, None].expand(-1, -1, *obs.shape[-2:])
        inputs = torch.cat((feat.detach(), obs, planes), dim=1).to(self.head[0].weight.dtype)
        values = self.head(inputs).float().tanh().flatten(2)
        values = values * obs[:, 1:2].flatten(2)
        if self.mode == "conditional":
            weights = extra.unsqueeze(-1)
            by_tile = values.masked_fill(weights == 0, 0)
            delta = (by_tile * weights).sum(dim=1)
        else:
            by_tile = values.expand(-1, _NUM_OUTCOMES, -1)
            delta = values[:, 0]
        return {"delta": delta, "by_tile": by_tile}


def check_probabilities(states) -> float:
    """Assert agreement with FastHalaliEngine and return the largest absolute error."""
    if not states:
        raise ValueError("Expected at least one Halali state")
    obs = torch.from_numpy(np.stack([s.encode_obs() for s in states]))
    expected = torch.zeros((len(states), _NUM_OUTCOMES), dtype=torch.float32)
    for i, state in enumerate(states):
        for tile, probability in state.get_flip_outcomes():
            expected[i, tile - 1] = probability
    actual = flip_probabilities(obs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)
    return (actual - expected).abs().max().item()


class PublicInput(nn.Module):
    """Expand the first convolution by ten planes, with no change at initialization."""

    def __init__(self, source: nn.Conv2d, mode: str):
        super().__init__()
        if mode not in ("counts", "probabilities"):
            raise ValueError(mode)
        self.mode = mode
        self.register_buffer("initial", torch.tensor(INITIAL_TILE_COUNTS), persistent=False)
        self.conv = nn.Conv2d(OBS_CHANNELS + 10, source.out_channels, source.kernel_size,
                              padding=source.padding, bias=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, :OBS_CHANNELS].copy_(source.weight)

    def forward(self, obs):
        fractions = obs[:, 25:32, 0, 0]
        if self.mode == "probabilities":
            extra = _odds(fractions, self.initial)
        else:
            extra = F.pad(fractions, (0, 3))
        expanded = extra[:, :, None, None].expand(-1, -1, *obs.shape[-2:])
        return self.conv(torch.cat((obs, expanded), dim=1))
