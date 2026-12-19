"""Numerical checks for interpreting the optional final-margin distribution."""
import pytest
import torch

from models.networks import DistributionSearch, MAX_MARGIN, MARGIN_BINS, margin_forecast


def test_margin_forecast():
    values = torch.tensor([-MAX_MARGIN, -21, -20, -19, 0, MAX_MARGIN])
    logits = torch.full((len(values), MARGIN_BINS), -torch.inf)
    logits[torch.arange(len(values)), values + MAX_MARGIN] = 0
    forecast = margin_forecast(logits)
    torch.testing.assert_close(forecast["mean_points"], values.float())
    torch.testing.assert_close(forecast["p_behind_20_plus"], (values <= -20).float())
    for key in ("p10_points", "p90_points"):
        torch.testing.assert_close(forecast[key], values)
    with pytest.raises(ValueError):
        margin_forecast(logits[:, 1:])


def test_distribution_search():
    class Fixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.full((1, MARGIN_BINS), -torch.inf))
            with torch.no_grad():
                self.logits[0, [MAX_MARGIN - 10, MAX_MARGIN + 60]] = 0

        def forward(self, obs):
            return dict(margin_logits=self.logits, wdl_logits=obs, score_diff=obs[:, 0])

    obs = torch.tensor([[.3, .1, .6]])
    out = DistributionSearch(Fixed())(obs)
    torch.testing.assert_close(obs, out["wdl_logits"])
    utility = torch.tanh(torch.tensor([-10., 60.]) / 30).mean()
    torch.testing.assert_close(out["score_diff"].tanh(), utility.view(1))
    forecast = margin_forecast(out["margin_logits"])
    assert forecast["p10_points"].item() == -10
    assert forecast["p90_points"].item() == 60
    assert forecast["mean_points"].item() == 25
