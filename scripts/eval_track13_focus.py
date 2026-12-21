"""Fresh duplicate-board comparison of tactical and phase-based simulation budgets."""
import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from halali.constants import NUM_SQUARES
from scripts.eval_track13 import Player, configuration, run_matches


class FocusPlayer(Player):
    def __init__(self, name, search, cfg):
        super().__init__(name, search, cfg)
        self.focused = name == "focused"
        self.adaptive = self.adaptive or self.focused
        self.gap = cfg["focus"]["max_visit_gap"]
        self.reasons = Counter()
        self.extra_by_phase = Counter()

    def search_limits(self, states, stages, banks):
        if not self.focused:
            return super().search_limits(states, stages, banks)

        probe, base, extra = (self.schedule[k] for k in ("opening", "base", "late"))
        # The arena checks these ceilings against each game's credit before search.
        # The callback can only reduce them, and keeps the actual counts for reporting.
        limits, choices = [], []
        for state, stage, bank in zip(states, stages, banks):
            if stage == "opening":
                self.reasons["opening"] += 1
                choices.append(None)
                limits.append(probe)
                continue
            legal = state.get_legal_actions()
            if len(legal) == 1:
                self.reasons["forced"] += 1
                choices.append(None)
                limits.append(probe)
                continue
            reserve = self.schedule["reserve"] if stage == "middle" else 0
            choices.append(legal)
            limits.append(extra if bank >= reserve + extra - base else base)

        if max(limits) == probe:
            return limits, {}

        def decide(policies):
            for i, legal in enumerate(choices):
                if legal is None:
                    continue
                # Both probe sizes are powers of two, so visit fractions are exact.
                visits = np.rint(policies[i, legal] * probe).astype(np.int32)
                first, second = np.argsort(-visits, kind="stable")[:2]
                if legal[first] < NUM_SQUARES and legal[second] < NUM_SQUARES:
                    limits[i] = probe
                    self.reasons["two_flips"] += 1
                elif visits[second] > 0 and visits[first] - visits[second] <= self.gap:
                    if limits[i] == extra:
                        self.reasons["extra"] += 1
                        self.extra_by_phase[stages[i]] += 1
                    else:
                        self.reasons["close_without_credit"] += 1
                else:
                    limits[i] = base
                    self.reasons["ordinary"] += 1
            return np.asarray(limits)

        return limits, dict(budget_step=probe, budget_callback=decide)

    def report(self, records):
        result = super().report(records)
        if self.focused:
            if sum(self.reasons.values()) != self.total["moves"]:
                raise RuntimeError("Missing or repeated focus decisions")
            result["focus"] = dict(reasons=dict(self.reasons), extra_decisions=self.reasons["extra"],
                                   extra_by_phase=dict(self.extra_by_phase))
        return result


def run(smoke):
    cfg = configuration(smoke)
    cfg.update(seed=13_699_001 if smoke else 13_600_001,
               networks=dict(parent="parent", adaptive="parent", focused="parent"),
               focus=dict(max_visit_gap=1 if smoke else 6,
                          rule="Opening and forced moves stop at probe. Otherwise rank legal actions by "
                               "visits then ascending ID. Two flips stop at probe. Close pairs with both "
                               "visited and a non-flip get the full late budget when affordable, keeping "
                               "the middle reserve. All remaining decisions get the base budget."))
    path = ROOT / ("logs/track13_focus_smoke.json" if smoke else "experiments/track13_focus.json")
    plan = [("focused", "parent"), ("adaptive", "parent"), ("focused", "adaptive")]
    run_matches(cfg, path, plan, [("focused", "adaptive")], player_type=FocusPlayer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args().smoke)
