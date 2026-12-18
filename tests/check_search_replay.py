"""Run from the repo root on Colab with python -m tests.check_search_replay or via PYTHONPATH=."""
import time

import numpy as np
import torch

from halali.fast_engine import FastHalaliEngine
from scripts.benchmark_graphs import wrap_models
from scripts.run_track8_matched import MatchedLeague, configuration
from scripts.search_replay import SearchReplay


def main():
    trainer = MatchedLeague(configuration("capped", False))
    search = trainer.searcher
    model = trainer.model.eval().requires_grad_(False)
    search.model = wrap_models({"net": model})["net"]
    replay = SearchReplay(model, trainer.device, search.score_weight)
    boards = []
    rng = np.random.default_rng(99822)
    for i in range(211):
        game = FastHalaliEngine(seed=991900 + i)
        for _ in range(25 + i % 60):
            if game.done:
                break
            game.step(int(rng.choice(game.get_legal_actions())))
        if game.done:
            game = FastHalaliEngine(seed=903100 + i)
        boards.append(game.to_belief_state())

    def run(n, evaluator):
        search.puct_evaluator = evaluator
        return search.search_puct_batch(boards[:n], 64, np.random.default_rng(42), add_noise=True)

    for size in (1, 8, 86, 211):
        expected = run(size, None)
        for evaluator in (None, replay, None):
            run(size, evaluator)
            times = []
            for _ in range(3):
                start = time.perf_counter()
                result = run(size, evaluator)
                times.append(time.perf_counter() - start)
                for x, y in zip(result, expected):
                    np.testing.assert_array_equal(x, y)
            print(size, "packed" if evaluator else "ordinary graph", np.median(times))

    with torch.no_grad():
        next(model.parameters()).add_(0.01)
    replay.refresh()
    for size in (1, 8, 86, 211):
        for x, y in zip(run(size, replay), run(size, None)):
            np.testing.assert_array_equal(x, y)
    print("Refresh passed")


if __name__ == "__main__":
    main()
