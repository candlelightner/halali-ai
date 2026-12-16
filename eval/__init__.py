"""Evaluation harness, behavioral telemetry, and Elo rating tools for Halali."""

from eval.arena import (
    GameTelemetry,
    MatchupSummary,
    fit_bradley_terry_elo,
    play_duplicate_match,
    play_game,
    run_round_robin,
    run_self_play_balance,
)

__all__ = [
    "GameTelemetry",
    "MatchupSummary",
    "fit_bradley_terry_elo",
    "play_duplicate_match",
    "play_game",
    "run_round_robin",
    "run_self_play_balance",
]
