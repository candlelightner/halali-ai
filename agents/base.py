"""Abstract base class for Halali agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np

from halali.fast_engine import FastHalaliEngine


class Agent(ABC):
    """Base interface for all Halali agents.

    Agents receive ONLY a public belief-mode state (`state.belief_mode == True`,
    with `hidden_board` zeroed out) and must never attempt to access hidden tiles.
    """

    name: str = "BaseAgent"

    @abstractmethod
    def select_action(self, state: FastHalaliEngine, rng: np.random.Generator) -> int:
        """Choose a legal action_id in 0..1420 given public Markov state."""
        raise NotImplementedError

    def reset(self) -> None:
        """Optional hook called at the start of each game."""
        return None
