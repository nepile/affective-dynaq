"""Epsilon-Greedy exploration policy implementation."""

from __future__ import annotations

import random
from typing import Optional, TYPE_CHECKING
from src.policies.base import BasePolicy

if TYPE_CHECKING:
    from src.agent.q_table import QTable


class EpsilonGreedyPolicy(BasePolicy):
    """Epsilon-Greedy exploration strategy supporting static, decay, and affective modes.

    Attributes:
        epsilon (float): Current exploration probability in [0.0, 1.0].
        static_epsilon (float): Constant epsilon for 'static' mode.
        epsilon_init (float): Starting epsilon for 'exponential_decay' mode.
        epsilon_min (float): Lower bound for decaying epsilon.
        decay_rate (float): Multiplicative decay factor per episode.
    """

    def __init__(
        self,
        mode: str = "static",
        epsilon: float = 0.1,
        epsilon_init: float = 1.0,
        epsilon_min: float = 0.01,
        decay_rate: float = 0.95,
        seed: Optional[int] = None,
    ) -> None:
        """Initialize EpsilonGreedyPolicy.

        Args:
            mode (str, optional): Policy schedule mode. Defaults to "static".
            epsilon (float, optional): Constant epsilon for static mode. Defaults to 0.1.
            epsilon_init (float, optional): Initial epsilon for decay. Defaults to 1.0.
            epsilon_min (float, optional): Minimum epsilon for decay. Defaults to 0.01.
            decay_rate (float, optional): Decay multiplier per episode. Defaults to 0.95.
            seed (Optional[int], optional): Random seed. Defaults to None.

        Raises:
            ValueError: If epsilon bounds or decay_rate are invalid.
        """
        super().__init__(mode=mode)

        self.static_epsilon = float(epsilon)
        self.epsilon_init = float(epsilon_init)
        self.epsilon_min = float(epsilon_min)
        self.decay_rate = float(decay_rate)
        self.rng = random.Random(seed)

        if not (0.0 <= self.static_epsilon <= 1.0):
            raise ValueError(f"Static epsilon must be in [0, 1], got {self.static_epsilon}.")
        if not (0.0 <= self.epsilon_min <= self.epsilon_init <= 1.0):
            raise ValueError(
                f"Epsilon bounds must satisfy 0 <= epsilon_min ({self.epsilon_min}) "
                f"<= epsilon_init ({self.epsilon_init}) <= 1.0."
            )
        if not (0.0 < self.decay_rate <= 1.0):
            raise ValueError(f"decay_rate must be in (0, 1], got {self.decay_rate}.")

        self.epsilon = (
            self.epsilon_init if self.mode == "exponential_decay" else self.static_epsilon
        )

    def select_action(
        self,
        state: int,
        q_table: QTable,
        num_actions: int,
    ) -> int:
        """Select a random action with probability epsilon, otherwise greedy action."""
        if self.rng.random() < self.epsilon:
            return self.rng.randint(0, num_actions - 1)
        return q_table.get_best_action(state, rng=self.rng)

    def decay_episode(self, episode: int) -> None:
        """Apply exponential decay at the end of an episode when in decay mode."""
        if self.mode == "exponential_decay":
            self.epsilon = max(
                self.epsilon_min,
                self.epsilon_init * (self.decay_rate ** (episode - 1)),
            )

    def update_affect(self, valence: float, arousal: float) -> None:
        """Hook for Valence-Arousal exploration modulation in 'adaptive_va' mode."""
        if self.mode == "adaptive_va":
            _ = (valence, arousal)

    def reset(self) -> None:
        """Restore epsilon to its initial value for a new independent seed."""
        self.epsilon = (
            self.epsilon_init if self.mode == "exponential_decay" else self.static_epsilon
        )

    def get_param_value(self) -> float:
        """Return current epsilon value."""
        return self.epsilon
