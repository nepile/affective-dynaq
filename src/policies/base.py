"""Abstract base interface for reinforcement learning exploration policies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.agent.q_table import QTable


class BasePolicy(ABC):
    """Abstract base class for action-selection exploration policies.

    Attributes:
        mode (str): Operating schedule mode ('static', 'exponential_decay', or 'adaptive_va').
    """

    VALID_MODES = {"static", "exponential_decay", "adaptive_va"}

    def __init__(self, mode: str = "static") -> None:
        """Initialize the exploration policy mode.

        Args:
            mode (str, optional): Policy mode. Defaults to "static".

        Raises:
            ValueError: If mode is not supported.
        """
        mode_clean = mode.strip().lower()
        if mode_clean not in self.VALID_MODES:
            raise ValueError(
                f"Invalid policy mode '{mode}'. Expected one of {sorted(self.VALID_MODES)}."
            )
        self.mode = mode_clean

    @abstractmethod
    def select_action(
        self,
        state: int,
        q_table: QTable,
        num_actions: int,
    ) -> int:
        """Select an action given the current state and Q-table."""

    @abstractmethod
    def decay_episode(self, episode: int) -> None:
        """Update exploration parameters at the end of an episode."""

    @abstractmethod
    def update_affect(self, valence: float, arousal: float) -> None:
        """Modulate exploration parameters using Core Affect (Valence, Arousal)."""

    @abstractmethod
    def reset(self) -> None:
        """Reset exploration parameters to initial values for an independent seed."""

    @abstractmethod
    def get_param_value(self) -> float:
        """Return the active primary exploration parameter value (e.g., epsilon)."""
