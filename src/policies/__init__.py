"""Exploration policies package and PolicyFactory."""

from typing import Any, Dict, Optional
from src.policies.base import BasePolicy
from src.policies.epsilon_greedy import EpsilonGreedyPolicy


class PolicyFactory:
    """Factory class for constructing exploration policies from configuration."""

    @staticmethod
    def create(
        exploration_cfg: Dict[str, Any],
        seed: Optional[int] = None,
    ) -> BasePolicy:
        """Instantiate an exploration policy from configuration dictionary.

        Args:
            exploration_cfg (Dict[str, Any]): Section [exploration] parameters.
            seed (Optional[int], optional): Random seed. Defaults to None.

        Returns:
            BasePolicy: Configured concrete policy object.

        Raises:
            ValueError: If requested strategy is unsupported.
        """
        strategy = str(exploration_cfg.get("strategy", "epsilon_greedy")).strip().lower()
        mode = str(exploration_cfg.get("mode", "static")).strip().lower()

        if strategy in ("epsilon_greedy", "eps_greedy", "epsilon"):
            epsilon = float(exploration_cfg.get("epsilon", 0.1))
            epsilon_init = float(exploration_cfg.get("epsilon_init", 1.0))
            epsilon_min = float(exploration_cfg.get("epsilon_min", 0.01))
            decay_rate = float(
                exploration_cfg.get("epsilon_decay", exploration_cfg.get("decay_rate", 0.95))
            )
            return EpsilonGreedyPolicy(
                mode=mode,
                epsilon=epsilon,
                epsilon_init=epsilon_init,
                epsilon_min=epsilon_min,
                decay_rate=decay_rate,
                seed=seed,
            )

        raise ValueError(
            f"Unknown exploration strategy '{strategy}'. Supported strategies: 'epsilon_greedy'."
        )


__all__ = ["BasePolicy", "EpsilonGreedyPolicy", "PolicyFactory"]
