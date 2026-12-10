"""Tabular Dyna-Q reinforcement learning agent with optional affective perception.

Composes QTable, DynaModel, BasePolicy, and optional agent-side AffectiveSensor
+ ClassicValenceArousal modules under a clean object-oriented design.
"""

import random
from typing import Any, Dict, Optional, Tuple
from src.affect.sensor import AffectiveSensor
from src.affect.va_classic import ClassicValenceArousal
from src.agent.planning import DynaModel
from src.agent.q_table import QTable
from src.policies.base import BasePolicy
from src.policies.epsilon_greedy import EpsilonGreedyPolicy


class DynaQAgent:
    """Tabular Dyna-Q agent combining direct RL, model learning, planning, and affect.

    Attributes:
        num_states (int): Number of discrete environment states.
        num_actions (int): Number of discrete actions.
        alpha (float): Current effective learning rate.
        alpha_mode (str): Learning rate mode ('static', 'exponential_decay', 'adaptive_va').
        gamma (float): Discount factor.
        planning_steps (int): Simulated planning steps executed per real step.
        policy (BasePolicy): Action-selection exploration policy.
        q_table (QTable): Tabular state-action value function Q(s, a).
        model (DynaModel): Learned deterministic transition model.
        sensor (Optional[AffectiveSensor]): Agent-side sensory perception module.
        affect_model (Optional[ClassicValenceArousal]): Agent-side Valence-Arousal model.
    """

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        alpha: float = 0.01,
        alpha_mode: str = "static",
        alpha_init: float = 0.1,
        alpha_min: float = 0.005,
        alpha_decay: float = 0.95,
        gamma: float = 0.95,
        planning_steps: int = 50,
        policy: Optional[BasePolicy] = None,
        sensor: Optional[AffectiveSensor] = None,
        affect_model: Optional[ClassicValenceArousal] = None,
        bias_reward_with_affect: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        """Initialize the DynaQAgent and its composed modules.

        Args:
            num_states (int): Total discrete states.
            num_actions (int): Total discrete actions.
            alpha (float, optional): Static learning rate. Defaults to 0.01.
            alpha_mode (str, optional): Learning rate schedule mode. Defaults to "static".
            alpha_init (float, optional): Initial alpha for decay. Defaults to 0.1.
            alpha_min (float, optional): Floor alpha for decay. Defaults to 0.005.
            alpha_decay (float, optional): Decay multiplier per episode. Defaults to 0.95.
            gamma (float, optional): Discount factor. Defaults to 0.95.
            planning_steps (int, optional): Planning steps per step. Defaults to 50.
            policy (Optional[BasePolicy], optional): Exploration policy object.
            sensor (Optional[AffectiveSensor], optional): Agent-side sensory observer.
            affect_model (Optional[ClassicValenceArousal], optional): Valence-Arousal model.
            bias_reward_with_affect (bool, optional): Optional positive-valence reward bias.
            seed (Optional[int], optional): Random seed. Defaults to None.
        """
        self.num_states = int(num_states)
        self.num_actions = int(num_actions)
        self.gamma = float(gamma)
        self.planning_steps = int(planning_steps)

        self.alpha_mode = alpha_mode.strip().lower()
        self.static_alpha = float(alpha)
        self.alpha_init = float(alpha_init)
        self.alpha_min = float(alpha_min)
        self.alpha_decay = float(alpha_decay)
        self.alpha = (
            self.alpha_init if self.alpha_mode == "exponential_decay" else self.static_alpha
        )

        self.rng = random.Random(seed)
        self.q_table = QTable(self.num_states, self.num_actions)
        self.model = DynaModel()
        self.policy = (
            policy
            if policy is not None
            else EpsilonGreedyPolicy(mode="static", epsilon=0.1, seed=seed)
        )

        self.sensor = sensor
        self.affect_model = affect_model
        self.bias_reward_with_affect = bool(bias_reward_with_affect)
        self.last_updated_state: Optional[int] = None

    @property
    def epsilon(self) -> float:
        """Active exploration parameter from the composed policy."""
        return self.policy.get_param_value()

    @property
    def has_affect(self) -> bool:
        """Whether agent-side affective monitoring is active."""
        return self.sensor is not None and self.affect_model is not None

    def start_episode(self) -> Dict[str, Any]:
        """Reset short-term episodic sensory & affective memory (preserving Q-table).

        Returns:
            Dict[str, Any]: Initial affective snapshot if enabled, otherwise empty dict.
        """
        if self.sensor is not None and self.affect_model is not None:
            goal_in_sight = self.sensor.reset()
            self.affect_model.reset()
            return self.affect_model.get_state_dict(goal_in_sight=goal_in_sight)
        return {}

    def select_action(self, state: int) -> int:
        """Choose an action using the agent's exploration policy."""
        return self.policy.select_action(state, self.q_table, self.num_actions)

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
    ) -> None:
        """Perform direct Q-learning update, model update, and simulated planning."""
        self.last_updated_state = state
        current_q = self.q_table.get(state, action)
        max_next_q = 0.0 if terminated else max(self.q_table.get_action_values(next_state))
        td_target = reward + self.gamma * max_next_q
        new_q = current_q + self.alpha * (td_target - current_q)
        self.q_table.set(state, action, new_q)

        self.model.update(state, action, reward, next_state)

        if self.planning_steps > 0:
            self.model.plan(
                q_table=self.q_table,
                planning_steps=self.planning_steps,
                alpha=self.alpha,
                gamma=self.gamma,
                rng=self.rng,
            )

    def perceive_and_learn(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
        agent_pos: Tuple[int, int],
        collision: bool,
    ) -> Dict[str, Any]:
        """Perceive sensory cues (if affective), update affect, and learn from transition.

        Args:
            state (int): Origin state index.
            action (int): Executed action index.
            reward (float): Objective environment reward.
            next_state (int): Resulting state index.
            terminated (bool): Whether goal was reached.
            agent_pos (Tuple[int, int]): Resulting coordinate in GridWorld.
            collision (bool): Whether a physical collision occurred.

        Returns:
            Dict[str, Any]: Affective metrics snapshot if enabled, else empty dict.
        """
        affect_snapshot: Dict[str, Any] = {}
        effective_reward = reward

        if self.sensor is not None and self.affect_model is not None:
            observation = self.sensor.observe(
                agent_pos=agent_pos,
                action=action,
                collision=collision,
            )
            affect_snapshot = self.affect_model.update_from_observation(observation)
            affect_snapshot.update({
                "dir_changed": observation.dir_changed,
                "dist_increasing": observation.distance_increasing,
                "dist_to_start": observation.dist_to_start,
            })
            self.update_affect(
                affect_snapshot["valence"],
                affect_snapshot["arousal"],
            )
            if (
                self.bias_reward_with_affect
                and not terminated
                and self.affect_model.valence > 0.0
            ):
                effective_reward = 0.0

        self.update(
            state=state,
            action=action,
            reward=effective_reward,
            next_state=next_state,
            terminated=terminated,
        )
        return affect_snapshot

    def decay_episode(self, episode: int) -> None:
        """Update episode-based decay schedules for policy and learning rate."""
        self.policy.decay_episode(episode)
        if self.alpha_mode == "exponential_decay":
            self.alpha = max(
                self.alpha_min,
                self.alpha_init * (self.alpha_decay ** (episode - 1)),
            )

    def update_affect(self, valence: float, arousal: float) -> None:
        """Propagate Core Affect coordinates (Valence, Arousal) to adaptive schedules."""
        self.policy.update_affect(valence, arousal)

    def reset(self) -> None:
        """Reset all learned knowledge, policy schedules, and affective states."""
        self.q_table.reset()
        self.model.reset()
        self.last_updated_state = None
        self.alpha = (
            self.alpha_init if self.alpha_mode == "exponential_decay" else self.static_alpha
        )
        self.policy.reset()
        if self.sensor is not None:
            self.sensor.reset()
        if self.affect_model is not None:
            self.affect_model.reset()
