"""Classic Valence-Arousal dimensional emotion model (Feldmaier & Diepold, 2014).

Implements the discrete dynamical short-term frequency system and Core Affect
(Valence, Arousal) state transitions on the agent side.
"""

from typing import Any, Dict
from src.affect.sensor import SensoryObservation


class ClassicValenceArousal:
    """Valence-Arousal dimensional emotion model (Feldmaier & Diepold, 2014).

    Maintains four short-term memory frequency variables in [-1.0, 1.0]:
        - f_col: Frequency of wall collisions.
        - f_dir: Frequency of action direction changes.
        - f_goal: Frequency of goal line-of-sight visibility.
        - f_right: Frequency of distance progression away from start.

    Attributes:
        nu (float): Slope factor for collision frequency update.
        theta1 (float): Slope factor for direction change update.
        theta2 (float): Slope factor for goal-in-sight update.
        kappa (float): Slope factor for distance progression update.
        valence (float): Current Valence V(t) in [-1.0, 1.0].
        arousal (float): Current Arousal A(t) in [-1.0, 1.0].
    """

    QUADRANT_LABELS: Dict[str, str] = {
        "Q1": "Excited / Happy",
        "Q2": "Relaxed / Calm",
        "Q3": "Sad / Depressed",
        "Q4": "Anxious / Fearful",
    }

    def __init__(
        self,
        nu: float = 0.2,
        theta1: float = 0.2,
        theta2: float = 0.2,
        kappa: float = 0.15,
        init_f_col: float = 0.0,
        init_f_dir: float = 0.0,
        init_f_goal: float = 0.0,
        init_f_right: float = 0.0,
    ) -> None:
        """Initialize Valence-Arousal model parameters and initial frequencies.

        Args:
            nu (float, optional): Collision frequency slope. Defaults to 0.2.
            theta1 (float, optional): Direction change slope. Defaults to 0.2.
            theta2 (float, optional): Goal visibility slope. Defaults to 0.2.
            kappa (float, optional): Distance progression slope. Defaults to 0.15.
            init_f_col (float, optional): Initial f_col. Defaults to 0.0.
            init_f_dir (float, optional): Initial f_dir. Defaults to 0.0.
            init_f_goal (float, optional): Initial f_goal. Defaults to 0.0.
            init_f_right (float, optional): Initial f_right. Defaults to 0.0.
        """
        self.nu = float(nu)
        self.theta1 = float(theta1)
        self.theta2 = float(theta2)
        self.kappa = float(kappa)

        self.init_f_col = float(init_f_col)
        self.init_f_dir = float(init_f_dir)
        self.init_f_goal = float(init_f_goal)
        self.init_f_right = float(init_f_right)

        self.f_col = self.init_f_col
        self.f_dir = self.init_f_dir
        self.f_goal = self.init_f_goal
        self.f_right = self.init_f_right

        self.valence: float = 0.0
        self.arousal: float = 0.0

    def reset(self) -> None:
        """Reset all frequency memories and Core Affect coordinates."""
        self.f_col = self.init_f_col
        self.f_dir = self.init_f_dir
        self.f_goal = self.init_f_goal
        self.f_right = self.init_f_right
        self.valence = 0.0
        self.arousal = 0.0

    def get_quadrant(self) -> str:
        """Return the active emotional quadrant ('Q1', 'Q2', 'Q3', or 'Q4')."""
        if self.valence >= 0.0:
            return "Q1" if self.arousal >= 0.0 else "Q2"
        return "Q4" if self.arousal >= 0.0 else "Q3"

    def get_quadrant_label(self) -> str:
        """Return human-readable psychological label for the active quadrant."""
        return self.QUADRANT_LABELS[self.get_quadrant()]

    def update_from_observation(self, obs: SensoryObservation) -> Dict[str, Any]:
        """Update affect state directly from a SensoryObservation object.

        Args:
            obs (SensoryObservation): Perceived sensory cues for the step.

        Returns:
            Dict[str, Any]: Updated affect state snapshot dictionary.
        """
        return self.update(
            collision=obs.collision,
            dir_changed=obs.dir_changed,
            goal_in_sight=obs.goal_in_sight,
            distance_increasing=obs.distance_increasing,
        )

    def update(
        self,
        collision: bool,
        dir_changed: bool,
        goal_in_sight: bool,
        distance_increasing: bool,
    ) -> Dict[str, Any]:
        """Update discrete dynamical frequencies and compute Core Affect (V, A).

        Args:
            collision (bool): Wall collision indicator.
            dir_changed (bool): Direction change indicator.
            goal_in_sight (bool): Unblocked goal line-of-sight indicator.
            distance_increasing (bool): Distance from start increasing indicator.

        Returns:
            Dict[str, Any]: Updated valence, arousal, quadrant, and frequencies.
        """
        target_col = 1.0 if collision else -1.0
        self.f_col += (target_col - self.f_col) * self.nu

        target_dir = 1.0 if dir_changed else -1.0
        self.f_dir += (target_dir - self.f_dir) * self.theta1

        target_goal = 1.0 if goal_in_sight else -1.0
        self.f_goal += (target_goal - self.f_goal) * self.theta2

        target_right = 1.0 if distance_increasing else -1.0
        self.f_right += (target_right - self.f_right) * self.kappa

        if goal_in_sight:
            self.arousal = (self.f_dir + self.f_col + self.f_goal) / 3.0
        else:
            self.arousal = (self.f_dir + self.f_col) / 2.0

        self.valence = (self.f_goal + self.f_right) / 2.0
        return self.get_state_dict(goal_in_sight=goal_in_sight)

    def get_state_dict(self, goal_in_sight: bool = False) -> Dict[str, Any]:
        """Export current affective state and frequencies as a dictionary."""
        return {
            "valence": self.valence,
            "arousal": self.arousal,
            "quadrant": self.get_quadrant(),
            "quadrant_label": self.get_quadrant_label(),
            "f_col": self.f_col,
            "f_dir": self.f_dir,
            "f_goal": self.f_goal,
            "f_right": self.f_right,
            "goal_in_sight": goal_in_sight,
        }
