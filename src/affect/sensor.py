"""Agent-side sensory perception module for affective appraisal.

Extracts environmental cues (wall collisions, action direction changes,
Bresenham line-of-sight to goal, and Euclidean distance progression from start)
from the agent's perspective without coupling emotion logic into GridWorld.
"""

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple
from src.maze.validation import MazeAnalyzer


@dataclass(frozen=True)
class SensoryObservation:
    """Sensory cues perceived by the agent on a single step (collision, dir_changed, goal_in_sight, distance_increasing, dist_to_start)."""

    collision: bool
    dir_changed: bool
    goal_in_sight: bool
    distance_increasing: bool
    dist_to_start: float


class AffectiveSensor:
    """Agent-side perception sensor tracking navigation cues for emotion appraisal.

    Attributes:
        grid (List[List[int]]): Observed 2D layout matrix.
        start_pos (Tuple[int, int]): Episode starting coordinate.
        goal_pos (Tuple[int, int]): Target goal coordinate.
        wall_value (int): Obstacle cell identifier.
    """

    def __init__(
        self,
        grid: List[List[int]],
        start_pos: Tuple[int, int],
        goal_pos: Tuple[int, int],
        wall_value: int = 1,
    ) -> None:
        """Initialize AffectiveSensor for a maze layout.

        Args:
            grid (List[List[int]]): 2D grid matrix.
            start_pos (Tuple[int, int]): Start coordinate (row, col).
            goal_pos (Tuple[int, int]): Goal coordinate (row, col).
            wall_value (int, optional): Obstacle identifier. Defaults to 1.
        """
        self.grid = grid
        self.start_pos = start_pos
        self.goal_pos = goal_pos
        self.wall_value = wall_value

        self._last_action: Optional[int] = None
        self._prev_dist_to_start: float = 0.0

    def reset(self) -> bool:
        """Reset short-term sensory memory at the beginning of an episode.

        Returns:
            bool: Whether the goal is initially in line of sight from start_pos.
        """
        self._last_action = None
        self._prev_dist_to_start = 0.0
        return MazeAnalyzer.has_line_of_sight(
            self.grid, self.start_pos, self.goal_pos, self.wall_value
        )

    def observe(
        self,
        agent_pos: Tuple[int, int],
        action: int,
        collision: bool,
    ) -> SensoryObservation:
        """Observe sensory signals resulting from an agent's step.

        Args:
            agent_pos (Tuple[int, int]): Resulting agent coordinate after the step.
            action (int): Executed action index.
            collision (bool): Whether a physical collision occurred on this step.

        Returns:
            SensoryObservation: Computed sensory cues for affective evaluation.
        """
        dir_changed = self._last_action is not None and action != self._last_action
        self._last_action = action

        goal_in_sight = MazeAnalyzer.has_line_of_sight(
            self.grid, agent_pos, self.goal_pos, self.wall_value
        )

        curr_dist = math.hypot(
            agent_pos[0] - self.start_pos[0],
            agent_pos[1] - self.start_pos[1],
        )
        distance_increasing = curr_dist > self._prev_dist_to_start
        self._prev_dist_to_start = curr_dist

        return SensoryObservation(
            collision=collision,
            dir_changed=dir_changed,
            goal_in_sight=goal_in_sight,
            distance_increasing=distance_increasing,
            dist_to_start=curr_dist,
        )
