"""Unified 2D GridWorld environment for reinforcement learning simulations.

Provides pure, objective grid navigation mechanics, deterministic transition
dynamics, coordinate-state mappings, and collision detection shared across
experimental configurations.
"""

from typing import Any, Dict, List, Optional, Tuple


class GridWorld:
    """Unified 2D GridWorld navigation environment.

    Represents a rectangular grid where an agent navigates from a start coordinate
    to a goal coordinate while avoiding wall obstacles. Contains purely physical
    environment dynamics decoupled from agent-internal emotion models.

    Actions:
        0: UP    (-1,  0)
        1: DOWN  ( 1,  0)
        2: LEFT  ( 0, -1)
        3: RIGHT ( 0,  1)

    Attributes:
        height (int): Grid height (number of rows).
        width (int): Grid width (number of columns).
        grid (List[List[int]]): 2D grid matrix (0 for path, 1 for wall).
        start_pos (Tuple[int, int]): Starting (row, col) coordinate.
        goal_pos (Tuple[int, int]): Target goal (row, col) coordinate.
        agent_pos (Tuple[int, int]): Current (row, col) coordinate of the agent.
        step_reward (float): Reward received on a normal non-goal step.
        goal_reward (float): Reward received upon reaching the goal.
        collision_reward (float): Penalty received upon colliding with a wall or boundary.
        max_steps (int): Maximum steps allowed per episode before truncation.
        current_step (int): Step counter within the current episode.
        total_episodes (int): Total number of episodes started so far.
    """

    ACTIONS: Dict[int, Tuple[int, int]] = {
        0: (-1, 0),  # UP
        1: (1, 0),   # DOWN
        2: (0, -1),  # LEFT
        3: (0, 1),   # RIGHT
    }

    ACTION_NAMES: Dict[int, str] = {
        0: "UP",
        1: "DOWN",
        2: "LEFT",
        3: "RIGHT",
    }

    def __init__(
        self,
        grid: List[List[int]],
        start_pos: Tuple[int, int],
        goal_pos: Tuple[int, int],
        step_reward: float = -0.1,
        goal_reward: float = 100.0,
        collision_reward: Optional[float] = None,
        max_steps: int = 2000,
        wall_value: int = 1,
        path_value: int = 0,
    ) -> None:
        """Initialize the GridWorld environment.

        Args:
            grid (List[List[int]]): 2D grid matrix.
            start_pos (Tuple[int, int]): Start coordinate (row, col).
            goal_pos (Tuple[int, int]): Goal coordinate (row, col).
            step_reward (float, optional): Normal step reward. Defaults to -0.1.
            goal_reward (float, optional): Terminal goal reward. Defaults to 100.0.
            collision_reward (Optional[float], optional): Wall/boundary collision penalty.
                Defaults to step_reward if None.
            max_steps (int, optional): Episode step limit. Defaults to 2000.
            wall_value (int, optional): Integer representing an obstacle cell. Defaults to 1.
            path_value (int, optional): Integer representing a free path cell. Defaults to 0.

        Raises:
            ValueError: If grid is empty or start_pos/goal_pos lies on a wall cell.
        """
        if not grid or not grid[0]:
            raise ValueError("GridWorld requires a non-empty 2D grid.")

        self.height = len(grid)
        self.width = len(grid[0])
        self.grid = [row[:] for row in grid]
        self.start_pos = start_pos
        self.goal_pos = goal_pos
        self.step_reward = float(step_reward)
        self.goal_reward = float(goal_reward)
        self.collision_reward = (
            float(collision_reward) if collision_reward is not None else self.step_reward
        )
        self.max_steps = int(max_steps)
        self.wall_value = wall_value
        self.path_value = path_value

        if not self.is_valid_position(*start_pos):
            raise ValueError(f"Start position {start_pos} must be within bounds and not a wall.")
        if not self.is_valid_position(*goal_pos):
            raise ValueError(f"Goal position {goal_pos} must be within bounds and not a wall.")

        self.agent_pos: Tuple[int, int] = start_pos
        self.current_step: int = 0
        self.total_episodes: int = 0

    @property
    def num_states(self) -> int:
        """Total number of discrete states in the grid (height * width)."""
        return self.height * self.width

    @property
    def num_actions(self) -> int:
        """Total number of discrete actions available (4)."""
        return len(self.ACTIONS)

    def coord_to_state(self, coord: Tuple[int, int]) -> int:
        """Convert a 2D coordinate (row, col) to a 1D discrete state index.

        Args:
            coord (Tuple[int, int]): (row, col) coordinate.

        Returns:
            int: Flattened integer state index.
        """
        return coord[0] * self.width + coord[1]

    def state_to_coord(self, state: int) -> Tuple[int, int]:
        """Convert a 1D discrete state index back to (row, col) coordinates.

        Args:
            state (int): Flattened integer state index.

        Returns:
            Tuple[int, int]: Corresponding (row, col) coordinate.
        """
        return (state // self.width, state % self.width)

    def is_valid_position(self, row: int, col: int) -> bool:
        """Check whether a coordinate is inside grid bounds and not an obstacle.

        Args:
            row (int): Row index.
            col (int): Column index.

        Returns:
            bool: True if traversable, False if out of bounds or a wall.
        """
        if 0 <= row < self.height and 0 <= col < self.width:
            return self.grid[row][col] != self.wall_value
        return False

    def get_open_cells(self) -> List[Tuple[int, int]]:
        """Return all traversable (row, col) cells sorted in ascending order.

        Returns:
            List[Tuple[int, int]]: Sorted list of open cell coordinates.
        """
        return [
            (r, c)
            for r in range(self.height)
            for c in range(self.width)
            if self.grid[r][c] != self.wall_value
        ]

    def reset(self, seed: Optional[int] = None) -> Tuple[int, Dict[str, Any]]:
        """Reset the environment to the start state for a new episode.

        Args:
            seed (Optional[int], optional): Optional episode seed. Defaults to None.

        Returns:
            Tuple[int, Dict[str, Any]]: Initial discrete state index and info dictionary.
        """
        _ = seed
        self.agent_pos = self.start_pos
        self.current_step = 0
        self.total_episodes += 1
        initial_state = self.coord_to_state(self.agent_pos)
        info: Dict[str, Any] = {
            "coord": self.agent_pos,
            "step": self.current_step,
            "total_episodes": self.total_episodes,
            "collision": False,
        }
        return initial_state, info

    def step(self, action: int) -> Tuple[int, float, bool, bool, Dict[str, Any]]:
        """Execute one deterministic physical transition in the grid.

        Args:
            action (int): Action index (0: UP, 1: DOWN, 2: LEFT, 3: RIGHT).

        Returns:
            Tuple[int, float, bool, bool, Dict[str, Any]]:
                (next_state, reward, terminated, truncated, info).

        Raises:
            ValueError: If action is not a valid action index.
        """
        if action not in self.ACTIONS:
            raise ValueError(
                f"Invalid action {action}. Expected one of {list(self.ACTIONS.keys())}."
            )

        self.current_step += 1
        dr, dc = self.ACTIONS[action]
        target_r = self.agent_pos[0] + dr
        target_c = self.agent_pos[1] + dc

        collision = False
        if self.is_valid_position(target_r, target_c):
            self.agent_pos = (target_r, target_c)
        else:
            collision = True

        terminated = self.agent_pos == self.goal_pos
        truncated = (self.current_step >= self.max_steps) and not terminated

        if terminated:
            reward = self.goal_reward
        elif collision:
            reward = self.collision_reward
        else:
            reward = self.step_reward

        next_state = self.coord_to_state(self.agent_pos)
        info: Dict[str, Any] = {
            "coord": self.agent_pos,
            "target_coord": (target_r, target_c),
            "action": action,
            "action_name": self.ACTION_NAMES[action],
            "collision": collision,
            "step": self.current_step,
        }
        return next_state, reward, terminated, truncated, info
