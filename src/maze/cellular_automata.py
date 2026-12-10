"""Cellular Automata maze and organic obstacle cluster generator."""

import random
from typing import List, Optional
from src.maze.base import BaseMazeGenerator
from src.maze.validation import MazeAnalyzer


class CellularAutomataMazeGenerator(BaseMazeGenerator):
    """2D Cellular Automata procedural maze generator.

    Generates organic obstacle clusters without artificial outer wall enclosures
    and fills disconnected open pockets so the traversable space is unified.

    Attributes:
        initial_wall_prob (float): Initial random obstacle density in [0.0, 1.0].
        iterations (int): Number of CA smoothing iterations.
        survive_thresh (int): Minimum Moore wall neighbors for an obstacle to survive.
        birth_thresh (int): Minimum Moore wall neighbors for a path cell to become wall.
        fill_small_components (bool): Whether to fill disconnected open pockets.
    """

    def __init__(
        self,
        height: int,
        width: int,
        initial_wall_prob: float = 0.42,
        iterations: int = 2,
        survive_thresh: int = 3,
        birth_thresh: int = 5,
        wall_value: int = 1,
        path_value: int = 0,
        fill_small_components: bool = True,
    ) -> None:
        """Initialize CellularAutomataMazeGenerator.

        Args:
            height (int): Grid height (>= 3).
            width (int): Grid width (>= 3).
            initial_wall_prob (float, optional): Initial obstacle probability. Defaults to 0.42.
            iterations (int, optional): Smoothing iterations. Defaults to 2.
            survive_thresh (int, optional): Wall survival threshold. Defaults to 3.
            birth_thresh (int, optional): Wall birth threshold. Defaults to 5.
            wall_value (int, optional): Obstacle cell value. Defaults to 1.
            path_value (int, optional): Open path cell value. Defaults to 0.
            fill_small_components (bool, optional): Fill isolated pockets. Defaults to True.

        Raises:
            ValueError: If initial_wall_prob is outside [0.0, 1.0].
        """
        super().__init__(
            height=height,
            width=width,
            wall_value=wall_value,
            path_value=path_value,
        )
        if not (0.0 <= initial_wall_prob <= 1.0):
            raise ValueError(
                f"initial_wall_prob must be between 0 and 1, got {initial_wall_prob}."
            )
        self.initial_wall_prob = float(initial_wall_prob)
        self.iterations = int(iterations)
        self.survive_thresh = int(survive_thresh)
        self.birth_thresh = int(birth_thresh)
        self.fill_small_components = bool(fill_small_components)

    @property
    def name(self) -> str:
        """Canonical generator identifier."""
        return "cellular_automata"

    def _count_wall_neighbors(self, grid: List[List[int]], row: int, col: int) -> int:
        """Count obstacle neighbors in the 8-cell Moore neighborhood within bounds."""
        count = 0
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = row + dr, col + dc
                if 0 <= nr < self.height and 0 <= nc < self.width:
                    if grid[nr][nc] == self.wall_value:
                        count += 1
        return count

    def generate(self, seed: Optional[int] = None) -> List[List[int]]:
        """Generate an organic 2D Cellular Automata grid.

        Args:
            seed (Optional[int], optional): Random seed for reproducibility.

        Returns:
            List[List[int]]: Generated 2D grid matrix.
        """
        rng = random.Random(seed)

        grid = [
            [
                self.wall_value if rng.random() < self.initial_wall_prob else self.path_value
                for _ in range(self.width)
            ]
            for _ in range(self.height)
        ]

        for _ in range(self.iterations):
            next_grid = [
                [self.path_value for _ in range(self.width)]
                for _ in range(self.height)
            ]
            for r in range(self.height):
                for c in range(self.width):
                    neighbors = self._count_wall_neighbors(grid, r, c)
                    if grid[r][c] == self.wall_value:
                        next_grid[r][c] = (
                            self.wall_value if neighbors >= self.survive_thresh else self.path_value
                        )
                    else:
                        next_grid[r][c] = (
                            self.wall_value if neighbors >= self.birth_thresh else self.path_value
                        )
            grid = next_grid

        if self.fill_small_components:
            components = MazeAnalyzer.find_connected_components(grid, self.wall_value)
            if len(components) > 1:
                for comp in components[1:]:
                    for r, c in comp:
                        grid[r][c] = self.wall_value
            elif not components or len(components[0]) < 2:
                mid_r = self.height // 2
                for c in range(self.width):
                    grid[mid_r][c] = self.path_value

        return grid
