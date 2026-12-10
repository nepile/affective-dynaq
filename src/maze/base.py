"""Abstract base class and factory for 2D maze generators."""

from abc import ABC, abstractmethod
from typing import Any, List, Optional


class BaseMazeGenerator(ABC):
    """Abstract base class for procedural GridWorld maze generators.

    Attributes:
        height (int): Number of grid rows (>= 3).
        width (int): Number of grid columns (>= 3).
        wall_value (int): Integer value representing obstacle cells.
        path_value (int): Integer value representing open path cells.
    """

    def __init__(
        self,
        height: int,
        width: int,
        wall_value: int = 1,
        path_value: int = 0,
    ) -> None:
        """Initialize base maze generator dimensions and cell values.

        Args:
            height (int): Grid height (must be >= 3).
            width (int): Grid width (must be >= 3).
            wall_value (int, optional): Obstacle cell value. Defaults to 1.
            path_value (int, optional): Open path cell value. Defaults to 0.

        Raises:
            ValueError: If height < 3 or width < 3.
        """
        if height < 3 or width < 3:
            raise ValueError(
                f"Grid dimensions must be at least 3x3, got ({height}, {width})."
            )
        self.height = int(height)
        self.width = int(width)
        self.wall_value = int(wall_value)
        self.path_value = int(path_value)

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical generator identifier name."""

    @abstractmethod
    def generate(self, seed: Optional[int] = None) -> List[List[int]]:
        """Generate a 2D grid matrix for the given random seed.

        Args:
            seed (Optional[int], optional): Random seed for reproducibility.

        Returns:
            List[List[int]]: Generated 2D grid matrix.
        """


class MazeFactory:
    """Factory class for instantiating procedural maze generators by name."""

    @staticmethod
    def create(
        generator_name: str,
        height: int,
        width: int,
        **kwargs: Any,
    ) -> BaseMazeGenerator:
        """Create a maze generator instance matching generator_name.

        Args:
            generator_name (str): Generator type ('kruskal' or 'cellular_automata').
            height (int): Grid height.
            width (int): Grid width.
            **kwargs (Any): Additional generator-specific keyword parameters.

        Returns:
            BaseMazeGenerator: Concrete maze generator instance.

        Raises:
            ValueError: If generator_name is unknown.
        """
        from src.maze.cellular_automata import CellularAutomataMazeGenerator
        from src.maze.kruskal import KruskalMazeGenerator

        key = generator_name.strip().lower()
        if key in ("kruskal", "randomized_kruskal"):
            return KruskalMazeGenerator(height=height, width=width, **kwargs)
        if key in ("ca", "cellular_automata"):
            return CellularAutomataMazeGenerator(height=height, width=width, **kwargs)

        raise ValueError(
            f"Unknown generator '{generator_name}'. Choose 'kruskal' or 'cellular_automata'."
        )
