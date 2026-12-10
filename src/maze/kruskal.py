"""Randomized Kruskal's Algorithm for Minimum Spanning Tree maze generation.

Generates strictly acyclic perfect mazes (spanning trees) without artificial
perimeter border walls using Disjoint Set Union (DSU).
"""

import random
from typing import Dict, List, Optional, Tuple
from src.maze.base import BaseMazeGenerator


class DisjointSetUnion:
    """Disjoint Set Union (Union-Find) data structure with path compression and union by rank."""

    def __init__(self) -> None:
        """Initialize empty DSU structure."""
        self.parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self.rank: Dict[Tuple[int, int], int] = {}

    def find(self, item: Tuple[int, int]) -> Tuple[int, int]:
        """Find the root representative of the set containing item.

        Args:
            item (Tuple[int, int]): Coordinate tuple.

        Returns:
            Tuple[int, int]: Root representative coordinate.
        """
        if item not in self.parent:
            self.parent[item] = item
            self.rank[item] = 0
            return item
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, first: Tuple[int, int], second: Tuple[int, int]) -> bool:
        """Merge the sets containing first and second if disjoint.

        Args:
            first (Tuple[int, int]): First coordinate.
            second (Tuple[int, int]): Second coordinate.

        Returns:
            bool: True if merged, False if already in the same connected component.
        """
        root_a = self.find(first)
        root_b = self.find(second)
        if root_a == root_b:
            return False

        if self.rank[root_a] < self.rank[root_b]:
            self.parent[root_a] = root_b
        elif self.rank[root_a] > self.rank[root_b]:
            self.parent[root_b] = root_a
        else:
            self.parent[root_b] = root_a
            self.rank[root_a] += 1
        return True


class KruskalMazeGenerator(BaseMazeGenerator):
    """Randomized Kruskal's Minimum Spanning Tree maze generator.

    Places rooms starting at even indices (0, 2, 4, ...) up to the grid edges so
    there is no solid outer wall ring, ensuring both open passages (spanning tree)
    and obstacle structures (dual forest) are strictly acyclic.

    Attributes:
        braid_ratio (float): Optional ratio (0.0 to 1.0) of extra walls to open.
    """

    def __init__(
        self,
        height: int,
        width: int,
        braid_ratio: float = 0.0,
        wall_value: int = 1,
        path_value: int = 0,
    ) -> None:
        """Initialize KruskalMazeGenerator.

        Args:
            height (int): Grid height (>= 3).
            width (int): Grid width (>= 3).
            braid_ratio (float, optional): Ratio of extra walls to carve. Defaults to 0.0.
            wall_value (int, optional): Obstacle cell value. Defaults to 1.
            path_value (int, optional): Open path cell value. Defaults to 0.
        """
        super().__init__(
            height=height,
            width=width,
            wall_value=wall_value,
            path_value=path_value,
        )
        self.braid_ratio = max(0.0, min(1.0, float(braid_ratio)))

    @property
    def name(self) -> str:
        """Canonical generator identifier."""
        return "kruskal"

    def generate(self, seed: Optional[int] = None) -> List[List[int]]:
        """Generate a 2D maze grid using Randomized Kruskal's algorithm.

        Args:
            seed (Optional[int], optional): Random seed for reproducibility.

        Returns:
            List[List[int]]: Generated 2D grid matrix.
        """
        rng = random.Random(seed)

        eff_height = self.height if self.height % 2 == 1 else self.height - 1
        eff_width = self.width if self.width % 2 == 1 else self.width - 1

        grid = [
            [self.wall_value for _ in range(self.width)]
            for _ in range(self.height)
        ]

        rooms: List[Tuple[int, int]] = []
        for r in range(0, eff_height, 2):
            for c in range(0, eff_width, 2):
                rooms.append((r, c))
                grid[r][c] = self.path_value

        walls: List[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]] = []
        for r, c in rooms:
            if c + 2 < eff_width:
                walls.append(((r, c + 1), (r, c), (r, c + 2)))
            if r + 2 < eff_height:
                walls.append(((r + 1, c), (r, c), (r + 2, c)))

        rng.shuffle(walls)
        dsu = DisjointSetUnion()
        remaining_walls: List[Tuple[int, int]] = []

        for wall_pos, room1, room2 in walls:
            if dsu.union(room1, room2):
                wr, wc = wall_pos
                grid[wr][wc] = self.path_value
            else:
                remaining_walls.append(wall_pos)

        if self.braid_ratio > 0.0 and remaining_walls:
            rng.shuffle(remaining_walls)
            extra_count = int(len(remaining_walls) * self.braid_ratio)
            for wr, wc in remaining_walls[:extra_count]:
                grid[wr][wc] = self.path_value

        # Pad even height/width without introducing cycles in passages or obstacles
        if self.height > eff_height:
            for c in range(0, eff_width, 2):
                grid[eff_height][c] = self.path_value
        if self.width > eff_width:
            for r in range(0, eff_height, 2):
                grid[r][eff_width] = self.path_value

        return grid
