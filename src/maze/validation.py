"""Object-oriented maze topological validation and geometric analysis."""

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple


@dataclass(frozen=True)
class MazeLayout:
    """Immutable value object describing an analyzed maze topology (grid, start, goal, distance, optimal_path)."""

    grid: List[List[int]]
    start_pos: Tuple[int, int]
    goal_pos: Tuple[int, int]
    geodesic_distance: int
    optimal_path: List[Tuple[int, int]]


class MazeAnalyzer:
    """Topological and geometric analyzer for 2D GridWorld mazes.

    Provides BFS shortest-path analysis, connected-component extraction, maximum
    geodesic diameter computation, and Bresenham line-of-sight checks.
    """

    @staticmethod
    def bresenham_line(
        start: Tuple[int, int],
        end: Tuple[int, int],
    ) -> List[Tuple[int, int]]:
        """Trace integer grid coordinates between start and end via Bresenham's algorithm.

        Args:
            start (Tuple[int, int]): Origin (row, col).
            end (Tuple[int, int]): Target (row, col).

        Returns:
            List[Tuple[int, int]]: Ordered coordinates along the ray.
        """
        r0, c0 = start
        r1, c1 = end

        dr = abs(r1 - r0)
        dc = abs(c1 - c0)
        sr = 1 if r0 < r1 else -1
        sc = 1 if c0 < c1 else -1
        err = dr - dc

        points: List[Tuple[int, int]] = []
        curr_r, curr_c = r0, c0

        while True:
            points.append((curr_r, curr_c))
            if curr_r == r1 and curr_c == c1:
                break
            e2 = 2 * err
            if e2 > -dc:
                err -= dc
                curr_r += sr
            if e2 < dr:
                err += dr
                curr_c += sc

        return points

    @classmethod
    def has_line_of_sight(
        cls,
        grid: List[List[int]],
        start: Tuple[int, int],
        end: Tuple[int, int],
        wall_value: int = 1,
    ) -> bool:
        """Check whether an unblocked line of sight exists between two coordinates.

        Args:
            grid (List[List[int]]): 2D grid matrix.
            start (Tuple[int, int]): Origin coordinate.
            end (Tuple[int, int]): Target coordinate.
            wall_value (int, optional): Obstacle cell value. Defaults to 1.

        Returns:
            bool: True if no intermediate wall blocks the ray, False otherwise.
        """
        points = cls.bresenham_line(start, end)
        for r, c in points[1:-1]:
            if grid[r][c] == wall_value:
                return False
        return True

    @staticmethod
    def get_open_cells(
        grid: List[List[int]],
        wall_value: int = 1,
    ) -> Set[Tuple[int, int]]:
        """Return the set of all non-wall (row, col) coordinates in grid."""
        height = len(grid)
        width = len(grid[0]) if height > 0 else 0
        return {
            (r, c)
            for r in range(height)
            for c in range(width)
            if grid[r][c] != wall_value
        }

    @classmethod
    def find_connected_components(
        cls,
        grid: List[List[int]],
        wall_value: int = 1,
    ) -> List[Set[Tuple[int, int]]]:
        """Find all 4-connected components of open cells sorted by size descending.

        Args:
            grid (List[List[int]]): 2D grid matrix.
            wall_value (int, optional): Obstacle value. Defaults to 1.

        Returns:
            List[Set[Tuple[int, int]]]: Connected component sets sorted largest-first.
        """
        open_cells = cls.get_open_cells(grid, wall_value)
        visited: Set[Tuple[int, int]] = set()
        components: List[Set[Tuple[int, int]]] = []

        height = len(grid)
        width = len(grid[0]) if height > 0 else 0

        for cell in open_cells:
            if cell in visited:
                continue

            component: Set[Tuple[int, int]] = set()
            queue = deque([cell])
            visited.add(cell)

            while queue:
                curr_r, curr_c = queue.popleft()
                component.add((curr_r, curr_c))

                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = curr_r + dr, curr_c + dc
                    if 0 <= nr < height and 0 <= nc < width:
                        if grid[nr][nc] != wall_value and (nr, nc) not in visited:
                            visited.add((nr, nc))
                            queue.append((nr, nc))

            components.append(component)

        components.sort(key=len, reverse=True)
        return components

    @staticmethod
    def bfs_shortest_distances(
        start: Tuple[int, int],
        valid_cells: Set[Tuple[int, int]],
    ) -> Tuple[Dict[Tuple[int, int], int], Dict[Tuple[int, int], Tuple[int, int]]]:
        """Compute BFS shortest distances and predecessor map from start cell."""
        distances: Dict[Tuple[int, int], int] = {start: 0}
        predecessors: Dict[Tuple[int, int], Tuple[int, int]] = {}
        queue = deque([start])

        while queue:
            curr = queue.popleft()
            curr_dist = distances[curr]

            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                neighbor = (curr[0] + dr, curr[1] + dc)
                if neighbor in valid_cells and neighbor not in distances:
                    distances[neighbor] = curr_dist + 1
                    predecessors[neighbor] = curr
                    queue.append(neighbor)

        return distances, predecessors

    @staticmethod
    def reconstruct_path(
        start: Tuple[int, int],
        goal: Tuple[int, int],
        predecessors: Dict[Tuple[int, int], Tuple[int, int]],
    ) -> List[Tuple[int, int]]:
        """Reconstruct shortest path from start to goal using BFS predecessor map."""
        path = [goal]
        curr = goal
        while curr != start:
            curr = predecessors[curr]
            path.append(curr)
        path.reverse()
        return path

    @classmethod
    def analyze(cls, grid: List[List[int]], wall_value: int = 1) -> MazeLayout:
        """Analyze grid to find the global geodesic diameter (start, goal, path).

        Args:
            grid (List[List[int]]): 2D grid matrix.
            wall_value (int, optional): Obstacle cell value. Defaults to 1.

        Returns:
            MazeLayout: Immutable layout containing start, goal, distance, and path.

        Raises:
            ValueError: If fewer than 2 connected open cells exist.
        """
        components = cls.find_connected_components(grid, wall_value)
        if not components or len(components[0]) < 2:
            raise ValueError(
                "Grid does not contain a connected component of at least 2 open cells."
            )

        largest_component = components[0]
        max_distance = -1
        best_start: Optional[Tuple[int, int]] = None
        best_goal: Optional[Tuple[int, int]] = None
        best_predecessors: Optional[Dict[Tuple[int, int], Tuple[int, int]]] = None

        for node in sorted(largest_component):
            distances, predecessors = cls.bfs_shortest_distances(node, largest_component)
            for target, dist in distances.items():
                if dist > max_distance:
                    max_distance = dist
                    best_start = node
                    best_goal = target
                    best_predecessors = predecessors

        if best_start is None or best_goal is None or best_predecessors is None:
            raise ValueError("Failed to determine maximum geodesic distance.")

        optimal_path = cls.reconstruct_path(best_start, best_goal, best_predecessors)
        return MazeLayout(
            grid=grid,
            start_pos=best_start,
            goal_pos=best_goal,
            geodesic_distance=max_distance,
            optimal_path=optimal_path,
        )
