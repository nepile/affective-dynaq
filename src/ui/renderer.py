"""Object-oriented environment image exporter and ASCII renderer."""

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from typing import Any, List, Optional, Tuple
import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from src.maze.validation import MazeLayout
from src.ui.theme import UITheme


class EnvironmentRenderer:
    """Renders GridWorld layouts into publication-grade PNG figures or ASCII text.

    Attributes:
        dpi (int): Output image resolution in dots per inch.
        theme (type[UITheme]): Color palette theme reference.
    """

    def __init__(self, dpi: int = 300, theme: type[UITheme] = UITheme) -> None:
        """Initialize EnvironmentRenderer.

        Args:
            dpi (int, optional): Export resolution DPI. Defaults to 300.
            theme (type[UITheme], optional): Visual theme class. Defaults to UITheme.
        """
        self.dpi = int(dpi)
        self.theme = theme

    @staticmethod
    def _normalize_color(color: Any, default: Any) -> Any:
        """Convert RGB (0-255) tuples or hex strings into Matplotlib float colors."""
        chosen = default if color is None else color
        if isinstance(chosen, (tuple, list)) and len(chosen) >= 3:
            if any(isinstance(c, int) and c > 1 for c in chosen[:3]):
                return [c / 255.0 for c in chosen[:3]]
            return list(chosen[:3])
        return chosen

    @staticmethod
    def resolve_image_path(
        reports_dir: str,
        experiment_name: str,
        generator_name: str,
        seed: int,
        save_in_experiment_dir: bool = True,
        group_name: Optional[str] = None,
    ) -> str:
        """Resolve output file path for a generated environment image.

        Args:
            reports_dir (str): Root reports directory.
            experiment_name (str): Active experiment identifier.
            generator_name (str): Maze generator name.
            seed (int): Random seed used to build the environment.
            save_in_experiment_dir (bool, optional): Save under experiment folder if True,
                otherwise under reports/gridworld/<generator>/. Defaults to True.
            group_name (Optional[str], optional): Optional experiment group name.

        Returns:
            str: Target PNG path.
        """
        if save_in_experiment_dir:
            if group_name and str(group_name).strip().lower() not in ("", "none"):
                return os.path.join(
                    reports_dir,
                    group_name.strip(),
                    experiment_name,
                    "environment",
                    f"seed_{seed}.png",
                )
            return os.path.join(
                reports_dir, experiment_name, "environment", f"seed_{seed}.png"
            )
        return os.path.join(
            reports_dir, "gridworld", generator_name.lower(), f"seed_{seed}.png"
        )

    def save_image(
        self,
        layout: MazeLayout,
        generator_name: str,
        seed: int,
        save_path: str,
        show_env_info: bool = True,
    ) -> str:
        """Render and save a publication-quality figure of the GridWorld layout.

        Args:
            layout (MazeLayout): Analyzed maze topology (grid, start, goal, optimal_path).
            generator_name (str): Maze generator label.
            seed (int): Environment random seed.
            save_path (str): Destination PNG file path.
            show_env_info (bool, optional): If True, displays title, subtitle, axis ticks,
                shortest path, and legend. If False, renders only the clean GridWorld,
                obstacles, Start (S), and Goal (G). Defaults to True.

        Returns:
            str: Path to the saved PNG file.
        """
        _ = seed
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

        grid = layout.grid
        start_pos = layout.start_pos
        goal_pos = layout.goal_pos
        optimal_path = layout.optimal_path
        geodesic_distance = layout.geodesic_distance

        height = len(grid)
        width = len(grid[0])

        obstacle_count = sum(grid[r][c] for r in range(height) for c in range(width))
        total_cells = height * width
        obstacle_pct = (obstacle_count / total_cells) * 100.0 if total_cells > 0 else 0.0

        fig_dim = max(7.0, min(12.0, max(height, width) * 0.35 + 2.0))
        fig_height = fig_dim + 1.2 if show_env_info else fig_dim
        fig, ax = plt.subplots(figsize=(fig_dim, fig_height), dpi=self.dpi)

        col_obstacle = self._normalize_color(self.theme.WALL, (40, 55, 71))
        col_free = [1.0, 1.0, 1.0]
        col_grid = self._normalize_color(self.theme.GRID_LINE, (210, 210, 210))
        col_path_blue = self.theme.SHORTEST_PATH_HEX
        col_start = self._normalize_color(self.theme.START, (93, 173, 226))
        col_goal = self._normalize_color(self.theme.GOAL, (46, 204, 113))

        color_matrix = np.zeros((height, width, 3))
        for r in range(height):
            for c in range(width):
                color_matrix[r, c] = col_obstacle if grid[r][c] == 1 else col_free

        ax.imshow(color_matrix, interpolation="nearest", origin="upper")

        ax.set_xticks(np.arange(-0.5, width, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, height, 1), minor=True)
        ax.grid(which="minor", color=col_grid, linestyle="-", linewidth=1.0)
        ax.tick_params(which="minor", bottom=False, left=False)

        if show_env_info and optimal_path:
            path_r = [p[0] for p in optimal_path]
            path_c = [p[1] for p in optimal_path]
            ax.plot(
                path_c,
                path_r,
                color=col_path_blue,
                linewidth=2.0,
                linestyle="--",
                marker="o",
                markersize=max(3, min(6, int(150 / max(height, width)))),
                markerfacecolor=col_path_blue,
                markeredgecolor=col_path_blue,
                alpha=0.85,
                zorder=4,
            )

        font_cell = max(7, min(14, int(260 / max(height, width))))

        # Start cell (S) with light blue background
        sr, sc = start_pos
        start_patch = mpatches.Rectangle(
            (sc - 0.48, sr - 0.48),
            0.96,
            0.96,
            facecolor=col_start,
            edgecolor=col_start,
            linewidth=1.0,
            zorder=5,
        )
        ax.add_patch(start_patch)
        ax.text(
            sc,
            sr,
            "S",
            ha="center",
            va="center",
            color="white",
            fontsize=font_cell,
            fontweight="bold",
            zorder=6,
        )

        # Goal cell (G) with green background
        gr, gc = goal_pos
        goal_patch = mpatches.Rectangle(
            (gc - 0.48, gr - 0.48),
            0.96,
            0.96,
            facecolor=col_goal,
            edgecolor=col_goal,
            linewidth=1.0,
            zorder=5,
        )
        ax.add_patch(goal_patch)
        ax.text(
            gc,
            gr,
            "G",
            ha="center",
            va="center",
            color="white",
            fontsize=font_cell,
            fontweight="bold",
            zorder=6,
        )

        ax.set_xlim(-0.5, width - 0.5)
        ax.set_ylim(height - 0.5, -0.5)

        if show_env_info:
            step_tick = 1 if max(height, width) <= 30 else 5
            ax.set_xticks(list(range(0, width, step_tick)))
            ax.set_yticks(list(range(0, height, step_tick)))

            tick_font = max(6, min(10, int(180 / max(height, width))))
            ax.tick_params(axis="both", labelsize=tick_font)
            ax.set_xlabel("Column Index", fontsize=11, fontweight="bold", labelpad=8)
            ax.set_ylabel("Row Index", fontsize=11, fontweight="bold", labelpad=8)

            title_gen_str = generator_name.replace("_", " ").title()
            title_text = f"Dyna Maze - {title_gen_str}"
            subtitle_text = (
                f"Size: {height}x{width} | Obstacles: {obstacle_count} ({obstacle_pct:.1f}%) "
                f"| Max Geodesic Distance: {geodesic_distance} steps"
            )
            ax.set_title(
                f"{title_text}\n{subtitle_text}",
                fontsize=11,
                fontweight="bold",
                pad=12,
            )

            legend_elements: List[Any] = [
                mpatches.Patch(
                    facecolor=col_start,
                    edgecolor=col_start,
                    label=f"Start S: ({start_pos[0]}, {start_pos[1]})",
                ),
                mpatches.Patch(
                    facecolor=col_obstacle,
                    edgecolor=col_obstacle,
                    label=f"Obstacle ({obstacle_count} cells)",
                ),
            ]
            if optimal_path:
                legend_elements.append(
                    Line2D(
                        [0],
                        [0],
                        color=col_path_blue,
                        linestyle="--",
                        marker="o",
                        markersize=4,
                        label=f"Shortest Path ({geodesic_distance} steps)",
                    )
                )
            legend_elements.extend([
                mpatches.Patch(
                    facecolor=col_goal,
                    edgecolor=col_goal,
                    label=f"Goal G: ({goal_pos[0]}, {goal_pos[1]})",
                ),
                mpatches.Patch(
                    facecolor="#ffffff",
                    edgecolor=col_grid,
                    label="Free Cell",
                ),
            ])

            ax.legend(
                handles=legend_elements,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.12),
                ncol=3 if optimal_path else 2,
                fontsize=9,
                frameon=True,
                edgecolor="#cbd5e0",
                fancybox=False,
            )
            plt.tight_layout()
            fig.savefig(save_path, dpi=self.dpi, bbox_inches="tight")
        else:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.tick_params(
                which="major",
                bottom=False,
                left=False,
                labelbottom=False,
                labelleft=False,
            )
            for spine in ax.spines.values():
                spine.set_edgecolor(col_grid)
                spine.set_linewidth(1.0)
            fig.savefig(save_path, dpi=self.dpi, bbox_inches="tight", pad_inches=0.05)

        plt.close(fig)
        return save_path

    @staticmethod
    def render_ascii(
        grid: List[List[int]],
        start_pos: Tuple[int, int],
        goal_pos: Tuple[int, int],
        agent_pos: Optional[Tuple[int, int]] = None,
    ) -> str:
        """Return a multi-line ASCII depiction of a GridWorld layout."""
        lines: List[str] = []
        for r, row in enumerate(grid):
            row_str = ""
            for c, val in enumerate(row):
                pos = (r, c)
                if agent_pos is not None and pos == agent_pos:
                    row_str += " A "
                elif pos == start_pos:
                    row_str += " S "
                elif pos == goal_pos:
                    row_str += " G "
                elif val == 1:
                    row_str += "###"
                else:
                    row_str += " . "
            lines.append(row_str)
        return "\n".join(lines)
