"""Object-oriented UI color palette and visual styling theme constants."""

from typing import Tuple


class UITheme:
    """Centralized visual color theme for Pygame GUI and Matplotlib renderers."""

    # Base canvas & GridWorld cells
    BG: Tuple[int, int, int] = (245, 247, 250)
    WALL: Tuple[int, int, int] = (40, 55, 71)            # Dark navy obstacle (#283747)
    WALL_BORDER: Tuple[int, int, int] = (105, 105, 105)  # Normal obstacle border
    WALL_HIT: Tuple[int, int, int] = (215, 38, 56)       # Collision flash red
    WALL_HIT_BORDER: Tuple[int, int, int] = (255, 90, 95)
    PATH: Tuple[int, int, int] = (255, 255, 255)
    GRID_LINE: Tuple[int, int, int] = (210, 210, 210)
    START: Tuple[int, int, int] = (93, 173, 226)         # Light blue Start 'S' (#5dade2)
    GOAL: Tuple[int, int, int] = (46, 204, 113)          # Emerald green Goal 'G' (#2ecc71)
    AGENT: Tuple[int, int, int] = (127, 140, 141)        # Gray agent node (#7f8c8d)
    SHORTEST_PATH_HEX: str = "#3498db"

    # Sidebar HUD
    SIDEBAR_BG: Tuple[int, int, int] = (28, 34, 43)
    SIDEBAR_PANEL: Tuple[int, int, int] = (36, 44, 54)
    TEXT: Tuple[int, int, int] = (236, 240, 241)
    TEXT_DIM: Tuple[int, int, int] = (160, 172, 184)
    ACCENT: Tuple[int, int, int] = (241, 196, 15)

    # Interactive controls
    BTN_PAUSE: Tuple[int, int, int] = (230, 126, 34)
    BTN_START: Tuple[int, int, int] = (46, 204, 113)
    BTN_HOVER: Tuple[int, int, int] = (243, 156, 18)

    # Q-Table Inspector
    ROW_ACTIVE: Tuple[int, int, int] = (41, 128, 185)
    ROW_UPDATED: Tuple[int, int, int] = (39, 174, 96)
    ROW_ALT: Tuple[int, int, int] = (32, 39, 49)
    Q_BEST: Tuple[int, int, int] = (46, 204, 113)
    SCROLLBAR: Tuple[int, int, int] = (90, 105, 120)
    SCROLLBAR_THUMB: Tuple[int, int, int] = (140, 155, 175)
    DROPDOWN_BG: Tuple[int, int, int] = (42, 52, 65)
    DROPDOWN_BORDER: Tuple[int, int, int] = (75, 92, 112)
    DROPDOWN_HOVER: Tuple[int, int, int] = (55, 68, 85)
