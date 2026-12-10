"""Object-oriented interactive Pygame GUI simulation runner."""

import sys
from typing import Any, Dict, List, Optional, Tuple
import pygame

from src.agent.dyna_q import DynaQAgent
from src.environment.gridworld import GridWorld
from src.maze.validation import MazeLayout
from src.ui.base_runner import BaseSimulationRunner
from src.ui.headless import HeadlessRunner
from src.ui.theme import UITheme


class GuiRunner(BaseSimulationRunner):
    """Interactive Pygame GUI runner for GridWorld Dyna-Q simulations.

    Features:
        - Real-time GridWorld visualization with collision recoil and shockwave effects.
        - Interactive Start/Pause button and FPS speed controls.
        - Scrollable Q-table inspector with 'Recently Updated' and 'By State (Asc)' sorting.
        - Agent-side Valence-Arousal and short-term frequency HUD display.
    """

    def __init__(self, config: Dict[str, Dict[str, Any]]) -> None:
        """Initialize GuiRunner state and layout parameters."""
        super().__init__(config)
        self.theme = UITheme

        self.cell_size: int = 16
        self.grid_pixel_w: int = 0
        self.grid_pixel_h: int = 0
        self.sidebar_w: int = int(self.sys_cfg.get("gui_sidebar_width", 350))
        self.window_w: int = 0
        self.window_h: int = 0

        self.screen: Optional[pygame.Surface] = None
        self.clock: Optional[pygame.time.Clock] = None
        self.fonts: Dict[str, pygame.font.Font] = {}

        self.fps: int = 15
        self.paused: bool = False
        self.q_scroll_offset: int = 0
        self.sort_mode: str = "recently_updated"
        self.dropdown_open: bool = False

        self.recently_updated_order: List[Tuple[int, int]] = []
        self.last_updated_coord: Optional[Tuple[int, int]] = None

        self.btn_start_pause_rect = pygame.Rect(0, 0, 0, 0)
        self.dropdown_box_rect = pygame.Rect(0, 0, 0, 0)
        self.dropdown_opt1_rect = pygame.Rect(0, 0, 0, 0)
        self.dropdown_opt2_rect = pygame.Rect(0, 0, 0, 0)

    def _compute_window_geometry(self) -> None:
        """Compute responsive grid cell size, sidebar width, and window dimensions."""
        cell_cfg = str(self.sys_cfg.get("gui_cell_size", "auto")).strip().lower()
        win_w_cfg = str(self.sys_cfg.get("gui_window_width", "auto")).strip().lower()
        win_h_cfg = str(self.sys_cfg.get("gui_window_height", "auto")).strip().lower()

        if win_w_cfg != "auto" and win_h_cfg != "auto":
            self.window_w = int(win_w_cfg)
            self.window_h = int(win_h_cfg)
            avail_w = max(50, self.window_w - self.sidebar_w)
            self.cell_size = max(8, min(avail_w // self.width, self.window_h // self.height))
            self.grid_pixel_w = self.width * self.cell_size
            self.grid_pixel_h = self.height * self.cell_size
            self.sidebar_w = self.window_w - self.grid_pixel_w
        elif cell_cfg != "auto":
            self.cell_size = max(8, int(cell_cfg))
            self.grid_pixel_w = self.width * self.cell_size
            self.grid_pixel_h = self.height * self.cell_size
            self.window_w = self.grid_pixel_w + self.sidebar_w
            self.window_h = max(self.grid_pixel_h, 620)
        else:
            target_px = 450
            self.cell_size = max(10, min(26, target_px // max(self.height, self.width)))
            self.grid_pixel_w = self.width * self.cell_size
            self.grid_pixel_h = self.height * self.cell_size
            self.window_w = self.grid_pixel_w + self.sidebar_w
            self.window_h = max(self.grid_pixel_h, 620)

        self.btn_start_pause_rect = pygame.Rect(
            self.grid_pixel_w + 14, 38, self.sidebar_w - 28, 28
        )
        dd_w = min(136, self.sidebar_w - 24)
        dd_x = (
            self.window_w - 10 - dd_w
            if self.sidebar_w >= 220
            else self.grid_pixel_w + 10
        )
        self.dropdown_box_rect = pygame.Rect(dd_x, 244, dd_w, 22)
        self.dropdown_opt1_rect = pygame.Rect(dd_x, self.dropdown_box_rect.bottom, dd_w, 22)
        self.dropdown_opt2_rect = pygame.Rect(
            dd_x, self.dropdown_box_rect.bottom + 22, dd_w, 22
        )

    def _init_display(self) -> bool:
        """Initialize Pygame window and fonts; return False if display is unavailable."""
        try:
            pygame.init()
            pygame.font.init()
            self._compute_window_geometry()
            self.screen = pygame.display.set_mode((self.window_w, self.window_h))
            pygame.display.set_caption("Affective Dyna-Q Simulator")
        except Exception as exc:
            print(f"Display unavailable ({exc}). Falling back to headless mode.")
            pygame.quit()
            return False

        self.clock = pygame.time.Clock()
        self.fonts = {
            "main": pygame.font.SysFont("DejaVu Sans", 11),
            "header": pygame.font.SysFont("DejaVu Sans", 20, bold=True),
            "title": pygame.font.SysFont("DejaVu Sans", 14, bold=True),
            "qtable": pygame.font.SysFont("DejaVu Sans Mono", 10),
            "btn": pygame.font.SysFont("DejaVu Sans", 11, bold=True),
            "dropdown": pygame.font.SysFont("DejaVu Sans", 10),
        }
        return True

    def _handle_events(self) -> None:
        """Process Pygame keyboard, mouse click, dropdown, and scroll wheel events."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit(0)

            if event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    if self.dropdown_open:
                        if self.dropdown_opt1_rect.collidepoint(event.pos):
                            self.sort_mode = "state_asc"
                            self.dropdown_open = False
                        elif self.dropdown_opt2_rect.collidepoint(event.pos):
                            self.sort_mode = "recently_updated"
                            self.dropdown_open = False
                            self.q_scroll_offset = 0
                        else:
                            self.dropdown_open = False
                    elif self.dropdown_box_rect.collidepoint(event.pos):
                        self.dropdown_open = not self.dropdown_open
                    elif self.btn_start_pause_rect.collidepoint(event.pos):
                        self.paused = not self.paused
                elif event.button == 4:
                    self.q_scroll_offset = max(0, self.q_scroll_offset - 2)
                elif event.button == 5:
                    self.q_scroll_offset += 2

            elif event.type == pygame.MOUSEWHEEL:
                self.q_scroll_offset = max(0, self.q_scroll_offset - event.y * 2)

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_UP:
                    self.fps = min(120, self.fps + 10)
                elif event.key == pygame.K_DOWN:
                    self.fps = max(5, self.fps - 10)
                elif event.key == pygame.K_PAGEUP:
                    self.q_scroll_offset = max(0, self.q_scroll_offset - 10)
                elif event.key == pygame.K_PAGEDOWN:
                    self.q_scroll_offset += 10

    def _draw_board(
        self,
        env: GridWorld,
        hit_pos: Optional[Tuple[int, int]] = None,
    ) -> None:
        """Render GridWorld cells, grid lines, obstacle borders, Start (S), and Goal (G)."""
        assert self.screen is not None
        cs = self.cell_size

        for r in range(env.height):
            for c in range(env.width):
                rect = pygame.Rect(c * cs, r * cs, cs, cs)
                color = self.theme.WALL if env.grid[r][c] == env.wall_value else self.theme.PATH
                pygame.draw.rect(self.screen, color, rect)

        for r in range(env.height + 1):
            y = r * cs
            pygame.draw.line(self.screen, self.theme.GRID_LINE, (0, y), (self.grid_pixel_w, y), 1)
        for c in range(env.width + 1):
            x = c * cs
            pygame.draw.line(self.screen, self.theme.GRID_LINE, (x, 0), (x, self.grid_pixel_h), 1)

        for r in range(env.height):
            for c in range(env.width):
                if env.grid[r][c] == env.wall_value:
                    rect = pygame.Rect(c * cs, r * cs, cs, cs)
                    pygame.draw.rect(self.screen, self.theme.WALL_BORDER, rect, 1)

        if hit_pos is not None:
            hr, hc = hit_pos
            hit_rect = pygame.Rect(hc * cs, hr * cs, cs, cs)
            pygame.draw.rect(self.screen, self.theme.WALL_HIT, hit_rect)
            pygame.draw.rect(self.screen, self.theme.WALL_HIT_BORDER, hit_rect, 2)

        font_hdr = self.fonts["header"]

        # Start (S) with light blue background
        sr_rect = pygame.Rect(env.start_pos[1] * cs, env.start_pos[0] * cs, cs, cs)
        pygame.draw.rect(self.screen, self.theme.START, sr_rect)
        s_lbl = font_hdr.render("S", True, (255, 255, 255))
        self.screen.blit(
            s_lbl,
            (sr_rect.centerx - s_lbl.get_width() // 2, sr_rect.centery - s_lbl.get_height() // 2),
        )

        # Goal (G) with green background
        gr_rect = pygame.Rect(env.goal_pos[1] * cs, env.goal_pos[0] * cs, cs, cs)
        pygame.draw.rect(self.screen, self.theme.GOAL, gr_rect)
        g_lbl = font_hdr.render("G", True, (255, 255, 255))
        self.screen.blit(
            g_lbl,
            (gr_rect.centerx - g_lbl.get_width() // 2, gr_rect.centery - g_lbl.get_height() // 2),
        )

    def _draw_agent(
        self,
        agent_pos: Tuple[int, int],
        color: Optional[Tuple[int, int, int]] = None,
        offset_px: Tuple[int, int] = (0, 0),
    ) -> None:
        """Render the circular agent node on the grid."""
        assert self.screen is not None
        cs = self.cell_size
        cx = agent_pos[1] * cs + cs // 2 + offset_px[0]
        cy = agent_pos[0] * cs + cs // 2 + offset_px[1]
        radius = max(3, cs // 3)
        pygame.draw.circle(
            self.screen,
            color if color is not None else self.theme.AGENT,
            (cx, cy),
            radius,
        )

    def _draw_sidebar_hud(
        self,
        seed: int,
        ep: int,
        steps: int,
        total_reward: float,
        hud_info: Dict[str, Any],
        agent: DynaQAgent,
        open_cells: List[Tuple[int, int]],
        current_agent_pos: Tuple[int, int],
    ) -> None:
        """Render the right-hand HUD panel, affective telemetry, and scrollable Q-table."""
        assert self.screen is not None
        sidebar_rect = pygame.Rect(self.grid_pixel_w, 0, self.sidebar_w, self.window_h)
        pygame.draw.rect(self.screen, self.theme.SIDEBAR_BG, sidebar_rect)

        mouse_pos = pygame.mouse.get_pos()

        title_surf = self.fonts["title"].render("DYNA-Q SIMULATOR", True, self.theme.ACCENT)
        self.screen.blit(title_surf, (self.grid_pixel_w + 14, 12))

        btn_hovered = self.btn_start_pause_rect.collidepoint(mouse_pos)
        if self.paused:
            btn_color = self.theme.BTN_HOVER if btn_hovered else self.theme.BTN_START
            btn_text = "START / RESUME"
        else:
            btn_color = self.theme.BTN_HOVER if btn_hovered else self.theme.BTN_PAUSE
            btn_text = "PAUSE"

        pygame.draw.rect(self.screen, btn_color, self.btn_start_pause_rect, border_radius=5)
        pygame.draw.rect(self.screen, (255, 255, 255), self.btn_start_pause_rect, 1, border_radius=5)
        btn_surf = self.fonts["btn"].render(btn_text, True, (255, 255, 255))
        self.screen.blit(
            btn_surf,
            (
                self.btn_start_pause_rect.centerx - btn_surf.get_width() // 2,
                self.btn_start_pause_rect.centery - btn_surf.get_height() // 2,
            ),
        )

        hud_y = 72
        info_lines = [
            f"Gen: {self.generator_name.title()} | Seed: {seed}",
            f"Policy: {agent.policy.mode} (eps={agent.epsilon:.3f})",
            f"Episode: {ep} / {self.episodes}  |  Step: {steps} / {self.max_steps}",
            f"Reward: {total_reward:.1f}  |  Alpha: {agent.alpha:.3f}",
            f"Speed: {self.fps} FPS [Up/Dn]",
        ]

        if "valence" in hud_info:
            info_lines.extend([
                f"Affect: {hud_info.get('quadrant', '')} ({hud_info.get('quadrant_label', '')})",
                f"V: {hud_info['valence']:+.3f}  |  A: {hud_info['arousal']:+.3f}",
                f"f_col: {hud_info.get('f_col', 0.0):+.3f}  |  f_dir: {hud_info.get('f_dir', 0.0):+.3f}",
                f"f_goal: {hud_info.get('f_goal', 0.0):+.3f} |  f_right: {hud_info.get('f_right', 0.0):+.3f}",
                f"Sensory: Col={hud_info.get('collision', False)} | LoS={hud_info.get('goal_in_sight', False)}",
            ])

        for line in info_lines:
            txt_surf = self.fonts["main"].render(line, True, self.theme.TEXT)
            self.screen.blit(txt_surf, (self.grid_pixel_w + 14, hud_y))
            hud_y += 16

        hud_y += 4
        pygame.draw.line(
            self.screen,
            (55, 65, 80),
            (self.grid_pixel_w + 10, hud_y),
            (self.window_w - 10, hud_y),
            1,
        )
        hud_y += 8

        self._draw_q_table_inspector(hud_y, agent, open_cells, current_agent_pos, mouse_pos)

    def _draw_q_table_inspector(
        self,
        hud_y: int,
        agent: DynaQAgent,
        open_cells: List[Tuple[int, int]],
        current_agent_pos: Tuple[int, int],
        mouse_pos: Tuple[int, int],
    ) -> None:
        """Render the sortable, scrollable Q-table inspector and dropdown menu."""
        assert self.screen is not None
        dropdown_h = 22
        dropdown_w = min(136, self.sidebar_w - 24)
        q_title = self.fonts["header"].render("Q-TABLE", True, self.theme.ACCENT)

        if self.sidebar_w >= 220:
            self.dropdown_box_rect.update(self.window_w - 10 - dropdown_w, hud_y, dropdown_w, dropdown_h)
            title_y = hud_y + (dropdown_h - q_title.get_height()) // 2
            self.screen.blit(q_title, (self.grid_pixel_w + 12, title_y))
            hud_y = self.dropdown_box_rect.bottom + 8
        else:
            self.screen.blit(q_title, (self.grid_pixel_w + 12, hud_y))
            hud_y += q_title.get_height() + 6
            self.dropdown_box_rect.update(self.grid_pixel_w + 10, hud_y, dropdown_w, dropdown_h)
            hud_y = self.dropdown_box_rect.bottom + 8

        self.dropdown_opt1_rect.update(
            self.dropdown_box_rect.x, self.dropdown_box_rect.bottom, dropdown_w, dropdown_h
        )
        self.dropdown_opt2_rect.update(
            self.dropdown_box_rect.x, self.dropdown_box_rect.bottom + dropdown_h, dropdown_w, dropdown_h
        )

        dd_label = "▼ By State (Asc)" if self.sort_mode == "state_asc" else "▼ Recently Updated"
        dd_bg = (
            self.theme.DROPDOWN_HOVER
            if self.dropdown_box_rect.collidepoint(mouse_pos)
            else self.theme.DROPDOWN_BG
        )
        pygame.draw.rect(self.screen, dd_bg, self.dropdown_box_rect, border_radius=4)
        pygame.draw.rect(self.screen, self.theme.DROPDOWN_BORDER, self.dropdown_box_rect, 1, border_radius=4)
        dd_surf = self.fonts["dropdown"].render(dd_label, True, self.theme.TEXT)
        self.screen.blit(
            dd_surf,
            (
                self.dropdown_box_rect.x + 6,
                self.dropdown_box_rect.y + (dropdown_h - dd_surf.get_height()) // 2,
            ),
        )

        q_table_x = self.grid_pixel_w + 10
        q_table_w = self.sidebar_w - 20
        row_h = 18

        col_header_rect = pygame.Rect(q_table_x, hud_y, q_table_w, 18)
        pygame.draw.rect(self.screen, self.theme.SIDEBAR_PANEL, col_header_rect)
        pygame.draw.rect(self.screen, (60, 75, 95), col_header_rect, 1)

        avail_w = q_table_w - 12
        state_col_w = max(46, int(avail_w * 0.22))
        action_col_w = max(36, (avail_w - state_col_w) // 4)

        col_x = q_table_x + 6
        for title, col_w in (
            ("State", state_col_w),
            ("UP", action_col_w),
            ("DOWN", action_col_w),
            ("LEFT", action_col_w),
            ("RIGHT", action_col_w),
        ):
            h_surf = self.fonts["qtable"].render(title, True, self.theme.ACCENT)
            self.screen.blit(h_surf, (col_x, hud_y + 3))
            col_x += col_w

        hud_y += 20
        body_h = self.window_h - hud_y - 10
        body_rect = pygame.Rect(q_table_x, hud_y, q_table_w, body_h)
        pygame.draw.rect(self.screen, (22, 27, 34), body_rect)
        pygame.draw.rect(self.screen, (55, 68, 85), body_rect, 1)

        visible_rows = max(1, body_h // row_h)

        if self.sort_mode == "recently_updated":
            display_cells = self.recently_updated_order[:]
            existing = set(display_cells)
            for cell in open_cells:
                if cell not in existing:
                    display_cells.append(cell)
        else:
            display_cells = open_cells

        total_open = len(display_cells)
        max_scroll = max(0, total_open - visible_rows)
        self.q_scroll_offset = max(0, min(max_scroll, self.q_scroll_offset))

        curr_y = hud_y + 2
        for i in range(self.q_scroll_offset, min(total_open, self.q_scroll_offset + visible_rows)):
            cell_coord = display_cells[i]
            s_idx = cell_coord[0] * self.width + cell_coord[1]
            q_vals = [agent.q_table.get(s_idx, a) for a in range(4)]
            max_q = max(q_vals)
            best_a = agent.q_table.get_best_action(s_idx)

            is_agent_here = cell_coord == current_agent_pos
            row_rect = pygame.Rect(q_table_x + 1, curr_y - 1, q_table_w - 10, row_h)

            if is_agent_here:
                pygame.draw.rect(self.screen, self.theme.ROW_ACTIVE, row_rect)
            elif (i % 2) == 1:
                pygame.draw.rect(self.screen, self.theme.ROW_ALT, row_rect)

            prefix = ">" if is_agent_here else " "
            state_label = f"{prefix}({cell_coord[0]:2d},{cell_coord[1]:2d})"
            text_col = (255, 255, 255) if is_agent_here else self.theme.TEXT
            s_surf = self.fonts["qtable"].render(state_label, True, text_col)
            self.screen.blit(s_surf, (q_table_x + 2, curr_y))

            val_x = q_table_x + 6 + state_col_w
            for a_idx, val in enumerate(q_vals):
                if a_idx == best_a and max_q != 0.0:
                    val_col = self.theme.Q_BEST
                elif is_agent_here:
                    val_col = (255, 255, 255)
                else:
                    val_col = self.theme.TEXT_DIM
                val_surf = self.fonts["qtable"].render(f"{val:+.2f}", True, val_col)
                self.screen.blit(val_surf, (val_x, curr_y))
                val_x += action_col_w

            curr_y += row_h

        if total_open > visible_rows:
            track_rect = pygame.Rect(q_table_x + q_table_w - 8, hud_y + 2, 6, body_h - 4)
            pygame.draw.rect(self.screen, self.theme.SCROLLBAR, track_rect, border_radius=3)
            thumb_h = max(15, int((visible_rows / total_open) * (body_h - 4)))
            ratio = self.q_scroll_offset / max_scroll if max_scroll > 0 else 0.0
            thumb_y = hud_y + 2 + int(ratio * (body_h - 4 - thumb_h))
            thumb_rect = pygame.Rect(q_table_x + q_table_w - 8, thumb_y, 6, thumb_h)
            pygame.draw.rect(self.screen, self.theme.SCROLLBAR_THUMB, thumb_rect, border_radius=3)

        if self.dropdown_open:
            opt1_hover = self.dropdown_opt1_rect.collidepoint(mouse_pos)
            opt2_hover = self.dropdown_opt2_rect.collidepoint(mouse_pos)
            menu_rect = pygame.Rect(
                self.dropdown_box_rect.x,
                self.dropdown_box_rect.bottom,
                self.dropdown_box_rect.w,
                dropdown_h * 2,
            )
            pygame.draw.rect(self.screen, self.theme.DROPDOWN_BG, menu_rect)
            pygame.draw.rect(self.screen, self.theme.DROPDOWN_BORDER, menu_rect, 1)

            if opt1_hover:
                pygame.draw.rect(self.screen, self.theme.DROPDOWN_HOVER, self.dropdown_opt1_rect)
            lbl1 = self.fonts["dropdown"].render(
                "  1. By State (Asc)", True, (255, 255, 255) if opt1_hover else self.theme.TEXT
            )
            self.screen.blit(
                lbl1,
                (
                    self.dropdown_opt1_rect.x + 4,
                    self.dropdown_opt1_rect.y + (dropdown_h - lbl1.get_height()) // 2,
                ),
            )

            if opt2_hover:
                pygame.draw.rect(self.screen, self.theme.DROPDOWN_HOVER, self.dropdown_opt2_rect)
            lbl2 = self.fonts["dropdown"].render(
                "  2. Recently Updated", True, (255, 255, 255) if opt2_hover else self.theme.TEXT
            )
            self.screen.blit(
                lbl2,
                (
                    self.dropdown_opt2_rect.x + 4,
                    self.dropdown_opt2_rect.y + (dropdown_h - lbl2.get_height()) // 2,
                ),
            )

    def _animate_collision(
        self,
        seed: int,
        ep: int,
        steps: int,
        total_reward: float,
        hud_info: Dict[str, Any],
        action: int,
        env: GridWorld,
        agent: DynaQAgent,
        open_cells: List[Tuple[int, int]],
    ) -> None:
        """Play short collision recoil and shockwave sub-frames on the GridWorld."""
        assert self.screen is not None and self.clock is not None
        dr, dc = GridWorld.ACTIONS[action]
        tr = env.agent_pos[0] + dr
        tc = env.agent_pos[1] + dc
        hit_pos = (
            (tr, tc)
            if (0 <= tr < env.height and 0 <= tc < env.width and env.grid[tr][tc] == env.wall_value)
            else None
        )

        subframes = (
            (0.35, (255, 69, 58), 3, True),
            (0.20, (255, 149, 0), 8, True),
            (-0.10, (255, 180, 80), 13, False),
            (0.0, self.theme.AGENT, 0, False),
        )

        for jolt, color, shock_r, flash_wall in subframes:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit(0)
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if self.btn_start_pause_rect.collidepoint(event.pos):
                        self.paused = not self.paused

            self.screen.fill(self.theme.BG)
            self._draw_board(env, hit_pos=hit_pos if flash_wall else None)

            jolt_px = jolt * self.cell_size
            offset = (int(dc * jolt_px), int(dr * jolt_px))

            if shock_r > 0:
                cs = self.cell_size
                contact_x = env.agent_pos[1] * cs + cs // 2 + int(dc * (cs // 2))
                contact_y = env.agent_pos[0] * cs + cs // 2 + int(dr * (cs // 2))
                pygame.draw.circle(self.screen, (255, 75, 75), (contact_x, contact_y), shock_r, 2)

            self._draw_agent(env.agent_pos, color=color, offset_px=offset)
            self._draw_sidebar_hud(
                seed=seed,
                ep=ep,
                steps=steps,
                total_reward=total_reward,
                hud_info=hud_info,
                agent=agent,
                open_cells=open_cells,
                current_agent_pos=env.agent_pos,
            )
            pygame.display.flip()
            self.clock.tick(max(30, self.fps * 2))

    def run(self) -> None:
        """Launch Pygame window and run interactive multi-seed simulations."""
        if not self._init_display():
            HeadlessRunner(self.config).run()
            return

        assert self.screen is not None and self.clock is not None

        for seed in self.seeds:
            layout = self._build_maze_layout(seed)
            self._export_environment_report(layout, seed)

            env = self._build_environment(layout)
            agent = self._build_agent(env, layout, seed)

            open_cells = env.get_open_cells()
            self.recently_updated_order = open_cells[:]
            self.last_updated_coord = None

            self._run_seed_gui_loop(seed, env, agent, layout, open_cells)
            agent.reset()

        pygame.quit()

    def _run_seed_gui_loop(
        self,
        seed: int,
        env: GridWorld,
        agent: DynaQAgent,
        layout: MazeLayout,
        open_cells: List[Tuple[int, int]],
    ) -> None:
        """Execute interactive episode loop for a single seed."""
        _ = layout
        assert self.screen is not None and self.clock is not None

        for ep in range(1, self.episodes + 1):
            state, reset_info = env.reset(seed=seed)
            hud_info: Dict[str, Any] = dict(reset_info)
            hud_info.update(agent.start_episode())

            total_reward = 0.0
            steps = 0
            running = True

            while running:
                self._handle_events()

                if self.paused:
                    self.screen.fill(self.theme.BG)
                    self._draw_board(env)
                    self._draw_agent(env.agent_pos)
                    self._draw_sidebar_hud(
                        seed=seed,
                        ep=ep,
                        steps=steps,
                        total_reward=total_reward,
                        hud_info=hud_info,
                        agent=agent,
                        open_cells=open_cells,
                        current_agent_pos=env.agent_pos,
                    )
                    pygame.display.flip()
                    self.clock.tick(15)
                    continue

                action = agent.select_action(state)
                next_state, reward, terminated, truncated, step_info = env.step(action)
                collision = bool(step_info.get("collision", False))

                affect_info = agent.perceive_and_learn(
                    state=state,
                    action=action,
                    reward=reward,
                    next_state=next_state,
                    terminated=terminated,
                    agent_pos=env.agent_pos,
                    collision=collision,
                )

                hud_info = dict(step_info)
                hud_info.update(affect_info)

                updated_coord = env.state_to_coord(state)
                self.last_updated_coord = updated_coord
                if updated_coord in self.recently_updated_order:
                    self.recently_updated_order.remove(updated_coord)
                self.recently_updated_order.insert(0, updated_coord)

                state = next_state
                total_reward += reward
                steps += 1

                if collision:
                    self._animate_collision(
                        seed=seed,
                        ep=ep,
                        steps=steps,
                        total_reward=total_reward,
                        hud_info=hud_info,
                        action=action,
                        env=env,
                        agent=agent,
                        open_cells=open_cells,
                    )

                self.screen.fill(self.theme.BG)
                self._draw_board(env)
                self._draw_agent(env.agent_pos)
                self._draw_sidebar_hud(
                    seed=seed,
                    ep=ep,
                    steps=steps,
                    total_reward=total_reward,
                    hud_info=hud_info,
                    agent=agent,
                    open_cells=open_cells,
                    current_agent_pos=env.agent_pos,
                )
                pygame.display.flip()
                self.clock.tick(self.fps)

                if terminated or truncated:
                    running = False

            agent.decay_episode(ep + 1)
