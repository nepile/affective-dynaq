"""Abstract Template-Method base runner for multi-seed Dyna-Q simulations."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from src.affect.sensor import AffectiveSensor
from src.affect.va_classic import ClassicValenceArousal
from src.agent.dyna_q import DynaQAgent
from src.environment.gridworld import GridWorld
from src.maze.base import MazeFactory
from src.maze.validation import MazeAnalyzer, MazeLayout
from src.policies import PolicyFactory
from src.ui.renderer import EnvironmentRenderer


class BaseSimulationRunner(ABC):
    """Abstract base class coordinating multi-seed GridWorld simulations.

    Encapsulates configuration parsing, procedural maze generation, environment
    report rendering, unified GridWorld instantiation, and DynaQAgent assembly.
    Subclasses implement concrete execution modes (Headless CLI vs Pygame GUI).
    """

    def __init__(self, config: Dict[str, Dict[str, Any]]) -> None:
        """Parse simulation configuration sections and initialize EnvironmentRenderer.

        Args:
            config (Dict[str, Dict[str, Any]]): Nested configuration dictionary.
        """
        self.config = config
        self.env_cfg = config.get("environment", {})
        self.agent_cfg = config.get("agent", {})
        self.exploration_cfg = config.get("exploration", {})
        self.affect_cfg = config.get("affect", {})
        self.sys_cfg = config.get("system", {})

        # Environment parameters
        self.generator_name: str = str(self.env_cfg.get("generator", "kruskal")).strip()
        self.height: int = int(self.env_cfg.get("height", 9))
        self.width: int = int(self.env_cfg.get("width", 9))
        self.max_steps: int = int(self.env_cfg.get("max_steps", 2000))
        self.step_reward: float = float(self.env_cfg.get("step_reward", -0.1))
        self.goal_reward: float = float(self.env_cfg.get("goal_reward", 100.0))
        raw_coll = self.env_cfg.get("collision_reward", None)
        self.collision_reward: Optional[float] = (
            float(raw_coll) if raw_coll is not None else self.step_reward
        )
        self.seeds: List[int] = self._parse_seeds(self.env_cfg.get("seeds", [1]))

        # Agent & learning parameters
        self.episodes: int = int(self.agent_cfg.get("episodes", 20))
        self.alpha: float = float(self.agent_cfg.get("alpha", 0.01))
        self.alpha_mode: str = str(self.agent_cfg.get("alpha_mode", "static")).strip().lower()
        self.alpha_init: float = float(self.agent_cfg.get("alpha_init", 0.1))
        self.alpha_min: float = float(self.agent_cfg.get("alpha_min", 0.005))
        self.alpha_decay: float = float(self.agent_cfg.get("alpha_decay", 0.95))
        self.gamma: float = float(self.agent_cfg.get("gamma", 0.95))
        self.planning_steps: int = int(self.agent_cfg.get("planning_steps", 50))

        # Policy display labels
        self.policy_strategy: str = str(
            self.exploration_cfg.get("strategy", "epsilon_greedy")
        ).strip()
        self.policy_mode: str = str(self.exploration_cfg.get("mode", "static")).strip()

        # Agent-side affective appraisal toggle
        self.use_affect: bool = self._resolve_use_affect()

        # System & environment report parameters
        self.group_name: Optional[str] = self.sys_cfg.get("group_name", None)
        self.experiment_name: str = str(
            self.sys_cfg.get("experiment_name", "dyna_q_default")
        ).strip()
        self.reports_dir: str = str(self.sys_cfg.get("reports_dir", "reports")).strip()
        self.save_images: bool = (
            str(self.sys_cfg.get("save_env_images", "true")).strip().lower() == "true"
        )
        self.save_env_in_exp: bool = (
            str(self.sys_cfg.get("save_env_in_experiment_dir", "true")).strip().lower() == "true"
        )
        self.show_env_info: bool = (
            str(self.sys_cfg.get("show_env_info", "true")).strip().lower() == "true"
        )

        self.renderer = EnvironmentRenderer()

    @staticmethod
    def _parse_seeds(raw_seeds: Any) -> List[int]:
        """Parse seed specification from list, tuple, comma-separated string, or int."""
        if isinstance(raw_seeds, str):
            return [int(s.strip()) for s in raw_seeds.split(",") if s.strip()]
        if isinstance(raw_seeds, (list, tuple)):
            return [int(s) for s in raw_seeds]
        return [int(raw_seeds)]

    def _resolve_use_affect(self) -> bool:
        """Determine whether agent-side Valence-Arousal perception is enabled."""
        if "enabled" in self.affect_cfg:
            return str(self.affect_cfg["enabled"]).strip().lower() == "true"
        env_type = str(self.env_cfg.get("env_type", "classic_va")).strip().lower()
        return env_type in ("classic_va", "affective", "va_classic")

    def _build_maze_layout(self, seed: int) -> MazeLayout:
        """Generate a maze for seed and compute its start, goal, and shortest path."""
        generator = MazeFactory.create(
            generator_name=self.generator_name,
            height=self.height,
            width=self.width,
        )
        grid = generator.generate(seed=seed)
        return MazeAnalyzer.analyze(grid)

    def _export_environment_report(self, layout: MazeLayout, seed: int) -> Optional[str]:
        """Save visual PNG report of the generated environment if configured."""
        if not self.save_images:
            return None
        dest_path = self.renderer.resolve_image_path(
            reports_dir=self.reports_dir,
            experiment_name=self.experiment_name,
            generator_name=self.generator_name,
            seed=seed,
            save_in_experiment_dir=self.save_env_in_exp,
            group_name=self.group_name,
        )
        saved_path = self.renderer.save_image(
            layout=layout,
            generator_name=self.generator_name,
            seed=seed,
            save_path=dest_path,
            show_env_info=self.show_env_info,
        )
        print(f"Saved environment figure: {saved_path}")
        return saved_path

    def _build_environment(self, layout: MazeLayout) -> GridWorld:
        """Instantiate the unified objective GridWorld for a MazeLayout."""
        return GridWorld(
            grid=layout.grid,
            start_pos=layout.start_pos,
            goal_pos=layout.goal_pos,
            step_reward=self.step_reward,
            goal_reward=self.goal_reward,
            collision_reward=self.collision_reward,
            max_steps=self.max_steps,
        )

    def _build_agent(
        self,
        env: GridWorld,
        layout: MazeLayout,
        seed: int,
    ) -> DynaQAgent:
        """Construct DynaQAgent with PolicyFactory and optional AffectiveSensor."""
        policy = PolicyFactory.create(self.exploration_cfg, seed=seed)

        sensor: Optional[AffectiveSensor] = None
        affect_model: Optional[ClassicValenceArousal] = None
        bias_reward = False

        if self.use_affect:
            sensor = AffectiveSensor(
                grid=layout.grid,
                start_pos=layout.start_pos,
                goal_pos=layout.goal_pos,
            )
            affect_model = ClassicValenceArousal(
                nu=float(self.affect_cfg.get("nu", 0.2)),
                theta1=float(self.affect_cfg.get("theta1", 0.2)),
                theta2=float(self.affect_cfg.get("theta2", 0.2)),
                kappa=float(self.affect_cfg.get("kappa", 0.15)),
            )
            bias_reward = (
                str(self.affect_cfg.get("bias_reward_with_affect", "false")).strip().lower()
                == "true"
            )

        return DynaQAgent(
            num_states=env.num_states,
            num_actions=env.num_actions,
            alpha=self.alpha,
            alpha_mode=self.alpha_mode,
            alpha_init=self.alpha_init,
            alpha_min=self.alpha_min,
            alpha_decay=self.alpha_decay,
            gamma=self.gamma,
            planning_steps=self.planning_steps,
            policy=policy,
            sensor=sensor,
            affect_model=affect_model,
            bias_reward_with_affect=bias_reward,
            seed=seed,
        )

    @abstractmethod
    def run(self) -> None:
        """Execute the full simulation across all configured seeds."""
