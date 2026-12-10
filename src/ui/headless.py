"""Object-oriented headless CLI simulation runner."""

from typing import List
from src.agent.dyna_q import DynaQAgent
from src.environment.gridworld import GridWorld
from src.maze.validation import MazeLayout
from src.ui.base_runner import BaseSimulationRunner


class HeadlessRunner(BaseSimulationRunner):
    """Terminal-based headless runner for multi-seed GridWorld benchmarks."""

    def run(self) -> None:
        """Execute multi-seed headless simulations and export environment reports."""
        print("=" * 70)
        print(f"STARTING DYNA-Q SIMULATION: {self.experiment_name.upper()} (HEADLESS)")
        if self.group_name and str(self.group_name).strip().lower() not in ("", "none"):
            print(f"Group: {str(self.group_name).strip()}")
        affect_label = "enabled" if self.use_affect else "disabled"
        print(
            f"Generator: {self.generator_name} | Grid: {self.height}x{self.width} "
            f"| Affective Sensor: {affect_label}"
        )
        print(
            f"Policy: {self.policy_strategy} ({self.policy_mode}) "
            f"| Alpha: {self.alpha} ({self.alpha_mode})"
        )
        print(
            f"Seeds: {self.seeds} | Episodes per seed: {self.episodes} "
            f"| Planning steps: {self.planning_steps}"
        )
        print("=" * 70)

        for seed_idx, seed in enumerate(self.seeds, start=1):
            print(f"\n--- Running Seed [{seed}] ({seed_idx}/{len(self.seeds)}) ---")

            layout = self._build_maze_layout(seed)
            print(
                f"Start: {layout.start_pos} -> Goal: {layout.goal_pos} "
                f"| Max Geodesic Distance: {layout.geodesic_distance}"
            )

            self._export_environment_report(layout, seed)

            env = self._build_environment(layout)
            agent = self._build_agent(env, layout, seed)
            self._run_seed_episodes(env, agent, layout, seed)

            agent.reset()
            print("Reset agent Q-table, learning rate, and policy for next independent seed.")

        print("\n" + "=" * 70)
        print("ALL SEEDS AND ENVIRONMENT REPORTS COMPLETED SUCCESSFULLY.")
        print("=" * 70)

    def _run_seed_episodes(
        self,
        env: GridWorld,
        agent: DynaQAgent,
        layout: MazeLayout,
        seed: int,
    ) -> None:
        """Run all training episodes for a single fixed seed."""
        _ = layout
        log_interval = max(1, self.episodes // 5)

        for ep in range(1, self.episodes + 1):
            state, _ = env.reset(seed=seed)
            agent.start_episode()

            total_reward = 0.0
            steps = 0
            collisions = 0
            valences: List[float] = []
            arousals: List[float] = []

            curr_alpha = agent.alpha
            curr_eps = agent.epsilon

            while True:
                action = agent.select_action(state)
                next_state, reward, terminated, truncated, step_info = env.step(action)
                collision = bool(step_info.get("collision", False))
                if collision:
                    collisions += 1

                affect_info = agent.perceive_and_learn(
                    state=state,
                    action=action,
                    reward=reward,
                    next_state=next_state,
                    terminated=terminated,
                    agent_pos=env.agent_pos,
                    collision=collision,
                )

                if "valence" in affect_info:
                    valences.append(float(affect_info["valence"]))
                    arousals.append(float(affect_info["arousal"]))

                state = next_state
                total_reward += reward
                steps += 1

                if terminated or truncated:
                    break

            agent.decay_episode(ep + 1)

            if ep % log_interval == 0 or ep == 1 or ep == self.episodes:
                avg_v = sum(valences) / len(valences) if valences else 0.0
                avg_a = sum(arousals) / len(arousals) if arousals else 0.0
                status_str = "GOAL REACHED" if not truncated else "TRUNCATED"
                print(
                    f"  Ep {ep:2d}/{self.episodes} | Steps: {steps:4d} | "
                    f"Reward: {total_reward:6.1f} | Collisions: {collisions:2d} | "
                    f"Alpha: {curr_alpha:.4f} | Eps: {curr_eps:.4f} | "
                    f"Avg V: {avg_v:+.3f} | Avg A: {avg_a:+.3f} | {status_str}"
                )
