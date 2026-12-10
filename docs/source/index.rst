.. affective-dynaq documentation master file

Affective Dyna-Q GridWorld Simulator Documentation
==================================================

Welcome to the **Affective Dyna-Q GridWorld Simulator** technical documentation.
This object-oriented research framework implements tabular Dyna-Q pathfinding
agents over a unified 2D GridWorld environment combined with agent-side
dimensional Valence-Arousal core affect perception (Feldmaier & Diepold, 2014).

Project Architecture Overview
-----------------------------
* **Maze Generation & Analysis (`src.maze`)**:
  Object-oriented procedural maze hierarchy (`BaseMazeGenerator`,
  `KruskalMazeGenerator`, `CellularAutomataMazeGenerator`, `MazeFactory`) and
  topological geodesic analysis (`MazeAnalyzer`, `MazeLayout`).

* **Unified Environment (`src.environment`)**:
  Objective `GridWorld` navigation environment decoupled from internal agent
  emotion models.

* **Agent-Side Affective Dynamics (`src.affect`)**:
  Sensory perception (`AffectiveSensor`, `SensoryObservation`) and short-term
  frequency tracking (`ClassicValenceArousal`): collision frequency
  :math:`f_{col}`, direction change frequency :math:`f_{dir}`, goal-in-sight
  visibility :math:`f_{goal}`, and distance progression :math:`f_{right}`.

* **Agent & Policies (`src.agent`, `src.policies`)**:
  Tabular `DynaQAgent` composing `QTable`, `DynaModel`, `BasePolicy`
  (`EpsilonGreedyPolicy`, `PolicyFactory`), and optional affective perception.

* **Simulation Runners & Rendering (`src.ui`, `main`)**:
  Template-method runner hierarchy (`BaseSimulationRunner`, `HeadlessRunner`,
  `GuiRunner`), `EnvironmentRenderer`, `UITheme`, `ConfigManager`, and
  `SimulatorApp`.

.. toctree::
   :maxdepth: 2
   :caption: API Reference:

   modules
