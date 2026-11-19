"""RoomsScenario implementation."""

from typing import Any

import numpy as np
from gymnasium import spaces
from matplotlib.pylab import Generator
from numpy.typing import NDArray

from contgrid.core import (
    Agent,
    BaseScenario,
    Color,
    EntityState,
    Landmark,
    ResetConfig,
    SpawnPos,
    World,
    WorldConfig,
    rc2cell_pos,
)
from contgrid.core.typing import CellPosition, Position

from .configs import RoomsScenarioConfig
from .observations import (
    ClosestObsPosObsFactory,
    DoorwayDistObsFactory,
    GoalDistObsFactory,
    ObstacleDistObsFactory,
)
from .spawn import (
    FixedSpawnConfig,
    FixedSpawnStrategy,
    PathGaussianConfig,
    PathGaussianSpawnStrategy,
    SpawnStrategy,
    UniformRandomConfig,
    UniformRandomSpawnStrategy,
)


class RoomsScenario(
    BaseScenario[RoomsScenarioConfig, dict[str, NDArray[np.float64]]]
):
    """Scenario for the Rooms environment with multiple rooms and doorways."""

    def __init__(
        self,
        config: RoomsScenarioConfig,
        world_config: WorldConfig,
        env_name: str = "contgrid/Rooms-v0",
    ) -> None:
        super().__init__(config, world_config)
        self.env_name = env_name
        self.goal_thr_dist: float = (
            (config.spawn_config.goal_size + config.spawn_config.agent_size / 2)
            if config.spawn_config.goal_thr_dist is None
            else config.spawn_config.goal_thr_dist
        )
        self.lava_thr_dist: float = (
            (config.spawn_config.lava_size + config.spawn_config.agent_size / 2)
            if config.spawn_config.lava_thr_dist is None
            else config.spawn_config.lava_thr_dist
        )
        self.hole_thr_dist: float = (
            (config.spawn_config.hole_size + config.spawn_config.agent_size / 2)
            if config.spawn_config.hole_thr_dist is None
            else config.spawn_config.hole_thr_dist
        )

        self.doorways: dict[str, NDArray[np.float64]] = {
            name: np.array(pos, dtype=np.float64)
            for name, pos in config.spawn_config.doorways.items()
        }

        self.doorway_pos: NDArray[np.float64] = np.array(
            list(self.doorways.values()), dtype=np.float64
        )

        self.spawn_strategy = self._create_spawn_strategy()

        # self.room_scale: float = max(
        #     self.world_config.grid.width, self.world_config.grid.height
        # )
        self.room_scale: float = 1.0

        self.goal_dist_obs_factory = GoalDistObsFactory(
            room_scale=self.room_scale,
            dist_mode=config.observation_config.goal_dist,
        )
        self.doorway_dist_obs_factory = DoorwayDistObsFactory(
            room_scale=self.room_scale,
            dist_mode=config.observation_config.doorway_dist,
        )
        self.lava_dist_obs_factory = ObstacleDistObsFactory(
            room_scale=self.room_scale,
            dist_mode=config.observation_config.obs_dist,
            name="lava_dist",
        )
        self.hole_dist_obs_factory = ObstacleDistObsFactory(
            room_scale=self.room_scale,
            dist_mode=config.observation_config.obs_dist,
            name="hole_dist",
        )
        self.closest_obs_pos_obs_factory = ClosestObsPosObsFactory(
            room_scale=self.room_scale,
            enabled=config.observation_config.closest_obs_pos,
        )

    def _require_config(self) -> RoomsScenarioConfig:
        if self.config is None:
            raise RuntimeError("Scenario config is not initialized.")
        return self.config

    @staticmethod
    def _to_position_tuple(pos: NDArray[np.float64]) -> Position:
        return (float(pos[0]), float(pos[1]))

    def export_spawned_config(self, world: World) -> RoomsScenarioConfig:
        """Export current world state as a RoomsScenarioConfig.

        Captures current spawned positions for agent, goal, lavas, and holes,
        while preserving all other configuration fields.
        """
        config = self._require_config().model_copy(deep=True)

        config.spawn_config.spawn_method = (
            FixedSpawnConfig()
        )  # Override to fixed since we're exporting specific positions

        if world.agents:
            config.spawn_config.agent = self._to_position_tuple(
                world.agents[0].state.pos
            )

        config.spawn_config.goal.pos = self._to_position_tuple(
            self.goal.state.pos
        )

        for lava_cfg, lava_landmark in zip(
            config.spawn_config.lavas,
            self.lavas,
            strict=False,
        ):
            lava_cfg.pos = self._to_position_tuple(lava_landmark.state.pos)

        for hole_cfg, hole_landmark in zip(
            config.spawn_config.holes,
            self.holes,
            strict=False,
        ):
            hole_cfg.pos = self._to_position_tuple(hole_landmark.state.pos)

        return config

    def _create_spawn_strategy(self) -> SpawnStrategy:
        """Factory method to create appropriate spawn strategy."""
        config = self._require_config()
        method_config = config.spawn_config.spawn_method
        match method_config:
            case FixedSpawnConfig():
                return FixedSpawnStrategy()
            case PathGaussianConfig():
                return PathGaussianSpawnStrategy(method_config)
            case UniformRandomConfig():
                return UniformRandomSpawnStrategy(method_config)
            case _:
                raise ValueError(
                    f"Unknown spawn method config: {type(method_config)}"
                )

    def init_agents(
        self, world: World, np_random: Generator | None = None
    ) -> list[Agent]:
        """Initialize the agent entities for the scenario."""
        config = self._require_config()
        agent = Agent(
            name="agent_0",
            size=config.spawn_config.agent_size,
            color=Color.SKY_BLUE.name,
            u_range=config.spawn_config.agent_u_range,
        )
        return [agent]

    def init_landmarks(
        self, world: World, np_random: Generator | None = None
    ) -> list[Landmark]:
        """Initialize goal, lava, and hole landmarks for the scenario."""
        config = self._require_config()
        self.init_free_cells: list[CellPosition] = [
            rc2cell_pos((p[0], p[1]), world.grid.height_cells)
            for p in np.argwhere(world.numeric_grid == 0).tolist()
        ]

        # Initialize the goal
        self.goal = Landmark(
            name="goal",
            size=config.spawn_config.goal_size,
            collide=False,
            color=Color.GREEN.name,
            state=EntityState(
                pos=np.array(config.spawn_config.goal.pos, dtype=np.float64)
            ),
            reset_config=ResetConfig(
                spawn_pos=self._format_spawn_pos(config.spawn_config.goal.pos)
            ),
        )

        # Initialize lava landmarks
        self.lavas = [
            Landmark(
                name=f"lava_{i}",
                size=config.spawn_config.lava_size,
                collide=False,
                color=Color.ORANGE.name,
                state=EntityState(pos=np.array(obj_cfg.pos, dtype=np.float64)),
                hatch="xx" if obj_cfg.reward < 0 else "",
                reset_config=ResetConfig(
                    spawn_pos=self._format_spawn_pos(obj_cfg.pos)
                ),
            )
            for i, obj_cfg in enumerate(config.spawn_config.lavas)
        ]

        # Initialize holes
        self.holes = [
            Landmark(
                name=f"hole_{i}",
                size=config.spawn_config.hole_size,
                color=Color.PURPLE.name,
                collide=False,
                state=EntityState(pos=np.array(obj_cfg.pos, dtype=np.float64)),
                hatch="xx" if obj_cfg.reward < 0 else "",
                reset_config=ResetConfig(
                    spawn_pos=self._format_spawn_pos(obj_cfg.pos)
                ),
            )
            for i, obj_cfg in enumerate(config.spawn_config.holes)
        ]

        return [self.goal, *self.lavas, *self.holes]

    def _format_spawn_pos(
        self, spawn_pos: SpawnPos
    ) -> Position | list[Position] | None:
        match spawn_pos:
            case list():
                return [(float(pos[0]), float(pos[1])) for pos in spawn_pos]
            case tuple():
                return (float(spawn_pos[0]), float(spawn_pos[1]))
            case None:
                return None
            case _:
                raise ValueError("Invalid spawn_pos type")

    def reset_world(self, world: World, np_random: Generator) -> None:
        """Reset the world, ensuring agents are reset before landmarks.

        This override is necessary because obstacle spawning strategies need
        to know the agent's position to avoid overlapping spawns.
        """
        self._pre_reset_world(world, np_random)
        # Reset agents first so landmarks can validate spawn vs. agent pos
        world.agents = self.reset_agents(world, np_random)
        # Reset landmarks (obstacles) using agent position
        world.landmarks = self.reset_landmarks(world, np_random)
        self._post_reset_world(world, np_random)

    def _pre_reset_world(self, world: World, np_random: Generator) -> None:
        """Prepare free_cells and exclude fixed obstacle positions."""
        self._require_config()
        self.free_cells: list[CellPosition] = self.init_free_cells.copy()

        # Remove fixed obstacle positions from free_cells to prevent overlap
        self._remove_fixed_positions_from_free_cells()

    def _remove_fixed_positions_from_free_cells(self) -> None:
        """Remove fixed obstacle positions from free_cells list."""
        # Goal position
        self._remove_spawn_pos_from_free_cells(self.goal.reset_config.spawn_pos)

        # Lava positions
        for lava in self.lavas:
            self._remove_spawn_pos_from_free_cells(lava.reset_config.spawn_pos)

        # Hole positions
        for hole in self.holes:
            self._remove_spawn_pos_from_free_cells(hole.reset_config.spawn_pos)

    def _remove_spawn_pos_from_free_cells(self, spawn_pos: SpawnPos) -> None:
        """Remove a spawn position (or list of positions) from free_cells."""
        formatted_pos = self._format_spawn_pos(spawn_pos)
        if formatted_pos is None:
            return

        positions_to_remove = (
            formatted_pos
            if isinstance(formatted_pos, list)
            else [formatted_pos]
        )
        for pos in positions_to_remove:
            self.free_cells = [
                cell for cell in self.free_cells if cell != pos
            ]

    def reset_agents(
        self, world: World, np_random: np.random.Generator
    ) -> list[Agent]:
        """Reset agent positions using configured coords or free cells."""
        config = self._require_config()
        for agent in world.agents:
            agent.reset(np_random)
            if config.spawn_config.agent is not None:
                agent.state.pos = np.array(
                    config.spawn_config.agent, dtype=np.float64
                )
            else:
                chose_cell_idx = np_random.choice(len(self.free_cells))
                new_pos: CellPosition = self.free_cells[chose_cell_idx]
                agent.state.pos = np.array(
                    [new_pos[0], new_pos[1]], dtype=np.float64
                )
                self.free_cells.pop(chose_cell_idx)

        return world.agents

    def reset_landmarks(
        self, world: World, np_random: np.random.Generator
    ) -> list[Landmark]:
        """Reset landmarks using the configured spawn strategy."""
        self._reset_goal(world, np_random)
        agent_pos = world.agents[0].state.pos if world.agents else None

        # Spawn obstacles using strategy pattern
        self._spawn_obstacles(world, np_random, agent_pos)

        # Store positions for observations
        self.wall_pos = np.array(
            world.wall_collision_checker.wall_centers, dtype=np.float64
        )
        self.wall_bounds = world.wall_collision_checker.wall_bounds
        self.cell_size = world.grid.cell_size

        return world.landmarks

    def _reset_goal(self, world: World, np_random: np.random.Generator) -> None:
        """Reset the goal landmark to a new position."""
        goal_pos: Position = self._choose_new_pos(
            self.goal.reset_config.spawn_pos, self.free_cells, np_random
        )
        self.free_cells = [
            cell for cell in self.free_cells if cell != goal_pos
        ]

        self.goal_pos = np.array((goal_pos[0], goal_pos[1]), dtype=np.float64)
        self.goal.state.pos = self.goal_pos.copy()

    def _spawn_obstacles(
        self,
        world: World,
        np_random: np.random.Generator,
        agent_pos: NDArray[np.float64] | None,
    ) -> None:
        """Spawn obstacles (lavas and holes) using configured strategy."""
        config = self._require_config()
        max_spawn_attempts = 100

        # Clear previous episode obstacle positions so they do not constrain
        # current-episode placement.
        for lm in self.lavas + self.holes:
            lm.state.pos = np.array([], dtype=np.float64)

        # Spawn lavas
        lava_positions = self._spawn_obstacle_type(
            obstacle_type="lava",
            obstacles=self.lavas,
            obstacle_configs=config.spawn_config.lavas,
            world=world,
            np_random=np_random,
            agent_pos=agent_pos,
            max_attempts=max_spawn_attempts,
        )

        # Spawn holes
        hole_positions = self._spawn_obstacle_type(
            obstacle_type="hole",
            obstacles=self.holes,
            obstacle_configs=config.spawn_config.holes,
            world=world,
            np_random=np_random,
            agent_pos=agent_pos,
            max_attempts=max_spawn_attempts,
        )

        # Store for observations
        self.lava_pos = (
            np.array(lava_positions, dtype=np.float64)
            if lava_positions
            else np.array([], dtype=np.float64).reshape(0, 2)
        )
        self.hole_pos = (
            np.array(hole_positions, dtype=np.float64)
            if hole_positions
            else np.array([], dtype=np.float64).reshape(0, 2)
        )

    def _spawn_obstacle_type(
        self,
        obstacle_type: str,
        obstacles: list[Landmark],
        obstacle_configs: list,
        world: World,
        np_random: np.random.Generator,
        agent_pos: NDArray[np.float64] | None,
        max_attempts: int,
    ) -> list[Position]:
        """Spawn a specific type of obstacle with fallback strategy."""
        config = self._require_config()

        # Try spawning with configured strategy
        positions: list[Position] = []
        for _ in range(max_attempts):
            positions = self.spawn_strategy.spawn_obstacles(
                num_obstacles=len(obstacles),
                obstacle_type=obstacle_type,
                world=world,
                scenario=self,
                np_random=np_random,
                agent_pos=agent_pos,
                obstacle_configs=obstacle_configs,
            )
            if len(obstacles) == len(positions):
                break

        # Fallback to uniform random sampling if needed
        if len(positions) < len(obstacles):
            fallback_strategy = UniformRandomSpawnStrategy(
                UniformRandomConfig(min_spacing=0.9)
            )
            remaining_configs = obstacle_configs[len(positions) :]
            additional_positions = fallback_strategy.spawn_obstacles(
                num_obstacles=len(obstacles) - len(positions),
                obstacle_type=obstacle_type,
                world=world,
                scenario=self,
                np_random=np_random,
                agent_pos=agent_pos,
                obstacle_configs=remaining_configs,
            )
            positions.extend(additional_positions)

        # Update obstacle positions with safety check for agent distance
        obstacle_radius = (
            config.spawn_config.lava_size
            if obstacle_type == "lava"
            else config.spawn_config.hole_size
        )
        agent_radius = config.spawn_config.agent_size
        min_agent_distance = obstacle_radius + agent_radius

        valid_positions: list[Position] = []
        for i, pos in enumerate(positions):
            if i < len(obstacles):
                pos_array = np.array(pos, dtype=np.float64)
                position_is_valid = True

                # Verify distance from agent and re-spawn if too close
                if agent_pos is not None:
                    dist = np.linalg.norm(pos_array - agent_pos)
                    if dist < min_agent_distance:
                        # Find a position that's far enough from agent
                        found_valid_cell = False
                        for cell in self.free_cells:
                            cell_dist = np.linalg.norm(
                                np.array(cell) - agent_pos
                            )
                            if cell_dist >= min_agent_distance:
                                pos_array = np.array(cell, dtype=np.float64)
                                if cell in self.free_cells:
                                    self.free_cells.remove(cell)
                                found_valid_cell = True
                                break

                        if not found_valid_cell:
                            # No valid position found; skip this obstacle
                            position_is_valid = False

                if position_is_valid:
                    obstacles[i].state.pos = pos_array
                    valid_positions.append(tuple(pos_array))

        return valid_positions

    def _post_reset_world(self, world: World, np_random: Generator) -> None:
        """Post-reset: find and cache closest obstacles to the agent."""
        agent = world.agents[0]
        self.closest_lava_pos = self._find_closest_obstacle(
            agent.state.pos, self.lava_pos
        )
        self.closest_hole_pos = self._find_closest_obstacle(
            agent.state.pos, self.hole_pos
        )

    def _find_closest_obstacle(
        self,
        agent_pos: NDArray[np.float64],
        obstacle_positions: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Find the position of the closest obstacle to the agent."""
        if len(obstacle_positions) == 0:
            return np.array([], dtype=np.float64)

        distances = np.linalg.norm(obstacle_positions - agent_pos, axis=1)
        closest_idx = int(np.argmin(distances))
        return obstacle_positions[closest_idx]

    @classmethod
    def _choose_new_pos(
        cls,
        spawn_pos: SpawnPos,
        free_cells: list[CellPosition],
        np_random: Generator,
    ) -> Position:
        new_pos: Position
        match spawn_pos:
            case tuple() as pos:
                new_pos = (pos[0], pos[1])
            case list() as pos_list if pos_list:
                cell_pos_list: list[CellPosition] = pos_list  # type: ignore
                available_pos: list[CellPosition] = list(
                    set(cell_pos_list) & set(free_cells)
                )
                if available_pos:
                    chose_cell_idx = np_random.choice(len(available_pos))
                    new_pos = available_pos[chose_cell_idx]
                else:
                    chose_cell_idx = np_random.choice(len(free_cells))
                    new_pos = free_cells[chose_cell_idx]
            case None:
                chose_cell_idx = np_random.choice(len(free_cells))
                new_pos = free_cells[chose_cell_idx]
            case _:
                raise ValueError("Invalid spawn_pos type")
        return new_pos

    def get_closest(
        self, pos: NDArray[np.float64], objects: NDArray[np.float64]
    ) -> tuple[float, int]:
        """Return the distance to the closest object from the given position."""
        if len(objects) == 0:
            return np.inf, -1
        dists = np.linalg.norm(objects - pos, axis=1)
        return np.min(dists), np.argmin(dists, axis=0)

    def observation(
        self, agent: Agent, world: World
    ) -> dict[str, NDArray[np.float64]]:
        """Build the agent-centric observation dictionary."""
        obs = {}
        obs["agent_pos"] = agent.state.pos.copy() / self.room_scale
        obs["agent_vel"] = agent.state.vel.copy() / self.room_scale
        obs["goal_pos"] = (
            self.goal_pos.copy() - agent.state.pos.copy()
        ) / self.room_scale
        lava_pos = (
            self.lava_pos.copy() - agent.state.pos.copy()
        ) / self.room_scale
        # Sort by distance so obs stays invariant to lava ordering
        if len(lava_pos) > 0:
            lava_distances = np.linalg.norm(lava_pos, axis=1)
            sorted_indices = np.argsort(lava_distances)
            lava_pos = lava_pos[sorted_indices]
        obs["lava_pos"] = lava_pos
        hole_pos = (
            self.hole_pos.copy() - agent.state.pos.copy()
        ) / self.room_scale
        if len(hole_pos) > 0:
            hole_distances = np.linalg.norm(hole_pos, axis=1)
            sorted_indices = np.argsort(hole_distances)
            hole_pos = hole_pos[sorted_indices]
        obs["hole_pos"] = hole_pos
        obs["doorway_pos"] = (
            self.doorway_pos.copy() - agent.state.pos.copy()
        ) / self.room_scale
        # Wall distances in cardinal order: top, right, bottom, left
        wall_dists = self._get_wall_distances(agent.state.pos, self.wall_pos)
        obs["wall_dist"] = wall_dists
        obs |= self.goal_dist_obs_factory.observation(agent, self.goal_pos)
        obs |= self.lava_dist_obs_factory.observation(agent, self.lava_pos)
        obs |= self.hole_dist_obs_factory.observation(agent, self.hole_pos)
        obs |= self.doorway_dist_obs_factory.observation(
            agent, self.doorway_pos
        )
        obs |= self.closest_obs_pos_obs_factory.observation(
            agent, self.lava_pos, self.hole_pos
        )
        return obs

    def observation_space(self, agent: Agent, world: World) -> spaces.Space:
        """Return the Gymnasium observation space for an agent."""
        wall_limits = world.grid.wall_limits
        low_bound = np.array((wall_limits.min_x, wall_limits.min_y))
        high_bound = np.array((wall_limits.max_x, wall_limits.max_y))
        rel_low_bound = low_bound - high_bound
        rel_high_bound = high_bound - low_bound
        # if self.room_scale != 1:
        #     low_bound = np.array((-1.0, -1.0))
        #     high_bound = np.array((1.0, 1.0))
        num_lavas = len(self.lavas)
        num_holes = len(self.holes)
        max_dist = float(np.linalg.norm(high_bound - low_bound))

        obs_space_dict: dict[str, spaces.Space] = {
            "agent_pos": spaces.Box(
                low=low_bound, high=high_bound, shape=(2,), dtype=np.float64
            ),
            "agent_vel": spaces.Box(
                low=-max_dist, high=max_dist, shape=(2,), dtype=np.float64
            ),
            "goal_pos": spaces.Box(
                low=rel_low_bound,
                high=rel_high_bound,
                shape=(2,),
                dtype=np.float64,
            ),
            "lava_pos": spaces.Box(
                low=np.stack([rel_low_bound] * num_lavas)
                if num_lavas > 0
                else np.array([], dtype=np.float64),
                high=np.stack([rel_high_bound] * num_lavas)
                if num_lavas > 0
                else np.array([], dtype=np.float64),
                dtype=np.float64,
            ),
            "hole_pos": spaces.Box(
                low=np.stack([rel_low_bound] * num_holes)
                if num_holes > 0
                else np.array([], dtype=np.float64),
                high=np.stack([high_bound] * num_holes)
                if num_holes > 0
                else np.array([], dtype=np.float64),
                dtype=np.float64,
            ),
            "doorway_pos": spaces.Box(
                low=np.array([rel_low_bound] * len(self.doorways))
                if len(self.doorways) > 0
                else np.array([], dtype=np.float64),
                high=np.array([rel_high_bound] * len(self.doorways))
                if len(self.doorways) > 0
                else np.array([], dtype=np.float64),
                dtype=np.float64,
            ),
            "wall_dist": spaces.Box(
                low=0.0, high=max_dist, shape=(4,), dtype=np.float64
            ),
        }
        obs_space_dict |= self.goal_dist_obs_factory.obs_space_dict(max_dist)
        obs_space_dict |= self.lava_dist_obs_factory.obs_space_dict(
            num_lavas, max_dist
        )
        obs_space_dict |= self.hole_dist_obs_factory.obs_space_dict(
            num_holes, max_dist
        )
        obs_space_dict |= self.doorway_dist_obs_factory.obs_space_dict(
            len(self.doorways), max_dist
        )
        obs_space_dict |= self.closest_obs_pos_obs_factory.obs_space_dict()
        return spaces.Dict(obs_space_dict)

    def reward(self, agent: Agent, world: World) -> float:
        """Compute step reward and update agent termination flags."""
        config = self._require_config()
        lava_min_dist, lava_idx = self.get_closest(
            agent.state.pos, self.lava_pos
        )
        hole_min_dist, hole_idx = self.get_closest(
            agent.state.pos, self.hole_pos
        )
        goal_dist = np.linalg.norm(agent.state.pos - self.goal_pos)

        if agent.terminated:
            reward = 0.0
        elif goal_dist < self.goal_thr_dist:
            reward = config.spawn_config.goal.reward
            agent.terminated = config.spawn_config.goal.absorbing
        elif lava_min_dist < self.lava_thr_dist and lava_idx != -1:
            reward = config.spawn_config.lavas[lava_idx].reward
            agent.terminated = config.spawn_config.lavas[lava_idx].absorbing
        elif hole_min_dist < self.hole_thr_dist and hole_idx != -1:
            reward = config.spawn_config.holes[hole_idx].reward
            agent.terminated = config.spawn_config.holes[hole_idx].absorbing
        else:
            reward = 0.0

        if not agent.terminated:
            reward -= config.reward_config.step_penalty

        return reward

    def info(self, agent: Agent, world: World) -> dict:
        """Build auxiliary episode diagnostics and distance metrics."""
        info_dict: dict[str, Any] = {}
        info_dict["terminated"] = agent.terminated

        d_lv, _ = self.get_closest(agent.state.pos, self.lava_pos)
        d_hl, _ = self.get_closest(agent.state.pos, self.hole_pos)
        d_gl = np.linalg.norm(agent.state.pos - self.goal_pos)

        # Handle cases where there are no obstacles
        d_lava_closest = (
            np.linalg.norm(agent.state.pos - self.closest_lava_pos)
            if len(self.closest_lava_pos) > 0
            else np.inf
        )
        d_hole_closest = (
            np.linalg.norm(agent.state.pos - self.closest_hole_pos)
            if len(self.closest_hole_pos) > 0
            else np.inf
        )

        doorway_distances = {
            name: np.linalg.norm(agent.state.pos - pos)
            for name, pos in self.doorways.items()
        }

        info_dict["distances"] = {
            "lava": d_lv,
            "hole": d_hl,
            "goal": d_gl,
            "closest_lava": d_lava_closest,
            "closest_hole": d_hole_closest,
        } | doorway_distances

        info_dict["is_success"] = bool(d_gl < self.goal_thr_dist)
        info_dict["thresholds"] = {
            "goal": self.goal_thr_dist,
            "lava": self.lava_thr_dist,
            "hole": self.hole_thr_dist,
        }
        info_dict["prohibited_actions"] = self._get_prohibited_actions(
            agent, self.wall_pos
        )

        return info_dict

    def _get_doorway_distances(self, agent: Agent) -> NDArray[np.float64]:
        return np.array(
            [
                np.linalg.norm(agent.state.pos - pos)
                for pos in self.doorways.values()
            ],
            dtype=np.float64,
        )

    def _get_wall_distances(
        self,
        agent_pos: NDArray[np.float64],
        wall_positions: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Calculate distances to the nearest wall in four cardinal directions.

        Only considers walls that are actually in the agent's path (i.e., whose
        perpendicular extent overlaps with the agent's position). This ignores
        non-blocking walls in other rooms along the same cardinal direction.

        Returns distances in order: [top, right, bottom, left].
        """
        if len(self.wall_bounds) == 0:
            return (
                np.array([np.inf, np.inf, np.inf, np.inf], dtype=np.float64)
                / self.room_scale
            )

        agent_x, agent_y = agent_pos[0], agent_pos[1]
        # wall_bounds columns: [min_x, max_x, min_y, max_y]
        w_min_x = self.wall_bounds[:, 0]
        w_max_x = self.wall_bounds[:, 1]
        w_min_y = self.wall_bounds[:, 2]
        w_max_y = self.wall_bounds[:, 3]

        # Walls aligned horizontally with the agent (x within wall extent)
        x_aligned = (w_min_x <= agent_x) & (agent_x <= w_max_x)
        # Walls aligned vertically with the agent (y within wall extent)
        y_aligned = (w_min_y <= agent_y) & (agent_y <= w_max_y)

        # Top: x-aligned walls whose bottom edge is above the agent
        top_mask = x_aligned & (w_min_y > agent_y)
        top_dist = (
            float(np.min(w_min_y[top_mask] - agent_y))
            if np.any(top_mask)
            else np.inf
        )

        # Bottom: x-aligned walls whose top edge is below the agent
        bottom_mask = x_aligned & (w_max_y < agent_y)
        bottom_dist = (
            float(np.min(agent_y - w_max_y[bottom_mask]))
            if np.any(bottom_mask)
            else np.inf
        )

        # Right: y-aligned walls whose left edge is to the right of agent
        right_mask = y_aligned & (w_min_x > agent_x)
        right_dist = (
            float(np.min(w_min_x[right_mask] - agent_x))
            if np.any(right_mask)
            else np.inf
        )

        # Left: y-aligned walls whose right edge is to the left of agent
        left_mask = y_aligned & (w_max_x < agent_x)
        left_dist = (
            float(np.min(agent_x - w_max_x[left_mask]))
            if np.any(left_mask)
            else np.inf
        )

        wall_dists = np.array(
            [top_dist, right_dist, bottom_dist, left_dist], dtype=np.float64
        )
        return wall_dists / self.room_scale

    def _get_prohibited_actions(
        self, agent: Agent, wall_positions: NDArray[np.float64]
    ) -> list[int]:
        """Determine which actions are prohibited due to wall proximity.

        Returns a list of action indices that would cause collision with walls.
        For discrete action spaces with n actions (where n is divisible by 4),
        assumes actions are arranged in a circular pattern starting from top (0)
        going clockwise. For continuous action spaces, returns empty list.

        Action mapping for n actions (n % 4 == 0):
        - Top: index 0
        - Right: index n//4
        - Bottom: index n//2
        - Left: index 3*n//4

        Examples:
        - 4 actions: [0=top, 1=right, 2=bottom, 3=left]
        - 8 actions: [0=top, 2=right, 4=bottom, 6=left]
        - 16 actions: [0=top, 4=right, 8=bottom, 12=left]
        """
        config = self._require_config()

        # Return empty list if no action space set or if continuous
        if self.action_space_ref is None or not isinstance(
            self.action_space_ref, spaces.Discrete
        ):
            return []

        n_actions = int(self.action_space_ref.n)

        wall_dists = self._get_wall_distances(agent.state.pos, wall_positions)
        collision_threshold = config.spawn_config.agent_size / 2

        # Check which cardinal directions are blocked
        blocked_directions = {
            "top": wall_dists[0] < collision_threshold,
            "right": wall_dists[1] < collision_threshold,
            "bottom": wall_dists[2] < collision_threshold,
            "left": wall_dists[3] < collision_threshold,
        }

        prohibited: list[int] = []

        # Map cardinal directions to action indices based on action space size
        # Assumes circular ordering starting from top (0) going clockwise
        # Pattern: top=0, right=n/4, bottom=n/2, left=3n/4
        if n_actions >= 4 and n_actions % 4 == 0:
            action_indices = {
                "right": 0,
                "top": n_actions // 4,
                "left": n_actions // 2,
                "bottom": (3 * n_actions) // 4,
            }

            for direction, is_blocked in blocked_directions.items():
                if is_blocked:
                    prohibited.append(action_indices[direction])
        # Action spaces not divisible by 4 have no clear cardinal mapping

        return prohibited
