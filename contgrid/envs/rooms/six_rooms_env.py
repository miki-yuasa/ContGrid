"""SixRoomsEnv implementation — a 2x3 room variant of RoomsEnv."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from numpy.typing import NDArray
from pydantic import BaseModel

from contgrid.contgrid import DEFAULT_RENDER_CONFIG, BaseGymEnv, RenderConfig
from contgrid.core import (
    DEFAULT_ACTION_CONFIG,
    ActionModeConfig,
    Grid,
    WorldConfig,
)

from .configs import ObjConfig, RoomsScenarioConfig, SpawnConfig
from .scenario import RoomsScenario
from .spawn import PathGaussianConfig


def _build_room_obstacles(
    reward_by_room: Mapping[str, float],
    count_per_room: int = 2,
) -> list[ObjConfig]:
    """Create obstacle configurations per room from reward values."""
    return [
        ObjConfig(pos=None, reward=reward, absorbing=False, room=room)
        for room, reward in reward_by_room.items()
        for _ in range(count_per_room)
    ]


_DEFAULT_LAVA_REWARD_BY_ROOM: dict[str, float] = {
    "top_left": -1.0,
    "top_center": -1.0,
    "top_right": 0.0,
    "bottom_left": -1.0,
    "bottom_center": 0.0,
    "bottom_right": -1.0,
}

_DEFAULT_HOLE_REWARD_BY_ROOM: dict[str, float] = {
    "top_left": -1.0,
    "top_center": 0.0,
    "top_right": 0.0,
    "bottom_left": 0.0,
    "bottom_center": -1.0,
    "bottom_right": -1.0,
}

DEFAULT_SIX_ROOMS_SCENARIO_CONFIG = RoomsScenarioConfig(
    spawn_config=SpawnConfig(
        agent=(2.0, 2.0),
        goal=ObjConfig(pos=(15, 9), reward=1.0, absorbing=False),
        lavas=_build_room_obstacles(_DEFAULT_LAVA_REWARD_BY_ROOM),
        holes=_build_room_obstacles(_DEFAULT_HOLE_REWARD_BY_ROOM),
        doorways={
            "tl_tc": (6, 9),
            "tc_tr": (12, 10),
            "bl_bc": (6, 2),
            "bc_br": (12, 3),
            "tl_bl": (2, 6),
            "tc_bc": (9, 6),
            "tr_br": (16, 6),
        },
        agent_size=0.1,
        goal_size=0.35,
        lava_size=0.35,
        hole_size=0.35,
        spawn_method=PathGaussianConfig(
            gaussian_std=0.6,
            min_spacing=0.9,
            edge_buffer=0.05,
            include_agent_paths=True,
        ),
    )
)

DEFAULT_SIX_ROOMS_WORLD_CONFIG = WorldConfig(
    grid=Grid(
        layout=[
            "###################",
            "#     #     #     #",
            "#     #           #",
            "#           #     #",
            "#     #     #     #",
            "#     #     #     #",
            "## ###### ###### ##",
            "#     #     #     #",
            "#     #     #     #",
            "#     #           #",
            "#           #     #",
            "#     #     #     #",
            "###################",
        ]
    )
)


class SixRoomsEnvConfig(BaseModel):
    """Configuration for the SixRoomsEnv."""

    scenario_config: RoomsScenarioConfig = DEFAULT_SIX_ROOMS_SCENARIO_CONFIG
    action_config: ActionModeConfig = DEFAULT_ACTION_CONFIG
    world_config: WorldConfig = DEFAULT_SIX_ROOMS_WORLD_CONFIG
    render_config: RenderConfig = DEFAULT_RENDER_CONFIG


class SixRoomsEnv(BaseGymEnv[dict[str, NDArray], NDArray, RoomsScenarioConfig]):
    """Continuous Grid World with Six Rooms Environment (2x3 layout).

    Rooms are arranged in 2 rows x 3 columns:
        top_left    | top_center    | top_right
        bottom_left | bottom_center | bottom_right

    Seven staggered doorways connect adjacent rooms (4 horizontal + 3 vertical).
    """

    def __init__(
        self,
        scenario_config: (
            RoomsScenarioConfig | dict[str, Any]
        ) = DEFAULT_SIX_ROOMS_SCENARIO_CONFIG,
        world_config: (
            WorldConfig | dict[str, Any]
        ) = DEFAULT_SIX_ROOMS_WORLD_CONFIG,
        render_config: RenderConfig | dict[str, Any] = DEFAULT_RENDER_CONFIG,
        render_mode: str | None = None,
        action_config: ActionModeConfig = DEFAULT_ACTION_CONFIG,
        verbose: bool = False,
    ) -> None:
        if isinstance(scenario_config, dict):
            scenario_config = RoomsScenarioConfig(**scenario_config)
        if isinstance(world_config, dict):
            world_config = WorldConfig(**world_config)
        if isinstance(render_config, dict):
            render_config = RenderConfig(**render_config)

        scenario = RoomsScenario(
            scenario_config, world_config, env_name="contgrid/SixRooms-v0"
        )
        super().__init__(
            scenario,
            render_config=render_config,
            render_mode=render_mode,
            action_config=action_config,
            local_ratio=None,
            verbose=verbose,
        )

    def export_spawned_config(self) -> RoomsScenarioConfig:
        """Export current environment state as a RoomsScenarioConfig."""
        return self.scenario.export_spawned_config(self.world)  # type: ignore[attr-defined]

    def save_spawned_config(
        self,
        output_path: str | Path,
        *,
        format: Literal["yaml", "json"] = "yaml",
        indent: int = 2,
    ) -> RoomsScenarioConfig:
        """Save current environment state as a RoomsScenarioConfig file."""
        config = self.export_spawned_config()
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        json_dump: str = config.model_dump_json(indent=indent)
        if format == "json":
            output.write_text(json_dump, encoding="utf-8")
        else:
            # Use JSON dump to preserve field order, then convert to YAML.
            data: dict[str, Any] = yaml.safe_load(json_dump)
            yaml_text = yaml.dump(data, sort_keys=False, indent=indent)
            output.write_text(yaml_text, encoding="utf-8")
        return config
