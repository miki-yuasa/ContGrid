"""Six-region horizontally extended PreyPredEnv implementation."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

from pydantic import BaseModel

from contgrid.contgrid import DEFAULT_RENDER_CONFIG, RenderConfig
from contgrid.core import ActionModeConfig, Grid, WorldConfig

from .configs import (
    DEFAULT_ACTION_CONFIG,
    CircularOrbitTrajectoryConfig,
    EntityPlacementConfig,
    LinearPatrolTrajectoryConfig,
    PreyPredScenarioConfig,
    RegionEntityConfig,
    UnorderedTaskConfig,
    get_default_four_regions,
)
from .env import PreyPredEnv

_DEFAULT_22X15_LAYOUT: list[str] = [
    "######################",
    "#                    #",
    "#                    #",
    "#                    #",
    "#                    #",
    "#                    #",
    "#                    #",
    "#                    #",
    "#                    #",
    "#                    #",
    "#                    #",
    "#                    #",
    "#                    #",
    "#                    #",
    "######################",
]


def get_default_six_regions() -> list[RegionEntityConfig]:
    """Build the default 6-region configurations (3 columns x 2 rows)."""
    return [
        *get_default_four_regions(),
        RegionEntityConfig(
            region_id=4,
            bounds=(15.5, 19.5, 1.5, 5.5),
            prey=EntityPlacementConfig(
                spawn_pos="center",
                trajectory=LinearPatrolTrajectoryConfig(
                    axis="horizontal",
                    speed=0.6,
                    amplitude=0.7,
                    phase=0.0,
                ),
                size=0.25,
            ),
            predator=EntityPlacementConfig(
                spawn_pos=(18.45, 3.5),
                trajectory=CircularOrbitTrajectoryConfig(
                    orbit_center="partner_entity",
                    radius=0.95,
                    speed=0.9,
                    clockwise=False,
                    start_angle=0.0,
                ),
                size=0.25,
            ),
            min_clearance=0.2,
        ),
        RegionEntityConfig(
            region_id=5,
            bounds=(15.5, 19.5, 8.5, 12.5),
            prey=EntityPlacementConfig(
                spawn_pos="center",
                trajectory=LinearPatrolTrajectoryConfig(
                    axis="horizontal",
                    speed=1.0,
                    amplitude=1.5,
                    phase=0.0,
                ),
                size=0.25,
            ),
            predator=EntityPlacementConfig(
                spawn_pos="center",
                trajectory=LinearPatrolTrajectoryConfig(
                    axis="vertical",
                    speed=1.0,
                    amplitude=1.5,
                    phase=math.pi / 2.0,
                ),
                size=0.25,
            ),
            min_clearance=0.2,
        ),
    ]


DEFAULT_SIX_REGION_WORLD_CONFIG = WorldConfig(
    grid=Grid(layout=_DEFAULT_22X15_LAYOUT)
)

DEFAULT_SIX_REGION_SCENARIO_CONFIG = PreyPredScenarioConfig(
    regions=get_default_six_regions(),
    task=UnorderedTaskConfig(
        required_preys=[0, 1, 2, 3, 4, 5],
        capture_rewards={i: 10.0 for i in range(6)},
        completion_reward=100.0,
    ),
)


class PreyPred6EnvConfig(BaseModel):
    """Overall environment configuration for PreyPred6Env."""

    scenario_config: PreyPredScenarioConfig = DEFAULT_SIX_REGION_SCENARIO_CONFIG
    action_config: ActionModeConfig = DEFAULT_ACTION_CONFIG
    world_config: WorldConfig = DEFAULT_SIX_REGION_WORLD_CONFIG
    render_config: RenderConfig = DEFAULT_RENDER_CONFIG


class PreyPred6Env(PreyPredEnv):
    """Continuous 6-region horizontally extended prey-predator environment."""

    def __init__(
        self,
        scenario_config: PreyPredScenarioConfig
        | Mapping[str, Any] = DEFAULT_SIX_REGION_SCENARIO_CONFIG,
        world_config: WorldConfig
        | Mapping[str, Any] = DEFAULT_SIX_REGION_WORLD_CONFIG,
        render_config: RenderConfig | Mapping[str, Any] = DEFAULT_RENDER_CONFIG,
        render_mode: str | None = None,
        action_config: ActionModeConfig
        | Mapping[str, Any] = DEFAULT_ACTION_CONFIG,
        verbose: bool = False,
    ) -> None:
        super().__init__(
            scenario_config=scenario_config,
            world_config=world_config,
            render_config=render_config,
            render_mode=render_mode,
            action_config=action_config,
            verbose=verbose,
        )
