from __future__ import annotations

from typing import cast

import gymnasium as gym
import numpy as np
from absl.testing import absltest, parameterized

import contgrid  # noqa: F401
from contgrid.envs.rooms import (
    DEFAULT_SIX_ROOMS_SCENARIO_CONFIG,
    PathGaussianConfig,
    RoomsScenario,
    RoomTopology,
    SixRoomsEnv,
)

_EXPECTED_DOORWAYS = {
    "tl_tc",
    "tc_tr",
    "bl_bc",
    "bc_br",
    "tl_bl",
    "tc_bc",
    "tr_br",
}


class TestSixRoomsEnv(parameterized.TestCase):
    def test_gym_make_and_step_info(self) -> None:
        env = gym.make("contgrid/SixRooms-v0")
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=42)
        _, _, _, _, info = env.step(np.array([0.0, 0.0], dtype=np.float64))

        self.assertEqual(
            (
                obs["doorway_pos"].shape,
                obs["lava_pos"].shape,
                obs["hole_pos"].shape,
            ),
            ((7, 2), (12, 2), (12, 2)),
        )
        distances = info.get("distances", {})
        self.assertTrue(_EXPECTED_DOORWAYS.issubset(distances.keys()))
        self.assertTrue(all(distances[d] >= 0 for d in _EXPECTED_DOORWAYS))

    @parameterized.named_parameters(
        ("rust", True),
        ("python_ref", False),
    )
    def test_default_path_gaussian_spawn_rooms(self, use_rust: bool) -> None:
        scenario_cfg = DEFAULT_SIX_ROOMS_SCENARIO_CONFIG.model_copy(deep=True)
        spawn_method = scenario_cfg.spawn_config.spawn_method
        assert isinstance(spawn_method, PathGaussianConfig)
        spawn_method.use_rust = use_rust

        env = SixRoomsEnv(scenario_config=scenario_cfg)
        self.addCleanup(env.close)
        env.reset(seed=42)

        topology = RoomTopology.from_six_rooms(
            scenario_cfg.spawn_config.doorways
        )
        scenario = cast(RoomsScenario, env.scenario)
        expected_lava_rooms = [
            cfg.room for cfg in scenario_cfg.spawn_config.lavas
        ]
        expected_hole_rooms = [
            cfg.room for cfg in scenario_cfg.spawn_config.holes
        ]
        actual_lava_rooms = [
            topology.get_room(pos) for pos in scenario.lava_pos
        ]
        actual_hole_rooms = [
            topology.get_room(pos) for pos in scenario.hole_pos
        ]
        self.assertEqual(actual_lava_rooms, expected_lava_rooms)
        self.assertEqual(actual_hole_rooms, expected_hole_rooms)


class TestSixRoomTopology(parameterized.TestCase):
    def test_topology_preset_and_unknown_env(self) -> None:
        doorways = DEFAULT_SIX_ROOMS_SCENARIO_CONFIG.spawn_config.doorways
        topology = RoomTopology(doorways, env_name="contgrid/SixRooms-v0")
        self.assertLen(topology.room_boundaries, 6)
        self.assertEqual(
            (len(topology.neighbor_map), len(topology.get_neighbor_pairs())),
            (7, 10),
        )
        with self.assertRaises(ValueError):
            RoomTopology(doorways, env_name="contgrid/Unknown-v0")

    @parameterized.named_parameters(
        ("tl", (3.0, 9.0), "top_left"),
        ("tc", (9.0, 9.0), "top_center"),
        ("tr", (15.0, 9.0), "top_right"),
        ("bl", (3.0, 3.0), "bottom_left"),
        ("bc", (9.0, 3.0), "bottom_center"),
        ("br", (15.0, 3.0), "bottom_right"),
    )
    def test_six_room_get_room(
        self, pos: tuple[float, float], expected_room: str
    ) -> None:
        doorways = DEFAULT_SIX_ROOMS_SCENARIO_CONFIG.spawn_config.doorways
        topology = RoomTopology.from_six_rooms(doorways)
        self.assertEqual(topology.get_room(pos), expected_room)


if __name__ == "__main__":
    absltest.main()
