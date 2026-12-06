from __future__ import annotations

from typing import Literal, cast

import gymnasium as gym
import numpy as np
from absl.testing import absltest, parameterized

import contgrid  # noqa: F401
from contgrid.envs.prey_pred import (
    DEFAULT_SIX_REGION_SCENARIO_CONFIG,
    AgentSpawnConfig,
    OrderedTaskConfig,
    PreyPred6Env,
    PreyPredEnv,
    PreyPredRenderConfig,
    PreyPredScenarioConfig,
    PreyPredSubtaskConfig,
    UnorderedTaskConfig,
)


class TestPreyPredEnv(absltest.TestCase):
    def test_unordered_task_completion(self) -> None:
        task_cfg = UnorderedTaskConfig(
            required_preys=[0, 2],
            capture_rewards={0: 15.0, 2: 30.0},
            completion_reward=100.0,
            step_penalty=0.0,
        )
        env = PreyPredEnv(
            scenario_config=PreyPredScenarioConfig(task=task_cfg)
        )
        self.addCleanup(env.close)
        env.reset()

        agent = env.world.agents[0]
        agent.state.pos = env.scenario.preys[0].state.pos.copy()
        env.scenario.reward(agent, env.world)
        agent.state.pos = np.array([7.0, 7.0], dtype=np.float64)
        env.scenario.reward(agent, env.world)
        agent.state.pos = env.scenario.preys[2].state.pos.copy()
        reward = env.scenario.reward(agent, env.world)

        self.assertAlmostEqual(reward, 130.0)
        self.assertTrue(env.scenario.is_success)

    def test_unconfigured_prey_reward_raises_key_error(self) -> None:
        task_cfg = UnorderedTaskConfig(
            required_preys=[0, 1],
            capture_rewards={0: 10.0},
            completion_reward=50.0,
            step_penalty=0.0,
        )
        env = PreyPredEnv(
            scenario_config=PreyPredScenarioConfig(task=task_cfg)
        )
        self.addCleanup(env.close)
        env.reset()

        agent = env.world.agents[0]
        agent.state.pos = env.scenario.preys[1].state.pos.copy()
        with self.assertRaises(KeyError):
            env.scenario.reward(agent, env.world)

    def test_ordered_task_out_of_order(self) -> None:
        task_cfg = OrderedTaskConfig(
            subtask_seq=[
                PreyPredSubtaskConfig(target_prey=1, reward=20.0),
                PreyPredSubtaskConfig(target_prey=3, reward=40.0),
            ],
            completion_reward=50.0,
            step_penalty=0.0,
        )
        env = PreyPredEnv(
            scenario_config=PreyPredScenarioConfig(task=task_cfg)
        )
        self.addCleanup(env.close)
        env.reset()

        agent = env.world.agents[0]
        agent.state.pos = env.scenario.preys[3].state.pos.copy()
        reward = env.scenario.reward(agent, env.world)

        self.assertAlmostEqual(reward, 0.0)
        self.assertEqual(env.scenario.current_subtask_idx, 0)

    def test_ordered_task_progression_and_completion(self) -> None:
        task_cfg = OrderedTaskConfig(
            subtask_seq=[
                PreyPredSubtaskConfig(target_prey=1, reward=20.0),
                PreyPredSubtaskConfig(target_prey=3, reward=40.0),
            ],
            completion_reward=50.0,
            step_penalty=0.0,
        )
        env = PreyPredEnv(
            scenario_config=PreyPredScenarioConfig(task=task_cfg)
        )
        self.addCleanup(env.close)
        env.reset()

        agent = env.world.agents[0]
        agent.state.pos = env.scenario.preys[1].state.pos.copy()
        r1 = env.scenario.reward(agent, env.world)
        agent.state.pos = np.array([7.0, 7.0], dtype=np.float64)
        env.scenario.reward(agent, env.world)
        agent.state.pos = env.scenario.preys[3].state.pos.copy()
        r2 = env.scenario.reward(agent, env.world)

        self.assertAlmostEqual(r1, 20.0)
        self.assertAlmostEqual(r2, 90.0)
        self.assertTrue(env.scenario.is_success)

    def test_stationary_prey_remains_anchored(self) -> None:
        env = PreyPredEnv()
        self.addCleanup(env.close)
        env.reset(seed=42)

        initial_pos = env.scenario.preys[0].state.pos.copy()
        for _ in range(30):
            env.step(env.action_space.sample())

        np.testing.assert_allclose(
            env.scenario.preys[0].state.pos, initial_pos, atol=1e-5
        )

    def test_predator_absorbing_collision(self) -> None:
        env = PreyPredEnv()
        self.addCleanup(env.close)
        env.reset()

        agent = env.world.agents[0]
        agent.state.pos = env.scenario.predators[0].state.pos.copy()
        reward = env.scenario.reward(agent, env.world)

        self.assertLess(reward, 0.0)
        self.assertTrue(agent.terminated)

    def test_spawn_bounds_and_clearance(self) -> None:
        cfg = PreyPredScenarioConfig(
            agent_spawn=AgentSpawnConfig(mode="random", min_clearance=0.05)
        )
        env = PreyPredEnv(scenario_config=cfg)
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=42)

        ax, ay = obs["agent_pos"]
        self.assertTrue(0.6 <= ax <= 13.4 and 0.6 <= ay <= 13.4)

        min_dist = min(
            float(np.linalg.norm(pred.state.pos - prey.state.pos))
            for prey, pred in zip(
                env.scenario.preys, env.scenario.predators, strict=True
            )
        )
        self.assertGreaterEqual(min_dist, 0.70 - 1e-4)

    def test_empty_required_preys_does_not_terminate(self) -> None:
        task_cfg = UnorderedTaskConfig(
            required_preys=[],
            step_penalty=0.0,
        )
        env = PreyPredEnv(
            scenario_config=PreyPredScenarioConfig(task=task_cfg)
        )
        self.addCleanup(env.close)
        env.reset()

        agent = env.world.agents[0]
        env.scenario.reward(agent, env.world)
        self.assertFalse(agent.terminated)
        self.assertFalse(env.scenario.is_success)


class TestPreyPred6Env(parameterized.TestCase):
    def test_gym_make_shapes_and_dynamic_clearances(self) -> None:
        env = gym.make("contgrid/PreyPred6-v0")
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=42)
        base_env = cast(PreyPred6Env, env.unwrapped)
        wl = base_env.world.grid.wall_limits

        self.assertEqual(
            (
                obs["prey_rel_pos"].shape,
                obs["predator_rel_pos"].shape,
                obs["prey_capture_counts"].shape,
                (wl.min_x, wl.max_x, wl.min_y, wl.max_y),
            ),
            ((6, 2), (6, 2), (6,), (-0.5, 21.5, -0.5, 14.5)),
        )

        min_clearance = float("inf")
        r4_radii: list[float] = []
        r4_rel_speeds: list[float] = []
        r5_dists: list[float] = []
        for _ in range(25):
            base_env.scenario.step_entities(base_env.world)
            for prey, pred in zip(
                base_env.scenario.preys,
                base_env.scenario.predators,
                strict=True,
            ):
                min_clearance = min(
                    min_clearance,
                    float(np.linalg.norm(pred.state.pos - prey.state.pos)),
                )
            p4, q4 = base_env.scenario.preys[4], base_env.scenario.predators[4]
            r4_radii.append(float(np.linalg.norm(q4.state.pos - p4.state.pos)))
            r4_rel_speeds.append(
                float(np.linalg.norm(q4.state.vel - p4.state.vel))
            )
            p5, q5 = base_env.scenario.preys[5], base_env.scenario.predators[5]
            r5_dists.append(float(np.linalg.norm(q5.state.pos - p5.state.pos)))

        self.assertGreaterEqual(min_clearance, 0.70 - 1e-4)
        np.testing.assert_allclose(
            (r4_radii, r4_rel_speeds, r5_dists),
            ([0.95] * 25, [0.9] * 25, [1.5] * 25),
            atol=1e-4,
        )

    @parameterized.named_parameters(
        ("neutral_corridor", "neutral_corridor"),
        ("random", "random"),
    )
    def test_spawn_modes(
        self, mode: Literal["neutral_corridor", "random"]
    ) -> None:
        cfg = DEFAULT_SIX_REGION_SCENARIO_CONFIG.model_copy(
            update={
                "agent_spawn": AgentSpawnConfig(mode=mode, min_clearance=0.05)
            }
        )
        env = PreyPred6Env(scenario_config=cfg)
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=7)
        ax, ay = float(obs["agent_pos"][0]), float(obs["agent_pos"][1])

        self.assertTrue(0.6 <= ax <= 20.4 and 0.6 <= ay <= 13.4)
        if mode == "neutral_corridor":
            in_padded = any(
                (r.bounds[0] - 0.5) <= ax <= (r.bounds[1] + 0.5)
                and (r.bounds[2] - 0.5) <= ay <= (r.bounds[3] + 0.5)
                for r in cfg.regions
            )
            self.assertFalse(in_padded)

    def test_six_prey_completion_and_hud_render(self) -> None:
        cfg = DEFAULT_SIX_REGION_SCENARIO_CONFIG.model_copy(
            update={
                "task": UnorderedTaskConfig(
                    required_preys=[0, 1, 2, 3, 4, 5],
                    capture_rewards={i: 10.0 for i in range(6)},
                    completion_reward=100.0,
                    step_penalty=0.0,
                ),
                "render_options": PreyPredRenderConfig(show_hud=True),
            }
        )
        env = PreyPred6Env(scenario_config=cfg, render_mode="rgb_array")
        self.addCleanup(env.close)
        env.reset(seed=0)

        agent = env.world.agents[0]
        last_reward = 0.0
        for prey in env.scenario.preys:
            agent.state.pos = prey.state.pos.copy()
            last_reward = env.scenario.reward(agent, env.world)
        frame = env.render()

        self.assertEqual((last_reward, env.scenario.is_success), (110.0, True))
        self.assertEqual(frame.ndim if frame is not None else -1, 3)


if __name__ == "__main__":
    absltest.main()
