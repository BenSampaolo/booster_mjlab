"""CPU checks: python -m unittest discover -s tests -p 'test_velocity_*.py'."""

import math
from types import SimpleNamespace as NS
import unittest

import torch
from mjlab.managers.reward_manager import RewardManager

from booster_mjlab.tasks.velocity.config.k1.env_cfgs import (
    booster_k1_flat_env_cfg,
    booster_k1_rough_env_cfg,
)
from booster_mjlab.tasks.velocity.config.k1.arm_cfg import (
    booster_k1_arm_control_env_cfg,
)
from booster_mjlab.tasks.velocity.config.k1_parallel.env_cfgs import (
    booster_k1_parallel_rough_env_cfg,
)
from booster_mjlab.tasks.velocity.mdp.curriculums import (
    reward_weight_linear,
    terrain_levels_linear,
)
from booster_mjlab.tasks.velocity.mdp.rewards import (
    ScheduledTorqueLoad,
    penalty_multiplier,
    scheduled_joint_acceleration,
    scheduled_mechanical_power,
)


def environment():
    robot = NS(
        indexing=NS(joint_v_adr=torch.tensor([1, 2])),
        data=NS(
            joint_vel=torch.tensor([[3.0, -4.0], [-3.0, 4.0]]),
            joint_acc=torch.tensor([[2.0, 3.0], [4.0, 5.0]]),
        ),
    )
    return NS(
        num_envs=2,
        device="cpu",
        step_dt=0.02,
        common_step_counter=0,
        _sim_step_counter=0,
        max_episode_length_s=20,
        scene={"robot": robot},
        sim=NS(
            data=NS(qfrc_actuator=torch.tensor([[99.0, 2.0, 3.0], [99.0, -2.0, -3.0]]))
        ),
    )


class VelocitySchedules(unittest.TestCase):
    def test_linear_penalties_and_restored_clock(self):
        env = environment()
        for step, scale in (
            (0, 1),
            (15000, 1.5),
            (30000, 2),
            (45000, 2.5),
            (60000, 3),
            (120000, 3),
            (15000, 1.5),
        ):
            env.common_step_counter = step
            self.assertEqual(penalty_multiplier(env), scale)
            torch.testing.assert_close(
                scheduled_joint_acceleration(env), torch.tensor([13.0, 41.0]) * scale
            )
            # Absolute power per joint: opposing signs must not cancel.
            torch.testing.assert_close(
                scheduled_mechanical_power(env),
                torch.tensor([18.0, 18.0]) * (1 + 0.75 * (scale - 1)),
            )

    def test_load_time_constant_caching_and_partial_reset(self):
        env = environment()
        load = ScheduledTorqueLoad(None, env)
        for step in range(100):
            env._sim_step_counter = 4 * step
            env.common_step_counter = step
            first = load(env)
            torch.testing.assert_close(load(env), first)
        expected = 13 * (1 - math.exp(-1))
        torch.testing.assert_close(load.load.sum(-1), torch.full((2,), expected))
        load.reset(torch.tensor([0]))
        torch.testing.assert_close(load.load.sum(-1), torch.tensor([0.0, expected]))
        # A restored clock can move backwards; it must still trigger an update.
        env.common_step_counter = 0
        env._sim_step_counter = 0
        load(env)
        self.assertGreater(load.load[0].sum().item(), 0)
        load.reset()
        self.assertEqual(load.load.sum().item(), 0)

    def test_real_reward_manager_dt_and_reset(self):
        env = environment()
        cfg = booster_k1_flat_env_cfg()
        names = ("joint_acceleration", "torque_load", "mechanical_power")
        manager = RewardManager({name: cfg.rewards[name] for name in names}, env)
        env.common_step_counter = 30000
        expected = (
            -1e-7 * torch.tensor([13.0, 41.0]) - 1e-4 * 13 * (1 - math.exp(-0.02 / 2))
        ) * 2 * 0.02 - 2e-4 * 18 * 1.75 * 0.02
        torch.testing.assert_close(manager.compute(0.02), expected)
        manager.reset(torch.tensor([0]))
        load = manager.get_term_cfg("torque_load").func.load
        self.assertEqual(load[0].sum().item(), 0)
        self.assertGreater(load[1].sum().item(), 0)

    def test_soft_landing_interpolation_and_clamping(self):
        cfg = booster_k1_flat_env_cfg()
        term = cfg.curriculum["soft_landing_weight"]
        reward = cfg.rewards["soft_landing"]
        env = NS(reward_manager=NS(get_term_cfg=lambda name: reward))
        for iteration, weight in (
            (0, -0.001),
            (250, -0.001),
            (625, -0.00325),
            (1000, -0.0055),
            (1750, -0.01),
            (5000, -0.01),
            (1000, -0.0055),
        ):
            env.common_step_counter = iteration * 24
            reward_weight_linear(env, torch.tensor([0]), **term.params)
            self.assertAlmostEqual(reward.weight, weight)

    def test_terrain_linear_reset_rows_and_play(self):
        origins = torch.arange(60.0).reshape(10, 2, 3)
        terrain = NS(
            terrain_origins=origins,
            terrain_levels=torch.zeros(2, dtype=torch.long),
            terrain_types=torch.tensor([0, 1]),
            env_origins=origins[0].clone(),
            cfg=NS(terrain_generator=NS(curriculum=True)),
        )
        env = NS(scene=NS(terrain=terrain), common_step_counter=0)
        for step, level in (
            (0, 0),
            (15000, 2),
            (30000, 4),
            (60000, 9),
            (120000, 9),
            (0, 0),
        ):
            env.common_step_counter = step
            terrain_levels_linear(env, torch.tensor([0]))
            self.assertEqual(terrain.terrain_levels.tolist(), [level, 0])
            torch.testing.assert_close(terrain.env_origins[0], origins[level, 0])
            torch.testing.assert_close(terrain.env_origins[1], origins[0, 1])
        terrain.cfg.terrain_generator.curriculum = False
        env.common_step_counter = 240000
        terrain_levels_linear(env, torch.tensor([0, 1]))
        self.assertEqual(terrain.terrain_levels.tolist(), [0, 0])

    def test_shared_configs(self):
        builders = (
            booster_k1_flat_env_cfg,
            booster_k1_rough_env_cfg,
            booster_k1_parallel_rough_env_cfg,
            lambda play: booster_k1_arm_control_env_cfg(intermittent=True, play=play),
        )
        for builder in builders:
            for play in (False, True):
                cfg = builder(play=play)
                self.assertEqual(
                    (cfg.sim.mujoco.solver, cfg.sim.mujoco.iterations), ("cg", 6)
                )
                self.assertEqual(cfg.rewards["action_rate_l2"].weight, -0.05)
                for name, weight in (
                    ("joint_acceleration", -1e-7),
                    ("torque_load", -1e-4),
                    ("mechanical_power", -2e-4),
                ):
                    self.assertEqual(cfg.rewards[name].weight, weight)
        rough = booster_k1_rough_env_cfg()
        self.assertEqual(rough.scene.terrain.max_init_terrain_level, 0)
        self.assertIs(rough.curriculum["terrain_levels"].func, terrain_levels_linear)
        self.assertNotIn("terrain_levels", booster_k1_flat_env_cfg().curriculum)


if __name__ == "__main__":
    unittest.main()
