"""Compact policy/physics settings and accelerated walking curricula."""

from types import SimpleNamespace as NS
import unittest

import mujoco

from booster_mjlab.tasks.velocity.config.k1.arm_cfg import (
    booster_k1_arm_control_env_cfg,
)
from booster_mjlab.tasks.velocity.config.k1.env_cfgs import booster_k1_flat_env_cfg
from booster_mjlab.tasks.velocity.config.k1.rl_cfg import (
    booster_k1_ppo_runner_cfg,
    booster_k1_amp_ppo_runner_cfg,
)
from booster_mjlab.tasks.velocity.config.k1_parallel.env_cfgs import (
    booster_k1_parallel_flat_env_cfg,
)
from booster_mjlab.tasks.velocity.mdp.arm_control import ArmControlAction
from booster_mjlab.tasks.velocity.rl.ppo import _VelocityEntropySchedule


class CompactWalkingTests(unittest.TestCase):
    def test_head_history_and_flat_constraint_budgets(self):
        for builder, budget in (
            (booster_k1_flat_env_cfg, 192),
            (booster_k1_parallel_flat_env_cfg, 292),
        ):
            for play in (False, True):
                cfg = builder(play=play)
                self.assertEqual(cfg.sim.njmax, budget)
                self.assertEqual(cfg.observations["actor"].history_length, 5)
                spec = cfg.scene.entities["robot"].spec_fn()
                head = spec.geom("head_2_collision")
                self.assertEqual(head.type, mujoco.mjtGeom.mjGEOM_BOX)
                self.assertEqual(head.meshname, "")
                self.assertEqual(tuple(head.pos), (0.00021, -0.00010, 0.06213))
                self.assertEqual(tuple(head.size), (0.06230, 0.07834, 0.08894))
                spec.compile()

    def test_policy_sizes_and_command_milestones(self):
        for builder in (booster_k1_ppo_runner_cfg, booster_k1_amp_ppo_runner_cfg):
            cfg = builder()
            self.assertEqual(cfg.actor.hidden_dims, (256, 128, 64))
            self.assertEqual(cfg.critic.hidden_dims, (256, 128, 64))
        cfg = booster_k1_flat_env_cfg()
        stages = cfg.curriculum["command_vel"].params["velocity_stages"]
        self.assertEqual(
            [stage["step"] for stage in stages], [i * 24 for i in (0, 625, 1250, 1875)]
        )
        self.assertEqual(stages[-1]["lin_vel_x"], (-1.5, 2.5))

    def test_symmetry_only_runs_for_da_tasks(self):
        from mjlab.tasks.registry import list_tasks, load_rl_cfg

        tasks = [
            name
            for name in list_tasks()
            if name.startswith("Mjlab-Velocity-") and "-Booster-K1" in name
        ]
        self.assertIn("Mjlab-Velocity-Flat-ArmTakeover-Booster-K1", tasks)
        for task in tasks:
            with self.subTest(task=task):
                symmetry = load_rl_cfg(task).algorithm.symmetry_cfg
                if "-DA-" in task:
                    self.assertIsNotNone(symmetry)
                    self.assertTrue(symmetry.use_data_augmentation)
                    self.assertFalse(symmetry.use_mirror_loss)
                else:
                    self.assertIsNone(symmetry)

    def test_arm_and_entropy_schedules(self):
        arm = object.__new__(ArmControlAction)
        arm.cfg = booster_k1_arm_control_env_cfg(intermittent=True).actions["joint_pos"]
        arm._env = NS(common_step_counter=0)
        self.assertEqual(arm.cfg.curriculum_steps, 60000)
        for iteration, progress in ((0, 0), (1250, 0.5), (2500, 1), (5000, 1)):
            arm._env.common_step_counter = iteration * 24
            self.assertEqual(arm.motion_progress, progress)
        self.assertEqual(arm.speed_range, (2.0, 4.0))

        class Base:
            def update(self):
                return self.entropy_coef

        class Schedule(_VelocityEntropySchedule, Base):
            pass

        algorithm = Schedule()
        algorithm._entropy_env = NS(common_step_counter=0)
        algorithm._entropy_steps_per_iteration = 24
        algorithm._initial_entropy_coef = 0.01
        for iteration, coefficient in (
            (0, 0.01),
            (750, 0.00525),
            (1500, 0.0005),
            (6000, 0.0005),
            (750, 0.00525),
        ):
            algorithm._entropy_env.common_step_counter = iteration * 24
            self.assertAlmostEqual(algorithm.update(), coefficient)

    def test_kick_preserves_history_geometry_models_and_timing(self):
        from booster_mjlab.tasks.kick.env_cfg import kick_env_cfg
        from mjlab.tasks.registry import load_rl_cfg

        cfg = kick_env_cfg()
        self.assertEqual(cfg.observations["actor"].history_length, 10)
        self.assertEqual(cfg.actions["joint_pos"].curriculum_steps, 240000)
        self.assertEqual(
            cfg.curriculum["soft_landing_weight"].params["stages"][-1]["step"],
            7000 * 24,
        )
        self.assertEqual(
            cfg.scene.entities["robot"].spec_fn().geom("head_2_collision").type,
            mujoco.mjtGeom.mjGEOM_MESH,
        )
        rl = load_rl_cfg("Mjlab-Kick-Flat-ArmTakeover-DA-Muon-Booster-K1")
        self.assertEqual(rl.actor.hidden_dims, (512, 256, 128))
        self.assertEqual(rl.critic.hidden_dims, (512, 256, 128))


if __name__ == "__main__":
    unittest.main()
