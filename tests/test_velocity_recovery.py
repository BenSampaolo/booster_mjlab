"""Recovery hazard and command lifecycle checks using the real velocity term."""

import math
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from booster_mjlab.tasks.velocity.config.k1.env_cfgs import booster_k1_flat_env_cfg
from booster_mjlab.tasks.velocity.mdp.recovery import (
    FALL_ANGLE,
    RecoveryVelocityCommandCfg,
    fall_probability,
    fell_over,
)


def environment():
    data = NS(
        projected_gravity_b=torch.tensor([[0.0, 0.0, -0.5], [0.0, 0.0, -0.5]]),
        root_link_lin_vel_b=torch.zeros(2, 3),
        root_link_ang_vel_b=torch.zeros(2, 3),
        heading_w=torch.zeros(2),
    )
    return NS(
        num_envs=2,
        device="cpu",
        step_dt=0.02,
        common_step_counter=1000 * 24,
        scene={"robot": NS(data=data)},
    )


def command(env):
    cfg = RecoveryVelocityCommandCfg(
        entity_name="robot",
        resampling_time_range=(3.0, 8.0),
        heading_command=False,
        rel_standing_envs=0.0,
        rel_heading_envs=0.0,
        rel_forward_envs=0.0,
        ranges=RecoveryVelocityCommandCfg.Ranges(
            lin_vel_x=(1.0, 1.0),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(0.0, 0.0),
        ),
    )
    term = cfg.build(env)
    term.reset(torch.tensor([0, 1]))
    return term


class RecoveryTests(unittest.TestCase):
    def test_linear_hazard_and_tilt_threshold(self):
        env = environment()
        for iteration, probability in (
            (0, 0.02),
            (1000, 0.02),
            (1437.5, 0.0125),
            (1875, 0.005),
            (2500, 0.005),
            (1000, 0.02),
        ):
            env.common_step_counter = iteration * 24
            self.assertAlmostEqual(fall_probability(env), probability)
        self.assertAlmostEqual(FALL_ANGLE, math.pi / 4)
        env.common_step_counter = 1875 * 24
        env.scene["robot"].data.projected_gravity_b[:, 2] = torch.tensor(
            [
                -math.cos(math.radians(44)),
                -math.cos(math.radians(46)),
            ]
        )
        with patch("torch.rand", return_value=torch.zeros(2)):
            self.assertEqual(fell_over(env).tolist(), [False, True])
        with patch("torch.rand", return_value=torch.full((2,), 0.006)):
            self.assertFalse(fell_over(env).any())

    @patch("torch.rand", new=lambda *size, **kwargs: torch.full(size, 0.4, **kwargs))
    def test_per_step_trigger_latch_resampling_and_release(self):
        env = environment()
        term = command(env)
        with patch("torch.rand_like", return_value=torch.tensor([0.039, 0.04])):
            term.compute(0.02)
        torch.testing.assert_close(term.command[:, 0], torch.tensor([0.0, 1.0]))
        # Unselected falls get another chance, without needing a new fall.
        with patch("torch.rand_like", return_value=torch.tensor([0.99, 0.01])):
            term.compute(0.02)
        self.assertEqual(term.command.count_nonzero(), 0)
        term.time_left.zero_()
        with patch("torch.rand_like", return_value=torch.ones(2)):
            term.compute(0.02)
        self.assertEqual(term.command.count_nonzero(), 0)
        env.scene["robot"].data.projected_gravity_b[0, 2] = -1.0
        with patch("torch.rand_like", return_value=torch.ones(2)):
            term.compute(0.02)
        torch.testing.assert_close(term.command[:, 0], torch.tensor([1.0, 0.0]))

    def test_curriculum_and_reset_compute_do_not_trigger(self):
        env = environment()
        term = command(env)
        with patch("torch.rand_like", return_value=torch.zeros(2)):
            env.common_step_counter = 1000 * 24 - 1
            term.compute(0.02)
            self.assertFalse(term._standing.any())
            env.common_step_counter += 1
            term.compute(0.0)
            self.assertFalse(term._standing.any())
            term.compute(torch.tensor([0.0, 0.02]))
            self.assertEqual(term._standing.tolist(), [False, True])
        term.reset(torch.tensor([0]))
        with patch("torch.rand_like", return_value=torch.zeros(1)):
            term.compute(0.0, torch.tensor([0]))
        self.assertEqual(term._standing.tolist(), [False, True])
        self.assertEqual(term.command[1].count_nonzero(), 0)
        term.reset(torch.tensor([1]))
        self.assertFalse(term._standing.any())

    def test_manual_controls_take_precedence(self):
        env = environment()
        term = command(env)
        with patch("torch.rand_like", return_value=torch.zeros(2)):
            term.compute(0.02)
            self.assertTrue(term._standing.all())
            term._joystick_enabled = NS(value=True)
            term._joystick_get_env_idx = lambda: 0
            term._joystick_sliders = [NS(value=x) for x in (0.7, 0.1, -0.2)]
            term.compute(0.02)
            self.assertFalse(term._standing.any())
            torch.testing.assert_close(
                term.command, torch.tensor([[0.7, 0.1, -0.2]]).repeat(2, 1)
            )
            term._joystick_enabled.value = False
            env._play_randomization_enabled = False
            term.compute(0.02)
            self.assertFalse(term._standing.any())

    def test_kicking_keeps_its_previous_behavior(self):
        from mjlab.tasks.velocity import mdp
        from booster_mjlab.mdp.terminations import stochastic_bad_orientation
        from booster_mjlab.tasks.kick.env_cfg import kick_env_cfg

        cfg = kick_env_cfg()
        self.assertEqual(
            (cfg.sim.mujoco.solver, cfg.sim.mujoco.iterations), ("newton", 10)
        )
        self.assertIs(cfg.curriculum["soft_landing_weight"].func, mdp.reward_curriculum)
        hazard = cfg.terminations["fell_over"].params
        self.assertIs(hazard["condition"], stochastic_bad_orientation)
        self.assertAlmostEqual(hazard["limit_angle"], math.radians(70))
        self.assertEqual(hazard["probability"], 0.02)
        self.assertNotIn("torque_load", cfg.rewards)

    def test_shared_task_wiring_and_safety(self):
        for play in (False, True):
            cfg = booster_k1_flat_env_cfg(play=play)
            self.assertIsInstance(cfg.commands["twist"], RecoveryVelocityCommandCfg)
            self.assertIs(cfg.terminations["fell_over"].func, fell_over)
            self.assertNotIn("illegal_contact", cfg.terminations)
            self.assertIn("excessive_velocity", cfg.terminations)


if __name__ == "__main__":
    unittest.main()
