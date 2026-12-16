"""Walking command coverage and ground-supported low-height incentives."""

import math
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from booster_mjlab.tasks.velocity.mdp.recovery import RecoveryVelocityCommandCfg
from booster_mjlab.tasks.velocity.mdp.rewards import low_ground_supported_height


def command_term(n):
    env = NS(
        num_envs=n,
        device="cpu",
        step_dt=0.02,
        scene={"robot": NS(data=NS())},
    )
    cfg = RecoveryVelocityCommandCfg(
        entity_name="robot",
        resampling_time_range=(3, 8),
        heading_command=False,
        ranges=RecoveryVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.5, 2.5),
            lin_vel_y=(-1.5, 1.5),
            ang_vel_z=(-math.pi, math.pi),
        ),
    )
    return cfg.build(env)


class WalkingCommandsHeightTests(unittest.TestCase):
    def test_command_mixture_ranges_and_acceleration(self):
        torch.manual_seed(19)
        n = 20_000
        term = command_term(n)
        ids = torch.arange(n)
        for bounds in ((-0.5, 0.5), (-math.pi, math.pi)):
            term.cfg.ranges.ang_vel_z = bounds
            term._resample_command(ids)
            c = term.command
            x, y, w = c.unbind(-1)
            masks = [
                (c == 0).all(-1),
                (x == 0) & (y == 0) & (w != 0),
                (x != 0) & (y == 0) & (w == 0),
                (x == 0) & (y != 0) & (w == 0),
                (x != 0) & (y != 0) & (w != 0),
            ]
            for mask, fraction in zip(masks, (0.2, 0.1, 0.2, 0.1, 0.4)):
                self.assertAlmostEqual(
                    mask.float().mean().item(), fraction, delta=0.015
                )
            self.assertTrue(((x >= -1.5) & (x <= 2.5)).all())
            self.assertTrue((y.abs() <= 1.5).all())
            self.assertTrue(((w >= bounds[0]) & (w <= bounds[1])).all())
            self.assertTrue(
                (torch.linalg.vector_norm(c[:, :2], dim=-1) * w.abs() <= 3.00001).all()
            )
            self.assertFalse(term.is_heading_env.any())
            self.assertFalse(term.is_world_env.any())
            self.assertTrue((x[masks[2]] < 0).any())

    def test_modest_turns_and_partial_resampling(self):
        term = command_term(4)
        term.vel_command_b.fill_(7)
        term.cfg.ranges.lin_vel_x = (2.0, 2.0)
        term.cfg.ranges.lin_vel_y = (1.0, 1.0)
        with patch("torch.rand", side_effect=[torch.tensor([0.7, 0.9]), torch.ones(2)]):
            term._resample_command(torch.tensor([0, 2]))
        torch.testing.assert_close(term.command[[1, 3]], torch.full((2, 3), 7.0))
        self.assertAlmostEqual(term.command[0, 2].item(), 0.5)
        self.assertAlmostEqual(term.command[2, 2].item(), 3 / math.sqrt(5), places=5)
        term._env._play_randomization_enabled = False
        term._resample_command(torch.tensor([0, 2]))
        self.assertEqual(term.command[[0, 2]].count_nonzero(), 0)

    def test_low_running_free_but_splayed_sitting_and_lying_cost(self):
        heights = torch.tensor([0.20, 0.20, 0.20, 0.40, 0.30, 0.20, 0.20])
        tilts = torch.deg2rad(torch.tensor([0.0, 0.0, 90.0, 90.0, 90.0, 45.0, 52.5]))
        gravity = torch.zeros(7, 3)
        gravity[:, 2] = -torch.cos(tilts)
        env = NS(
            scene={
                "robot": NS(data=NS(projected_gravity_b=gravity)),
                "height": NS(data=NS(heights=heights[:, None])),
                "contact": NS(
                    data=NS(found=torch.tensor([[0], [1], [0], [1], [0], [0], [0]]))
                ),
            }
        )
        cost = low_ground_supported_height(env, "height", "contact")
        torch.testing.assert_close(
            cost, torch.tensor([0.0, 1.0, 1.0, 0.0, 0.5, 0.0, 0.5])
        )

    def test_height_weight_ramp_and_restored_clock(self):
        from booster_mjlab.tasks.velocity.config.k1.env_cfgs import (
            booster_k1_flat_env_cfg,
        )

        cfg = booster_k1_flat_env_cfg()
        term = cfg.curriculum["low_height_weight"]
        reward = cfg.rewards["low_ground_supported_height"]
        env = NS(reward_manager=NS(get_term_cfg=lambda name: reward))
        for iteration, weight in (
            (0, -0.3),
            (1250, -1.65),
            (2500, -3),
            (5000, -3),
            (625, -0.975),
        ):
            env.common_step_counter = iteration * 24
            term.func(env, torch.tensor([0]), **term.params)
            self.assertAlmostEqual(reward.weight, weight)

    def test_walking_variants_and_kick_isolation(self):
        from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

        for name in list_tasks():
            if not name.startswith("Mjlab-Velocity-") or "-Booster-K1" not in name:
                continue
            with self.subTest(task=name):
                self.assertEqual(load_rl_cfg(name).algorithm.gamma, 0.995)
                for play in (False, True):
                    cfg = load_env_cfg(name, play=play)
                    self.assertFalse(cfg.commands["twist"].heading_command)
                    self.assertEqual(
                        cfg.rewards["low_ground_supported_height"].weight, -0.3
                    )
                    scan = next(
                        s for s in cfg.scene.sensors if s.name == "base_height_scan"
                    )
                    self.assertEqual(scan.pattern.size, (0, 0))
        kick = "Mjlab-Kick-Flat-ArmTakeover-DA-Muon-Booster-K1"
        self.assertEqual(load_rl_cfg(kick).algorithm.gamma, 0.99)
        cfg = load_env_cfg(kick)
        self.assertNotIn("low_ground_supported_height", cfg.rewards)
        self.assertNotIn("low_height_weight", cfg.curriculum)
        self.assertFalse(any(s.name == "base_height_scan" for s in cfg.scene.sensors))


if __name__ == "__main__":
    unittest.main()
