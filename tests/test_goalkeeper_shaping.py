"""CPU checks for goalkeeper-only shaping adaptations."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from test_goalkeeper_kicks import environment
from booster_mjlab.tasks.goalkeeper.command import KickCommand, KickCommandCfg
from booster_mjlab.tasks.goalkeeper.env_cfg import goalkeeper_env_cfg
from booster_mjlab.tasks.goalkeeper.shaping import Approach, DirectedStrike


class ShapingTests(TestCase):
    def setup_command(self):
        env = environment()
        env.scene.env_origins.zero_()
        env.scene["ball"].data.root_link_pos_w[:, 0] = 0.6
        cmd = KickCommand(KickCommandCfg(), env)
        cmd.set_command([0, 1], (4.0, 0.0), 1.0)
        return env, cmd

    def test_approach_progress_reset_cancel_and_false_commands(self):
        env, cmd = self.setup_command()
        reward = Approach(None, env)
        with patch("booster_mjlab.tasks.goalkeeper.shaping._command", return_value=cmd):
            self.assertTrue((reward(env) == 0).all())
            self.assertTrue((reward(env) == 0).all())
            env.scene["robot"].data.root_link_pos_w[:, 0] += 0.01
            self.assertTrue((reward(env) > 0).all())
            self.assertTrue((reward(env) == 0).all())
            env.scene["robot"].data.root_link_pos_w[:, 0] -= 0.01
            self.assertTrue((reward(env) < 0).all())
            cmd.cancel([0, 1])
            self.assertTrue((reward(env) == 0).all())
            cmd.set_command([0, 1], (0.0, 4.0), 1.0)
            self.assertTrue((reward(env) == 0).all())
            reward.reset()
            self.assertTrue((reward(env) == 0).all())
            env.scene["ball"].data.root_link_pos_w[:, 0] = 5
            self.assertTrue((reward(env) == 0).all())
            cmd.age[:] = 0
            self.assertTrue((reward(env) == 0).all())

    def test_directed_strike_pulse_and_cancel(self):
        env, cmd = self.setup_command()
        robot = env.scene["robot"].data
        robot.site_pos_w = torch.zeros(2, 2, 3)
        robot.site_pos_w[:, :, 0] = 0.4
        robot.site_lin_vel_w = torch.zeros(2, 2, 3)
        robot.site_lin_vel_w[:, :, 0] = 1
        robot.root_link_lin_vel_w = torch.zeros(2, 3)
        robot.root_link_ang_vel_w = torch.zeros(2, 3)
        cfg = SimpleNamespace(name="robot", site_ids=slice(None))
        reward = DirectedStrike(None, env)
        with patch("booster_mjlab.tasks.goalkeeper.shaping._command", return_value=cmd):
            self.assertTrue((reward(env, cfg) == 0).all())
            cmd.samples[:] = 1
            cmd.age[:] = env.step_dt
            self.assertTrue((reward(env, cfg) == 0).all())
            cmd.active[:] = False
            cmd.samples[:] = 5
            cmd.bonus[:] = 1
            self.assertTrue((reward(env, cfg) == 1 / env.step_dt).all())
            cmd.bonus.zero_()
            self.assertTrue((reward(env, cfg) == 0).all())
            cmd.cancel([0, 1])
            self.assertTrue((reward(env, cfg) == 0).all())
            reward.reset()
            cmd.set_command([0, 1], (4.0, 0.0), 0.1)
            robot.site_lin_vel_w.zero_()
            self.assertTrue(torch.isfinite(reward(env, cfg)).all())
            self.assertTrue((reward.previous == 0).all())
            # A foot carried rigidly by the body earns no swing score.
            robot.site_lin_vel_w[:, :, 0] = 1
            robot.root_link_lin_vel_w[:, 0] = 1
            reward(env, cfg)
            self.assertTrue((reward.previous == 0).all())

    def test_inherited_safety_and_ground_gated_slip(self):
        for play in (False, True):
            cfg = goalkeeper_env_cfg(play=play)
            self.assertEqual(cfg.rewards["joint_limits"].weight, -1)
            self.assertEqual(cfg.terminations["excessive_velocity"].params,
                             {"max_base_speed": 10, "max_joint_speed": 60})
            slip = cfg.rewards["foot_slip"]
            self.assertEqual(slip.weight, -0.2)
            self.assertEqual(slip.params["asset_cfg"].site_names, ("left_foot", "right_foot"))
            self.assertIn("feet_ground_contact", {s.name for s in cfg.scene.sensors})
            env = environment()
            env.scene["feet_ground_contact"] = SimpleNamespace(
                data=SimpleNamespace(found=torch.tensor([[1., 0.], [0., 0.]])))
            env.scene["robot"].data.site_lin_vel_w = torch.ones(2, 2, 3)
            value = slip.func(env, SimpleNamespace(name="robot", site_ids=slice(None)))
            torch.testing.assert_close(value, torch.tensor([2., 0.]))
