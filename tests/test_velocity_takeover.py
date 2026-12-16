"""Episode-level takeover selection and partial-reset isolation."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

from booster_mjlab.tasks.velocity.mdp.arm_control import (
    ArmControlAction,
    BodyJointPositionAction,
)
from booster_mjlab.tasks.velocity.config.k1.arm_cfg import (
    booster_k1_arm_control_env_cfg,
)


def reset_fixture(n, probability=0.2, intermittent=True):
    term = ArmControlAction.__new__(ArmControlAction)
    term.cfg = NS(single_takeover_probability=probability, intermittent=intermittent)
    term._env = NS(step_dt=0.02)
    term.arm_ids = torch.arange(8)
    term._entity = NS(
        data=NS(joint_pos=torch.zeros(n, 8), encoder_bias=torch.zeros(n, 8)),
        set_joint_position_target=Mock(),
    )
    for name in ("_arm_target", "_start", "_end", "_goal"):
        setattr(term, name, torch.zeros(n, 8))
    for name in (
        "_elapsed",
        "_duration",
        "_length",
        "_position",
        "_velocity",
        "_speed",
        "_turn_time_left",
    ):
        setattr(term, name, torch.zeros(n))
    for name in ("_phase", "_reversals_left"):
        setattr(term, name, torch.zeros(n, dtype=torch.long))
    for name in (
        "_outward",
        "_backward",
        "arm_override",
        "arm_rate_valid",
        "_has_action",
    ):
        setattr(term, name, torch.zeros(n, dtype=torch.bool))
    return term


class TakeoverTests(unittest.TestCase):
    @patch.object(BodyJointPositionAction, "reset")
    def test_probability_boundary_and_partial_reset(self, _parent_reset):
        term = reset_fixture(2)
        with patch("torch.rand_like", return_value=torch.tensor([0.199, 0.2])):
            term.reset()
        self.assertTrue(150 <= term._duration[0] <= 400)
        self.assertTrue(torch.isinf(term._duration[1]))
        self.assertFalse(term.arm_override.any())
        original = term._duration[0].clone()
        with patch("torch.rand_like", return_value=torch.tensor([0.1])):
            term.reset(torch.tensor([1]))
        self.assertEqual(term._duration[0], original)
        self.assertTrue(torch.isfinite(term._duration[1]))

    @patch.object(BodyJointPositionAction, "reset")
    def test_twenty_percent_and_legacy_behavior(self, _parent_reset):
        torch.manual_seed(7)
        term = reset_fixture(5000)
        term.reset()
        self.assertAlmostEqual(
            torch.isfinite(term._duration).float().mean().item(), 0.2, delta=0.02
        )
        for probability, intermittent in ((None, True), (0.0, False)):
            term = reset_fixture(8, probability, intermittent)
            term.reset()
            self.assertTrue(torch.isfinite(term._duration).all())
            self.assertEqual(term.arm_override.tolist(), [not intermittent] * 8)

    def test_configs_and_kick_isolation(self):
        from booster_mjlab.tasks.kick.env_cfg import kick_env_cfg

        for play in (False, True):
            cfg = booster_k1_arm_control_env_cfg(intermittent=True, play=play)
            self.assertEqual(cfg.actions["joint_pos"].single_takeover_probability, 0.2)
            cfg = booster_k1_arm_control_env_cfg(intermittent=False, play=play)
            self.assertIsNone(cfg.actions["joint_pos"].single_takeover_probability)
        self.assertIsNone(
            kick_env_cfg().actions["joint_pos"].single_takeover_probability
        )


if __name__ == "__main__":
    unittest.main()
