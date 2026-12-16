"""CPU checks for the shared action-rate, joint-acceleration and load ramp."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from mjlab.envs import mdp as common
from mjlab.managers.reward_manager import RewardManager

from test_goalkeeper_kicks import environment
from booster_mjlab.tasks.goalkeeper import mdp
from booster_mjlab.tasks.goalkeeper.env_cfg import goalkeeper_env_cfg
from booster_mjlab.tasks.goalkeeper.history import history_env_cfg
from booster_mjlab.tasks.goalkeeper.shaping import scheduled_penalty


class PenaltyTests(TestCase):
    def test_schedule_endpoints_interpolation_and_restore(self):
        env = environment()
        raw = torch.tensor([2.0, 5.0])
        penalty = Mock(return_value=raw)
        for iteration, multiplier in (
            (0, 1.0), (2500, 1.3125), (5000, 2.0), (7500, 2.6875),
            (10000, 3.0), (30000, 3.0), (0, 1.0), (5000, 2.0),
        ):
            env.common_step_counter = iteration * 24
            torch.testing.assert_close(scheduled_penalty(env, penalty), multiplier * raw)
        torch.testing.assert_close(raw, torch.tensor([2.0, 5.0]))
        self.assertEqual(penalty.call_count, 8)

    def test_real_penalties_and_reward_manager_scaling(self):
        env = environment()
        action = SimpleNamespace(arm_action_ids=[1], arm_rate_valid=torch.tensor([True, False]))
        env.action_manager = SimpleNamespace(
            action=torch.tensor([[1.0, 2.0], [1.0, 2.0]]),
            prev_action=torch.zeros(2, 2),
            get_term={"joint_pos": action}.__getitem__,
        )
        env.scene["robot"].data.joint_acc = torch.tensor([[2.0, 3.0], [4.0, 5.0]])
        load = SimpleNamespace(load=torch.tensor([[1.0, 2.0], [3.0, 4.0]]), update=Mock())
        cfg = goalkeeper_env_cfg()
        terms = {name: cfg.rewards[name] for name in ("action_rate", "joint_acc", "tiredness")}
        manager = RewardManager(terms, env)
        # Arm differences retain 3x weighting, and are excluded during overrides.
        expected = {
            "action_rate": torch.tensor([13.0, 1.0]),
            "joint_acc": torch.tensor([13.0, 41.0]),
            "tiredness": torch.tensor([3.0, 7.0]),
        }
        with patch.object(mdp, "state", return_value=load):
            for iteration, factor in ((0, 1), (5000, 2), (10000, 3)):
                env.common_step_counter = iteration * 24
                for name, term in terms.items():
                    torch.testing.assert_close(term.func(env, **term.params), expected[name] * factor)
                weighted = sum(terms[name].weight * value for name, value in expected.items())
                torch.testing.assert_close(manager.compute(env.step_dt), weighted * factor * env.step_dt)
        load.update.assert_called_with(env)

    def test_both_variants_keep_base_weights_and_definitions(self):
        expected = {
            "action_rate": (-0.015, mdp.motion),
            "joint_acc": (-1e-7, common.joint_acc_l2),
            "tiredness": (-0.0001, mdp.tiredness),
        }
        for builder in (goalkeeper_env_cfg, history_env_cfg):
            for play in (False, True):
                cfg = builder(play=play)
                for name, (weight, penalty) in expected.items():
                    term = cfg.rewards[name]
                    self.assertIs(term.func, scheduled_penalty)
                    self.assertEqual(term.weight, weight)
                    self.assertIs(term.params["penalty"], penalty)
