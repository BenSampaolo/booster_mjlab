"""Motor-only walking interfaces, symmetry, and retained kicking contracts."""

import unittest

import torch
from tensordict import TensorDict
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg
from booster_mjlab.tasks.velocity.mdp.observations import (
    POLICY_LAYOUTS,
    CRITIC_EXTRA_DIM,
    augment_symmetries,
    augment_symmetries_parallel,
    flip_k1_action_left_right,
)
import booster_mjlab.tasks  # noqa: F401


class NoGaitTests(unittest.TestCase):
    def test_all_walking_variants_have_no_clock_or_gait_rewards(self):
        tasks = [
            name
            for name in list_tasks()
            if name.startswith("Mjlab-Velocity-") and "-Booster-K1" in name
        ]
        for task in tasks:
            with self.subTest(task=task):
                self.assertEqual(
                    load_rl_cfg(task).actor.distribution_cfg["class_name"],
                    "rsl_rl.modules.distribution:GaussianDistribution",
                )
                for play in (False, True):
                    cfg = load_env_cfg(task, play=play)
                    self.assertEqual(list(cfg.actions), ["joint_pos"])
                    for group in ("actor", "critic"):
                        self.assertNotIn("gait_phase", cfg.observations[group].terms)
                        self.assertNotIn(
                            "gait_frequency", cfg.observations[group].terms
                        )
                    for name in (
                        "feet_swing",
                        "air_time",
                        "gait_frequency_rate",
                        "gait_frequency_consistency",
                    ):
                        self.assertNotIn(name, cfg.rewards)
                    for name in (
                        "foot_clearance",
                        "foot_swing_height",
                        "foot_slip",
                        "soft_landing",
                    ):
                        self.assertIn(name, cfg.rewards)

    def test_symmetry_for_motor_only_and_legacy_layouts(self):
        torch.manual_seed(42)
        for frame, (_, action_dim) in POLICY_LAYOUTS.items():
            for history in (1, 5):
                actor = torch.randn(2, frame * history)
                critic = torch.randn(2, frame + CRITIC_EXTRA_DIM)
                actions = torch.randn(2, action_dim)
                obs = TensorDict({"actor": actor, "critic": critic}, batch_size=(2,))
                for augment in (augment_symmetries, augment_symmetries_parallel):
                    with self.subTest(
                        frame=frame, history=history, augment=augment.__name__
                    ):
                        augmented, flipped = augment(None, obs, actions)
                        torch.testing.assert_close(augmented["actor"][:2], actor)
                        mirrored = augmented[2:]
                        twice, twice_actions = augment(None, mirrored, flipped[2:])
                        torch.testing.assert_close(twice["actor"][2:], actor)
                        torch.testing.assert_close(twice["critic"][2:], critic)
                        torch.testing.assert_close(twice_actions[2:], actions)
                        _, action_only = augment(None, None, actions)
                        torch.testing.assert_close(action_only, flipped)
                        if frame in (70, 74):
                            torch.testing.assert_close(
                                mirrored["actor"][:, -history:], actor[:, -history:]
                            )
        for dim in (12, 20):
            actions = torch.arange(float(dim)).reshape(1, dim)
            mirrored = flip_k1_action_left_right(actions)
            self.assertEqual(mirrored[0, -1], -actions[0, -7])

    def test_kick_retains_gait_and_distribution(self):
        task = "Mjlab-Kick-Flat-ArmTakeover-DA-Muon-Booster-K1"
        self.assertIn(
            "MotorGaitDistribution",
            load_rl_cfg(task).actor.distribution_cfg["class_name"],
        )
        for play in (False, True):
            cfg = load_env_cfg(task, play=play)
            self.assertEqual(list(cfg.actions), ["joint_pos", "gait_frequency"])
            self.assertEqual(cfg.actions["gait_frequency"].command_name, "kick")
            self.assertEqual(
                list(cfg.observations["actor"].terms)[-4:],
                ["gait_phase", "gait_frequency", "arm_override", "ball"],
            )
            for group in ("actor", "critic"):
                terms = list(cfg.observations[group].terms)
                self.assertEqual(
                    terms.index("gait_frequency"), terms.index("gait_phase") + 1
                )
                self.assertEqual(
                    terms.index("arm_override"), terms.index("gait_frequency") + 1
                )


if __name__ == "__main__":
    unittest.main()
