"""CPU checks for geometric positioning reward and its accuracy curriculum."""

from types import SimpleNamespace
from unittest import TestCase

import torch

from test_goalkeeper_kicks import environment
from booster_mjlab.tasks.goalkeeper.env_cfg import goalkeeper_env_cfg
from booster_mjlab.tasks.goalkeeper.history import history_env_cfg
from booster_mjlab.tasks.goalkeeper.shaping import positioning


def fixture(error=0.0):
    env = environment()
    ball = env.scene["ball"].data.root_link_pos_w
    robot = env.scene["robot"].data.root_link_pos_w
    # Both balls are 1.6 m from goal centre; the geometric target is 0.64 m out.
    ball[:] = env.scene.env_origins + torch.tensor([[0.0, 1.6, 0.1], [1.6, 0.0, 0.7]])
    robot[:] = env.scene.env_origins + torch.tensor([[0.0, 0.64, 0.5], [0.64, 0.0, 0.9]])
    robot[:, 0] += error
    command = SimpleNamespace(active=torch.zeros(2, dtype=torch.bool))
    env.command_manager = SimpleNamespace(get_term={"kick": command}.__getitem__)
    return env, command


class PositioningTests(TestCase):
    def test_final_curve(self):
        for distance in (0.0, 0.5, 0.75, 1.0, 1.5):
            env, _ = fixture(distance)
            env.common_step_counter = 10000 * 24
            expected = 0.99 ** ((distance / 0.5) ** 6)
            torch.testing.assert_close(positioning(env), torch.full((2,), expected), atol=1e-6, rtol=1e-5)

    def test_curriculum_and_restored_counter(self):
        for iteration, radius in ((0, 2.0), (5000, 1.25), (10000, 0.5), (30000, 0.5)):
            env, _ = fixture(radius)
            env.common_step_counter = iteration * 24
            torch.testing.assert_close(positioning(env), torch.full((2,), 0.99))
        env, _ = fixture(1.0)
        values = []
        for iteration in (0, 2500, 5000, 7500, 10000):
            env.common_step_counter = iteration * 24
            values.append(positioning(env))
        self.assertTrue(all((a > b).all() for a, b in zip(values, values[1:])))
        env.common_step_counter = 0
        torch.testing.assert_close(positioning(env), values[0])
        env.common_step_counter = 10000 * 24
        torch.testing.assert_close(positioning(env), values[-1])

    def test_command_gating_is_per_environment_and_resumes(self):
        env, command = fixture()
        command.active[0] = True
        torch.testing.assert_close(positioning(env), torch.tensor([0.0, 1.0]))
        command.active[:] = True
        torch.testing.assert_close(positioning(env), torch.zeros(2))
        command.active[:] = False
        torch.testing.assert_close(positioning(env), torch.ones(2))

    def test_local_coordinates_heights_and_origin_ball(self):
        env, _ = fixture()
        torch.testing.assert_close(positioning(env), torch.ones(2))
        # Translating entire worlds or changing heights must not affect XY positioning.
        offset = torch.tensor([[20.0, -30.0, 5.0], [-40.0, 50.0, 8.0]])
        env.scene.env_origins += offset
        for name in ("robot", "ball"):
            env.scene[name].data.root_link_pos_w += offset
        torch.testing.assert_close(positioning(env), torch.ones(2))
        for name in ("robot", "ball"):
            env.scene[name].data.root_link_pos_w[:, :2] = env.scene.env_origins[:, :2]
        torch.testing.assert_close(positioning(env), torch.ones(2))

    def test_registered_in_both_variants(self):
        for builder in (goalkeeper_env_cfg, history_env_cfg):
            for play in (False, True):
                term = builder(play=play).rewards["positioning"]
                self.assertIs(term.func, positioning)
                self.assertEqual(term.weight, 1.0)
