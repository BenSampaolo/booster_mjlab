"""Acceleration-directed torso reward: direction, saturation and frame checks."""

import math
from types import SimpleNamespace as NS
import unittest

import torch
from mjlab.utils.lab_api.math import quat_mul

from booster_mjlab.tasks.velocity.mdp.rewards import (
    acceleration_up_target,
    variable_upright,
)
from booster_mjlab.tasks.velocity.config.k1.env_cfgs import booster_k1_flat_env_cfg


LIMIT = math.radians(25)


def target(command, velocity):
    return acceleration_up_target(
        torch.tensor(command, dtype=torch.float32),
        torch.tensor(velocity, dtype=torch.float32),
        0.5,
        LIMIT,
        9.81,
    )


class LeanTests(unittest.TestCase):
    def test_acceleration_braking_and_turning_directions(self):
        desired = target(
            [
                [1, 0, 0],
                [-1, 0, 0],
                [0, 0, 0],
                [0, 0, 0],
                [1, 0, 1],
                [1, 0, -1],
                [1, 0, 0],
                [0, 1, 0],
            ],
            [[0, 0], [0, 0], [1, 0], [-1, 0], [1, 0], [1, 0], [1, 0], [0, 0]],
        )
        self.assertEqual(desired[:4, 0].sign().tolist(), [1, -1, -1, 1])
        self.assertEqual(desired[4:6, 1].sign().tolist(), [1, -1])
        self.assertGreater(desired[7, 1], 0)
        torch.testing.assert_close(desired[6], torch.tensor([0.0, 0.0, 1.0]))
        torch.testing.assert_close(desired.norm(dim=-1), torch.ones(8))

    def test_smooth_saturation_matches_agreed_curve(self):
        commands = torch.zeros(7, 3)
        commands[:, 0] = torch.tensor([0.0, 0.01, 0.1, 1.0, 2.0, 10.0, 10000.0])
        desired = acceleration_up_target(commands, torch.zeros(7, 2), 0.5, LIMIT, 9.81)
        angles = torch.atan2(desired[:, 0], desired[:, 2])
        expected = LIMIT * torch.tanh(torch.atan(commands[:, 0] / 0.5 / 9.81) / LIMIT)
        torch.testing.assert_close(angles, expected)
        self.assertTrue((angles.diff() > 0).all())
        self.assertTrue((angles < LIMIT).all())
        self.assertGreater(angles[-1], math.radians(24.9))
        self.assertTrue(torch.isfinite(desired).all())

    def test_alignment_braking_yaw_invariance_and_vertical_bounce(self):
        reward = booster_k1_flat_env_cfg().rewards["upright"]
        for braking in (False, True):
            command = torch.tensor([[0.0 if braking else 2.0, 0.0, 0.0]])
            speed = 2.0 if braking else 0.0
            up = acceleration_up_target(
                command, torch.tensor([[speed, 0.0]]), 0.5, LIMIT, 9.81
            )
            angle = torch.atan2(up[0, 0], up[0, 2]).item()
            for yaw in (0.0, math.pi / 2, -2.0):
                scores = []
                for pitch in (angle, 0.0, -angle):
                    q_yaw = torch.tensor(
                        [[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]]
                    )
                    q_pitch = torch.tensor(
                        [[math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0]]
                    )
                    for vertical_speed in (0.0, 3.0):
                        env = NS(
                            cfg=NS(sim=NS(mujoco=NS(gravity=(0, 0, -9.81)))),
                            command_manager=NS(get_command=lambda name: command),
                            scene={
                                "robot": NS(
                                    data=NS(
                                        heading_w=torch.tensor([yaw]),
                                        root_link_lin_vel_w=torch.tensor(
                                            [
                                                [
                                                    speed * math.cos(yaw),
                                                    speed * math.sin(yaw),
                                                    vertical_speed,
                                                ]
                                            ]
                                        ),
                                        root_link_quat_w=quat_mul(q_yaw, q_pitch),
                                    )
                                )
                            },
                        )
                        scores.append(variable_upright(env, **reward.params).item())
                self.assertAlmostEqual(scores[0], 1.0)
                self.assertGreater(scores[0], scores[2])
                self.assertGreater(scores[2], scores[4])
                for i in (0, 2, 4):
                    self.assertAlmostEqual(scores[i], scores[i + 1])


if __name__ == "__main__":
    unittest.main()
