"""Per-foot contact duration, dropout hysteresis, gating and manager scaling."""

from types import SimpleNamespace as NS
import unittest
import torch
from mjlab.managers.reward_manager import RewardManager
from booster_mjlab.tasks.velocity.config.k1.env_cfgs import booster_k1_flat_env_cfg
from booster_mjlab.tasks.velocity.mdp.rewards import ProlongedFootContact
from booster_mjlab.tasks.kick.env_cfg import kick_env_cfg


def environment():
    command = torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.0, 0.5]])
    return NS(
        num_envs=2,
        device="cpu",
        step_dt=0.02,
        common_step_counter=0,
        _sim_step_counter=0,
        max_episode_length_s=20,
        command=command,
        command_manager=NS(get_command=lambda name: command),
        scene={
            "robot": NS(
                data=NS(
                    projected_gravity_b=torch.tensor(
                        [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]
                    )
                )
            ),
            "feet_ground_contact": NS(data=NS(found=torch.ones(2, 2))),
        },
    )


class LavaTests(unittest.TestCase):
    def setUp(self):
        self.env = environment()
        self.cfg = booster_k1_flat_env_cfg().rewards["prolonged_foot_contact"]
        self.term = ProlongedFootContact(self.cfg, self.env)

    def step(self, count=1):
        for _ in range(count):
            self.env.common_step_counter += 1
            self.env._sim_step_counter += 4
            result = self.term(self.env, **self.cfg.params)
        return result

    def test_grace_smooth_ramp_cap_and_cached_reads(self):
        torch.testing.assert_close(self.step(15), torch.zeros(2), atol=1e-6, rtol=0)
        actual = self.step(5)
        torch.testing.assert_close(
            actual, torch.full((2,), 2 * (1 / 3) ** 2 * (3 - 2 / 3))
        )
        timer = self.term.contact_time.clone()
        torch.testing.assert_close(self.term(self.env, **self.cfg.params), actual)
        torch.testing.assert_close(timer, self.term.contact_time)
        torch.testing.assert_close(self.step(100), torch.full((2,), 2.0))
        self.assertEqual(self.cfg.weight, -0.5)

    def test_independent_feet_and_airborne_reset(self):
        self.step(30)
        self.env.scene["feet_ground_contact"].data.found[:, 0] = 0
        torch.testing.assert_close(self.step(2), torch.ones(2))
        self.env.scene["feet_ground_contact"].data.found[:, 0] = 1
        torch.testing.assert_close(self.step(), torch.full((2,), 2.0))
        self.env.scene["feet_ground_contact"].data.found[:, 0] = 0
        self.step(3)
        torch.testing.assert_close(self.term.contact_time[:, 0], torch.zeros(2))
        self.env.scene["feet_ground_contact"].data.found[:, 0] = 1
        torch.testing.assert_close(self.step(), torch.ones(2))

    def test_standing_fallen_and_partial_reset(self):
        self.step(30)
        self.env.command[0] = 0
        self.env.scene["robot"].data.projected_gravity_b[1] = torch.tensor(
            [1.0, 0.0, 0.0]
        )
        torch.testing.assert_close(self.step(), torch.zeros(2))
        torch.testing.assert_close(self.term.contact_time, torch.zeros(2, 2))
        self.env.command[0, 0] = 0.5
        self.env.scene["robot"].data.projected_gravity_b[1] = torch.tensor(
            [0.0, 0.0, -1.0]
        )
        self.step(30)
        self.term.reset(torch.tensor([0]))
        torch.testing.assert_close(self.term.contact_time[0], torch.zeros(2))
        self.assertGreater(self.term.contact_time[1].sum(), 0)
        self.term.reset()
        self.assertEqual(self.term.contact_time.sum(), 0)

    def test_manager_dt_scaling_and_kick_isolation(self):
        manager = RewardManager({"lava": self.cfg}, self.env)
        for _ in range(30):
            self.env.common_step_counter += 1
            reward = manager.compute(self.env.step_dt)
        torch.testing.assert_close(reward, torch.full((2,), -0.02))
        manager.reset(torch.tensor([0]))
        term = manager.get_term_cfg("lava").func
        self.assertEqual(term.contact_time[0].sum(), 0)
        self.assertGreater(term.contact_time[1].sum(), 0)
        self.assertNotIn("prolonged_foot_contact", kick_env_cfg().rewards)


if __name__ == "__main__":
    unittest.main()
