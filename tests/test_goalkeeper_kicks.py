"""CPU checks: .venv/bin/python -m unittest discover -s tests -p 'test_goalkeeper*.py'."""

import math
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from booster_mjlab.tasks.goalkeeper.command import (
    KickCommand,
    KickCommandCfg,
    shot_quality,
)
from booster_mjlab.tasks.goalkeeper.curriculum import WINDOWS, progress
from booster_mjlab.tasks.goalkeeper.env_cfg import goalkeeper_env_cfg
from booster_mjlab.tasks.goalkeeper.runner import (
    BoosterOnPolicyRunner,
    GoalkeeperRunner,
)


def environment():
    robot = SimpleNamespace(
        root_link_pos_w=torch.zeros(2, 3),
        root_link_quat_w=torch.tensor([[1.0, 0, 0, 0]]).repeat(2, 1),
    )
    ball = SimpleNamespace(
        root_link_pos_w=torch.zeros(2, 3),
        root_link_lin_vel_w=torch.tensor([[0.0, 1.0, 0.0]]).repeat(2, 1),
    )

    class Scene(dict):
        env_origins = torch.tensor([[0.0, 0.0, 0.0], [10.0, 10.0, 0.0]])

    return SimpleNamespace(
        num_envs=2,
        device="cpu",
        common_step_counter=0,
        step_dt=0.02,
        scene=Scene(robot=SimpleNamespace(data=robot), ball=SimpleNamespace(data=ball)),
    )


class KickTests(TestCase):
    def test_schedules(self):
        env = environment()
        for name, (a, b) in WINDOWS.items():
            env.common_step_counter = a * 24
            self.assertEqual(progress(env, name), 0)
            env.common_step_counter = (a + b) * 12
            self.assertAlmostEqual(progress(env, name), 0.5)
            env.common_step_counter = b * 24
            self.assertEqual(progress(env, name), 1)
        self.assertEqual(max(b for a, b in WINDOWS.values()), 10000)

    def test_resume_exact_counter(self):
        env = environment()
        env.common_step_counter = 123456
        runner = GoalkeeperRunner.__new__(GoalkeeperRunner)
        runner.env = SimpleNamespace(unwrapped=env)
        runner.current_learning_iteration = 2
        with patch.object(BoosterOnPolicyRunner, "save") as save:
            runner.save("ignored", {"other": 7})
            infos = save.call_args.args[1]
        env.common_step_counter = 0
        with patch.object(BoosterOnPolicyRunner, "load", return_value=infos):
            runner.load("ignored")
        self.assertEqual(env.common_step_counter, 123456)
        self.assertEqual(infos["other"], 7)

    def test_command_latching_cancel_and_single_reward(self):
        env = environment()
        c = KickCommand(KickCommandCfg(), env)
        c.set_command([0], [0.0, 4.0], 1.0)
        target = c.target.clone()
        for _ in range(10):
            c._update_command(None)
        self.assertTrue(c.active[0])
        self.assertTrue(torch.equal(target, c.target))
        env.scene["robot"].data.root_link_pos_w[0, 0] = 1
        self.assertEqual(c.command[0, 0], -1)
        self.assertTrue(torch.equal(target, c.target))
        for _ in range(5):
            c.record_contact(
                torch.tensor([True, False]), torch.zeros(2, dtype=torch.bool),
                nonfoot_contact=torch.zeros(2, dtype=torch.bool),
            )
        self.assertAlmostEqual(c.bonus[0].item(), 1, places=5)
        self.assertFalse(c.active[0])
        c.record_contact(
            torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool),
            nonfoot_contact=torch.zeros(2, dtype=torch.bool),
        )
        self.assertEqual(c.bonus.sum(), 0)
        c.set_command([0], [0.0, 4.0], 1.0)
        c.record_contact(
            torch.tensor([True, False]), torch.zeros(2, dtype=torch.bool),
            nonfoot_contact=torch.zeros(2, dtype=torch.bool),
        )
        c.cancel([0])
        for _ in range(6):
            c.record_contact(
                torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool),
                nonfoot_contact=torch.zeros(2, dtype=torch.bool),
            )
        self.assertEqual(c.bonus.sum(), 0)
        self.assertEqual(c.command[0].abs().sum(), 0)
        with self.assertRaises(ValueError):
            c.set_command([0], [0, 4], 5.1)

    def test_command_suppresses_ordinary_contact_rewards(self):
        from booster_mjlab.tasks.goalkeeper import mdp

        env = environment()
        env._sim_step_counter = 1
        env.episode_length_buf = torch.ones(2, dtype=torch.long)
        env.scene["robot"].data.joint_pos = torch.zeros(2, 1)
        env.scene["ball_robot_contact"] = SimpleNamespace(
            data=SimpleNamespace(force_history=torch.ones(2, 4, 1, 1, 3))
        )
        env.scene["ball_foot_contact"] = SimpleNamespace(
            data=SimpleNamespace(force_history=torch.zeros(2, 4, 1, 1, 3))
        )
        env.scene["ball_nonfoot_contact"] = env.scene["ball_robot_contact"]
        command = KickCommand(KickCommandCfg(), env)
        command.set_command([0], [0.0, 4.0], 1.0)
        env.command_manager = SimpleNamespace(get_term=lambda name: command)
        s = mdp.ShotState(env)
        with patch.object(mdp, "joint_torque", return_value=torch.zeros(2, 1)):
            s.update(env)
        self.assertEqual(s.contact_bonus.tolist(), [0.0, 1.0])
        self.assertEqual(s.clearance_bonus.tolist(), [0.0, 1.0])
        self.assertFalse(command.active[0])
        self.assertEqual(command.bonus[0], 0)

    def test_nonfoot_first_contact_invalidates_request(self):
        env = environment()
        c = KickCommand(KickCommandCfg(), env)
        c.set_command([0, 1], [0.0, 4.0], 1.0)
        clear = torch.zeros(2, dtype=torch.bool)
        # Body-only and simultaneous foot/body contact both invalidate.
        c.record_contact(
            torch.tensor([False, True]), clear,
            nonfoot_contact=torch.ones(2, dtype=torch.bool),
        )
        self.assertFalse(c.active.any())
        self.assertEqual(c.samples.tolist(), [0.0, 0.0])
        for _ in range(6):
            c.record_contact(torch.ones(2, dtype=torch.bool), clear, nonfoot_contact=clear)
            self.assertEqual(c.bonus.sum(), 0)

    def test_foot_contact_sensors_cover_substeps(self):
        cfg = goalkeeper_env_cfg()
        sensors = {s.name: s for s in cfg.scene.sensors}
        foot = sensors["ball_foot_contact"]
        body = sensors["ball_nonfoot_contact"]
        self.assertEqual(foot.secondary.pattern, "^(left_foot_link|right_foot_link)$")
        self.assertEqual(body.secondary.exclude, ("left_foot_link", "right_foot_link"))
        for sensor in (foot, body):
            self.assertEqual(sensor.primary.entity, "ball")
            self.assertEqual(sensor.secondary.entity, "robot")
            self.assertEqual(sensor.history_length, cfg.decimation)

    def test_outside_is_not_termination(self):
        from booster_mjlab.tasks.goalkeeper import mdp

        env = environment()
        env.scene["robot"].data.root_link_pos_w[:] = 100
        env.scene["robot"].data.projected_gravity_b = torch.tensor(
            [[0.0, 0.0, -1.0]]
        ).repeat(2, 1)
        state = SimpleNamespace(
            conceded=torch.zeros(2, dtype=torch.bool), update=lambda env: None
        )
        with patch.object(mdp, "state", return_value=state):
            self.assertFalse(mdp.failure(env).any())

    def test_smooth_quality(self):
        v = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 2.0]])
        q = shot_quality(
            v, torch.tensor([[0.0, 1.0]]).repeat(4, 1), torch.ones(4), 0.15, 0.5
        )
        self.assertAlmostEqual(q[0].item(), 1)
        self.assertGreater(q[0], q[1])
        self.assertGreater(q[0], q[3])
        self.assertEqual(q[2], 0)

    def test_no_illegal_ground_contact_term_or_sensor(self):
        for play in (False, True):
            cfg = goalkeeper_env_cfg(play=play)
            self.assertNotIn("illegal_contact", cfg.terminations)
            self.assertNotIn("non_foot_ground_contact", {s.name for s in cfg.scene.sensors})

    def test_only_tilt_triggers_stochastic_fall_hazard(self):
        from booster_mjlab.tasks.goalkeeper import mdp
        from booster_mjlab.tasks.goalkeeper.geometry import termination_probability

        env = environment()
        state = SimpleNamespace(
            conceded=torch.zeros(2, dtype=torch.bool), update=lambda env: None
        )
        for steps in (0, 4500 * 24, 7000 * 24):
            env.common_step_counter = steps
            mean = 0.1 + 3.9 * mdp.progress(env, "fall")
            probability = termination_probability(env.step_dt, mean)
            for tilted, contact in ((True, False), (False, True), (True, True)):
                env.scene["robot"].data.projected_gravity_b = torch.tensor(
                    [[0.0, 0.0, 0.0 if tilted else -1.0]]
                ).repeat(2, 1)
                env.scene["non_foot_ground_contact"] = SimpleNamespace(
                    data=SimpleNamespace(found=torch.full((2, 1), contact))
                )
                with patch.object(mdp, "state", return_value=state), patch.object(torch, "rand", side_effect=[
                    torch.ones(2), torch.tensor([probability / 2, probability + 0.01])
                ]) as random:
                    self.assertEqual(mdp.failure(env).tolist(), [tilted, False])
                    # Contact does not affect the original tilt hazard.
                    self.assertEqual(random.call_count, 2)

    def test_tilt_tolerance_curriculum(self):
        from booster_mjlab.tasks.goalkeeper import mdp

        env = environment()
        state = SimpleNamespace(
            conceded=torch.zeros(2, dtype=torch.bool), update=lambda env: None
        )
        for iteration, limit in ((0, 30), (2000, 30), (4500, 50), (7000, 70)):
            with self.subTest(iteration=iteration):
                env.common_step_counter = iteration * 24
                angles = torch.tensor([limit - 0.1, limit + 0.1]) * math.pi / 180
                env.scene["robot"].data.projected_gravity_b = torch.stack(
                    (angles.sin(), torch.zeros(2), -angles.cos()), dim=-1
                )
                with patch.object(mdp, "state", return_value=state), patch.object(
                    torch, "rand", return_value=torch.zeros(2)
                ):
                    self.assertEqual(mdp.failure(env).tolist(), [False, True])

    def test_config_preserves_physics(self):
        c = goalkeeper_env_cfg()
        self.assertEqual(
            (c.sim.njmax, c.sim.mujoco.solver, c.sim.mujoco.iterations), (192, "cg", 6)
        )
        self.assertEqual(c.sim.mujoco.timestep, 0.005)
        self.assertEqual(c.decimation, 4)
        self.assertEqual(c.rewards["outside"].weight, -0.2)
        self.assertEqual(c.rewards["termination"].weight, -50.0)
        self.assertFalse(goalkeeper_env_cfg(play=True).events.get("change_kick"))
