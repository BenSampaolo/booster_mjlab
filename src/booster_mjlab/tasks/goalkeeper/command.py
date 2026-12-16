"""Latched field-target kicks; viewer callbacks queue changes for the simulation thread."""

import math
from collections import deque
from dataclasses import dataclass

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

from .curriculum import progress


def shot_quality(velocity, direction, speed, direction_width, speed_width):
    norm = velocity.norm(dim=-1)
    alignment = (velocity * direction).sum(-1) / norm.clamp_min(1e-6)
    direction_score = torch.exp(-(1 - alignment.clamp(-1, 1)) / direction_width)
    speed_score = torch.exp(-((norm - speed) / speed_width).square())
    return direction_score * speed_score * (norm / 0.1).clamp(max=1)


class KickCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.target = torch.zeros((self.num_envs, 2), device=self.device)
        self.speed = torch.ones(self.num_envs, device=self.device)
        self.age = torch.full_like(self.speed, -1)
        self.velocity_sum = torch.zeros_like(self.target)
        self.samples = torch.zeros_like(self.speed)
        self.bonus = torch.zeros_like(self.speed)
        self.pending = deque()
        self.request_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    @property
    def command(self):
        robot = self._env.scene["robot"].data
        delta = torch.zeros((self.num_envs, 3), device=self.device)
        delta[:, :2] = (
            self.target
            + self._env.scene.env_origins[:, :2]
            - robot.root_link_pos_w[:, :2]
        )
        relative = quat_apply_inverse(yaw_quat(robot.root_link_quat_w), delta)
        return (
            torch.cat((relative[:, :2], self.speed[:, None], self.active[:, None]), -1)
            * self.active[:, None]
        )

    def set_command(self, env_ids, target, speed):
        """Target is in field coordinates relative to each environment origin."""
        target = torch.as_tensor(target, device=self.device, dtype=torch.float)
        speed = torch.as_tensor(speed, device=self.device, dtype=torch.float)
        if not torch.isfinite(target).all() or not torch.isfinite(speed).all():
            raise ValueError("Kick target and speed must be finite")
        if ((speed < 0.1) | (speed > 5)).any():
            raise ValueError("Kick speed must be in [0.1, 5] m/s")
        self.request_id[env_ids] += 1
        self.target[env_ids] = target
        self.speed[env_ids] = speed
        self.active[env_ids] = True
        self.age[env_ids] = -1
        self.velocity_sum[env_ids] = 0
        self.samples[env_ids] = 0
        self.bonus[env_ids] = 0

    def cancel(self, env_ids):
        self.request_id[env_ids] += 1
        self.active[env_ids] = False
        self.age[env_ids] = -1
        self.bonus[env_ids] = 0

    def _resample_command(self, env_ids):
        from .mdp import state

        self.cancel(env_ids)
        if self.cfg.play:
            return
        # reset_shot selects scenarios before command_manager.reset runs.
        ids = env_ids[state(self._env).kick_episode[env_ids]]
        self.sample_target(ids)

    def sample_target(self, ids):
        n = len(ids)
        angle = torch.empty(n, device=self.device).uniform_(
            -math.pi * 0.8, math.pi * 0.8
        )
        ball = (
            self._env.scene["ball"].data.root_link_pos_w[ids, :2]
            - self._env.scene.env_origins[ids, :2]
        )
        target = ball + torch.stack((angle.sin(), angle.cos()), -1) * 4
        speed = torch.empty(n, device=self.device).uniform_(
            0.1, 2 + 3 * progress(self._env, "kick_speed")
        )
        self.set_command(ids, target, speed)

    def record_contact(self, foot_contact, conceded, *, nonfoot_contact):
        """Require foot-only first contact, then measure velocity and pay once."""
        self.bonus.zero_()
        # Reject mixed contacts across the entire first-contact policy step.
        invalid = self.active & (self.age < 0) & nonfoot_contact
        self.cancel(invalid)
        measuring = self.active & (self.age >= 0)
        start = self.active & foot_contact & ~measuring
        self.age[start] = 0
        measuring |= start
        ball = self._env.scene["ball"].data
        self.age[measuring] += self._env.step_dt
        self.velocity_sum += ball.root_link_lin_vel_w[:, :2] * measuring[:, None]
        self.samples += measuring
        done = measuring & (self.samples >= math.ceil(0.1 / self._env.step_dt))
        delta = (
            self.target
            + self._env.scene.env_origins[:, :2]
            - ball.root_link_pos_w[:, :2]
        )
        direction = delta / delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        velocity = self.velocity_sum / self.samples[:, None].clamp_min(1)
        quality = shot_quality(
            velocity,
            direction,
            self.speed,
            0.8 - 0.65 * progress(self._env, "direction"),
            1.5 - 1.0 * progress(self._env, "precision"),
        )
        self.bonus = quality * done * ~conceded
        self.active[done] = False
        self.age[done] = -1

    def _update_metrics(self):
        pass

    def _update_command(self, env_ids):
        while self.pending:
            ids, target, speed = self.pending.popleft()
            if target is None:
                self.cancel(ids)
            else:
                self.set_command(ids, target, speed)

    def create_gui(
        self, name, server, get_env_idx, on_change=None, request_action=None
    ):
        with server.gui.add_folder("Keeper kick (field coordinates)"):
            x = server.gui.add_slider(
                "Target X", min=-10, max=10, step=0.1, initial_value=0
            )
            y = server.gui.add_slider(
                "Target Y", min=-5, max=10, step=0.1, initial_value=4
            )
            speed = server.gui.add_slider(
                "Outgoing speed", min=0.1, max=5, step=0.1, initial_value=2
            )
            send = server.gui.add_button("Kick / update target")
            cancel = server.gui.add_button("Cancel kick")

            @send.on_click
            def _(_event):
                self.pending.append(([get_env_idx()], (x.value, y.value), speed.value))

            @cancel.on_click
            def _(_event):
                self.pending.append(([get_env_idx()], None, None))


@dataclass(kw_only=True)
class KickCommandCfg(CommandTermCfg):
    resampling_time_range: tuple[float, float] = (1e9, 1e9)
    play: bool = False

    def build(self, env):
        return KickCommand(self, env)


def kick_observation(env):
    return env.command_manager.get_term("kick").command


def kick_reward(env):
    from .mdp import state

    state(env).update(env)
    return env.command_manager.get_term("kick").bonus / env.step_dt


def change_request(env, env_ids):
    """Occasional retargeting, not packet-loss cancellation or repeated reward farming."""
    command = env.command_manager.get_term("kick")
    ids = env_ids[
        (torch.rand(len(env_ids), device=env.device) < 0.1)
        & command.active[env_ids]
        & (command.age[env_ids] < 0)
    ]
    command.sample_target(ids)
