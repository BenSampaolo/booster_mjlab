"""Walking-only fall tolerance and recovery commands."""

import math
from dataclasses import dataclass

import torch
from mjlab.envs.mdp.terminations import bad_orientation

from booster_mjlab.mdp.terminations import stochastic_bad_orientation
from .velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg


FALL_ANGLE = math.radians(45)
RECOVERY_START_STEP = 1000 * 24
RECOVERY_END_STEP = 1875 * 24


def fall_probability(env) -> float:
    progress = min(
        max(
            (env.common_step_counter - RECOVERY_START_STEP)
            / (RECOVERY_END_STEP - RECOVERY_START_STEP),
            0.0,
        ),
        1.0,
    )
    return 0.02 + progress * (0.005 - 0.02)


def fell_over(env) -> torch.Tensor:
    return stochastic_bad_orientation(env, FALL_ANGLE, fall_probability(env))


class RecoveryVelocityCommand(UniformVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._standing = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )

    def _resample_command(self, env_ids):
        if not getattr(self._env, "_play_randomization_enabled", True):
            return super()._resample_command(env_ids)

        n = len(env_ids)
        mode = torch.rand(n, device=self.device)
        standing = mode < 0.2
        turning = (mode >= 0.2) & (mode < 0.3)
        forward = (mode >= 0.3) & (mode < 0.5)
        lateral = (mode >= 0.5) & (mode < 0.6)
        combined = mode >= 0.6
        modest_turn = combined & (mode < 0.8)
        ranges = self.cfg.ranges
        command = torch.empty(n, 3, device=self.device)
        command[:, 0].uniform_(*ranges.lin_vel_x)
        command[:, 1].uniform_(*ranges.lin_vel_y)
        command[standing | turning | lateral, 0] = 0.0
        command[standing | turning | forward, 1] = 0.0

        # Sample inside the feasible interval instead of clipping to its edges.
        speed = torch.linalg.vector_norm(command[:, :2], dim=-1)
        limit = torch.where(combined, 3.0 / speed.clamp_min(1e-6), torch.inf)
        limit = torch.where(modest_turn, limit.clamp_max(0.5), limit)
        low = (-limit).clamp_min(ranges.ang_vel_z[0])
        high = limit.clamp_max(ranges.ang_vel_z[1])
        command[:, 2] = low + torch.rand(n, device=self.device) * (high - low)
        command[standing | forward | lateral, 2] = 0.0
        self.vel_command_b[env_ids] = command
        self.vel_command_w[env_ids] = command
        self.is_standing_env[env_ids] = standing
        self.is_heading_env[env_ids] = False
        self.is_world_env[env_ids] = False
        self.is_forward_env[env_ids] = False

    def reset(self, env_ids):
        self._standing[slice(None) if env_ids is None else env_ids] = False
        return super().reset(env_ids)

    def compute(self, dt, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        manual = self._joystick_enabled is not None and self._joystick_enabled.value
        enabled = (
            self._env.common_step_counter >= RECOVERY_START_STEP
            and getattr(self._env, "_play_randomization_enabled", True)
            and not manual
        )
        fallen = bad_orientation(self._env, FALL_ANGLE) & enabled
        # Releasing an override must restore a sampled command, not leave zeros
        # behind until the ordinary 3–8 second resampling timer expires.
        released = self._standing[ids] & ~fallen[ids]
        released_ids = torch.arange(self.num_envs, device=self.device)[ids][released]
        self._resample(released_ids)
        # Reset-only computes have dt=0, including individual auto-reset rows.
        draw = (torch.rand_like(self.time_left[ids]) < 0.04) & (dt > 0)
        self._standing[ids] = fallen[ids] & (self._standing[ids] | draw)
        super().compute(dt, env_ids)
        # Reapply after heading/world updates and periodic resampling. The
        # upstream command refresh also touches rows outside partial resets.
        self.vel_command_b[self._standing] = 0.0
        self.vel_command_w[self._standing] = 0.0


@dataclass(kw_only=True)
class RecoveryVelocityCommandCfg(UniformVelocityCommandCfg):
    def build(self, env):
        return RecoveryVelocityCommand(self, env)
