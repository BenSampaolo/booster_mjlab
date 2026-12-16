"""Velocity command — extends the default mjlab implementation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand as _BaseUniformVelocityCommand,
    UniformVelocityCommandCfg as _BaseUniformVelocityCommandCfg,
)

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class UniformVelocityCommand(_BaseUniformVelocityCommand):
    """Default mjlab commands with manual Viser controls shared by all robots."""

    cfg: UniformVelocityCommandCfg

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        if getattr(self._env, "_play_randomization_enabled", True):
            super()._resample_command(env_ids)
            return
        self.vel_command_b[env_ids] = 0.0
        self.vel_command_w[env_ids] = 0.0
        self.is_heading_env[env_ids] = False
        self.is_standing_env[env_ids] = False
        self.is_world_env[env_ids] = False
        self.is_forward_env[env_ids] = False

    def compute(
        self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> None:
        super().compute(dt, env_ids)
        if self._joystick_enabled is not None and self._joystick_enabled.value:
            for i, slider in enumerate(self._joystick_sliders):
                self.vel_command_b[:, i] = slider.value


@dataclass(kw_only=True)
class UniformVelocityCommandCfg(_BaseUniformVelocityCommandCfg):
    """Default mjlab velocity command config."""

    def build(self, env: ManagerBasedRlEnv) -> UniformVelocityCommand:
        return UniformVelocityCommand(self, env)
