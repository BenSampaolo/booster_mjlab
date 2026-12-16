"""The kick scalar, not its unit direction, enables the gait clock."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from booster_mjlab.tasks.velocity.mdp.gait import (
    GaitFrequencyAction,
    GaitFrequencyActionCfg,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class KickGaitFrequencyAction(GaitFrequencyAction):
    def _moving(self) -> torch.Tensor:
        command = self._env.command_manager.get_command(self.cfg.command_name)
        assert command is not None
        return command[:, 2:3] > 0


@dataclass(kw_only=True)
class KickGaitFrequencyActionCfg(GaitFrequencyActionCfg):
    def build(self, env: ManagerBasedRlEnv) -> KickGaitFrequencyAction:
        return KickGaitFrequencyAction(self, env)
