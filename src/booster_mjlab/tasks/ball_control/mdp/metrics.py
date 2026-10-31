from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .rewards import outcome

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def impact_count(env: ManagerBasedRlEnv) -> torch.Tensor:
    command = env.command_manager.get_term("ball_control")
    command.update()
    return command.impact_count.float()


def outcome_score(env: ManagerBasedRlEnv) -> torch.Tensor:
    return outcome(env) * env.step_dt
