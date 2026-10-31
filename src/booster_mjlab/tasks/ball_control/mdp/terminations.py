from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from booster_mjlab.tasks.ball_interception.mdp.terminations import (
    ball_escaped as interception_ball_escaped,
    target_reached as InterceptionTargetReached,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _interception_pending(env: ManagerBasedRlEnv) -> torch.Tensor:
    command = env.command_manager.get_term("ball_control")
    command.update()
    # A kick/clearance must be allowed to travel away throughout its evaluation window.
    return ~command.is_kick & (~command.allow_overspeed | (command.impact_count == 0))


def ball_escaped(env: ManagerBasedRlEnv) -> torch.Tensor:
    return _interception_pending(env) & interception_ball_escaped(env)


class TargetReached(InterceptionTargetReached):
    def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        return _interception_pending(env) & super().__call__(env)
