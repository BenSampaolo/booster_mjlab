from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.termination_manager import TerminationTermCfg


def ball_escaped(env: ManagerBasedRlEnv) -> torch.Tensor:
    ball = env.scene["ball"].data
    robot = env.scene["robot"].data
    delta = ball.root_link_pos_w[:, :2] - robot.root_link_pos_w[:, :2]
    distance = torch.linalg.vector_norm(delta, dim=-1)
    relative_velocity = (
        ball.root_link_lin_vel_w[:, :2] - robot.root_link_lin_vel_w[:, :2]
    )
    separating_speed = (delta * relative_velocity).sum(dim=-1) / distance.clamp(
        min=1e-6
    )
    moving = torch.linalg.vector_norm(ball.root_link_lin_vel_w[:, :2], dim=-1) > 0.1
    # One-second mean waiting time while eligible, independent of policy frequency.
    probability = -math.expm1(-env.step_dt)
    return (
        (distance > 0.6)
        & (separating_speed > 0.05)
        & moving
        & (torch.rand(env.num_envs, device=env.device) < probability)
    )


class target_reached:
    """Detect entry into the fixed target disk, including between policy samples."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRlEnv):
        self.previous = torch.zeros((env.num_envs, 2), device=env.device)
        self.valid = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.valid[slice(None) if env_ids is None else env_ids] = False

    def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        current = env.scene["ball"].data.root_link_pos_w[:, :2]
        start = torch.where(self.valid[:, None], self.previous, current)
        segment = current - start
        target = env.pass_target_pos_w[:, :2]
        along = ((target - start) * segment).sum(dim=-1) / segment.square().sum(
            dim=-1
        ).clamp(min=1e-12)
        closest = start + along.clamp(0, 1)[:, None] * segment
        reached = (closest - target).square().sum(dim=-1) <= 0.15**2
        self.previous.copy_(current)
        self.valid.fill_(True)
        return reached
