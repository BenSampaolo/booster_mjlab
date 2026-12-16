from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from .command import get_kick

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    from .command import KickCommand


def foot_contact(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Whether a foot has contacted the ball during this attempt."""
    return get_kick(env).has_foot_contact.float()


def invalid_attempt(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Whether the kick tracker invalidated this attempt."""
    return get_kick(env).invalid_attempt.float()


def measured_launch_speed(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Final measured horizontal launch speed, or zero before measurement completes."""
    command = get_kick(env)
    speed = torch.linalg.vector_norm(command.mean_velocity_w, dim=-1)
    return speed * command.measurement_complete


def paid_quality(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Paid quality in [0, 1.25], including launch discounts and strike-phase bonus."""
    command = get_kick(env)
    return command.outcome_pulse * command.outcome_quality


def _accurate_launch(command: KickCommand) -> torch.Tensor:
    speed = torch.linalg.vector_norm(command.mean_velocity_w, dim=-1)
    target = command.requested_speed
    lower = target - torch.maximum(target * 0.1, target.new_full(target.shape, 0.1))
    upper = target + torch.maximum(target * 0.2, target.new_full(target.shape, 0.1))
    speed_accurate = (speed >= lower) & (speed <= upper)

    cosine = (command.mean_velocity_w * command.direction_w).sum(dim=-1)
    cosine /= speed.clamp_min(1.0e-8)
    direction_accurate = cosine >= math.cos(math.radians(10.0))
    return (
        command.measurement_complete
        & (target > 0)
        & ~command.invalid_attempt
        & speed_accurate
        & direction_accurate
    )


def accurate_launch(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Final horizontal direction-and-speed accuracy, independent of launch height."""
    return _accurate_launch(get_kick(env)).float()


def accurate_launch_with_stable_recovery(
    env: ManagerBasedRlEnv,
) -> torch.Tensor:
    """Accurate paid launch with a stable robot at the payout instant."""
    command = get_kick(env)
    robot = env.scene["robot"]
    root_speed = torch.linalg.vector_norm(robot.data.root_link_lin_vel_w[:, :2], dim=-1)
    projected_gravity = quat_apply_inverse(
        robot.data.root_link_quat_w, robot.data.gravity_vec_w
    )
    within_tilt_limit = -projected_gravity[:, 2] >= math.cos(math.radians(20.0))
    root_height = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    stable = (root_speed <= 0.2) & within_tilt_limit & (root_height >= 0.45)
    return (command.outcome_pulse & _accurate_launch(command) & stable).float()


def make_kick_metrics_cfg() -> dict[str, MetricsTermCfg]:
    """Build the kick task's episode metrics."""
    return {
        "foot_contact": MetricsTermCfg(func=foot_contact, reduce="max"),
        "invalid_attempt": MetricsTermCfg(func=invalid_attempt, reduce="last"),
        "measured_launch_speed": MetricsTermCfg(
            func=measured_launch_speed, reduce="last"
        ),
        "paid_quality": MetricsTermCfg(func=paid_quality, reduce="sum"),
        "accurate_launch": MetricsTermCfg(func=accurate_launch, reduce="last"),
        "accurate_launch_stable_recovery": MetricsTermCfg(
            func=accurate_launch_with_stable_recovery,
            reduce="max",
        ),
    }
