from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from booster_mjlab.tasks.ball_interception.mdp.observations import sole_positions_w
from booster_mjlab.tasks.ball_interception.mdp.rewards import (
    ball_control,
    ball_distance,
    ball_proximity,
    controlled,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    from .command import BallControlCommand


def _command(env: ManagerBasedRlEnv) -> BallControlCommand:
    command = env.command_manager.get_term("ball_control")
    command.update()
    return command


def _approach_velocity(env: ManagerBasedRlEnv) -> torch.Tensor:
    delta = env.scene["ball"].data.root_link_pos_w[:, :2] - sole_positions_w(env)[
        ..., :2
    ].mean(dim=1)
    direction = delta / torch.linalg.vector_norm(delta, dim=-1, keepdim=True).clamp_min(
        1e-8
    )
    velocity = env.scene["robot"].data.root_link_lin_vel_w[:, :2]
    return (velocity * direction).sum(dim=-1)


def outcome(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Pay pass, shot, or clearance quality once after the measurement window."""
    command = _command(env)
    target = command.target_velocity_w
    outgoing = command.outgoing_velocity_w
    target_speed = torch.linalg.vector_norm(target, dim=-1)
    outgoing_speed = torch.linalg.vector_norm(outgoing, dim=-1)
    cosine = torch.nn.functional.cosine_similarity(target, outgoing, dim=-1)
    angle_error = torch.acos(cosine.clamp(-1.0, 1.0))
    direction_score = torch.exp(-(angle_error / 0.25).square())

    tolerance = (0.2 * target_speed).clamp_min(0.1)
    speed_error = (outgoing_speed - target_speed) / tolerance
    # A pass inside the accepted speed band earns full credit, not just a smaller loss.
    speed_error = torch.where(
        command.allow_overspeed,
        speed_error.clamp_max(0.0),
        (speed_error.abs() - 1.0).clamp_min(0.0),
    )
    directed_score = (
        direction_score * torch.exp(-speed_error.square()) * (outgoing_speed > 0)
    )

    incoming = command.incoming_velocity_w
    clear = (
        command.allow_overspeed
        & (torch.linalg.vector_norm(incoming, dim=-1) > 0)
        & ((incoming * outgoing).sum(dim=-1) <= 0)
        & (outgoing_speed >= 1.0)
    )
    score = torch.where(command.is_kick, directed_score, clear.to(target.dtype))
    # RewardManager integrates continuous terms by dt; this is an event payout.
    return score * command.completed_now / env.step_dt


def approach(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Reward robot motion toward the ball, not motion of the incoming ball."""
    command = _command(env)
    receive = ~command.is_kick & ~command.allow_overspeed
    active = ~command.has_ball_contact & (~receive | (controlled(env) == 0))
    return _approach_velocity(env) * active


def proximity(env: ManagerBasedRlEnv) -> torch.Tensor:
    command = _command(env)
    receive = ~command.is_kick & ~command.allow_overspeed
    return ball_proximity(env) * (receive | (command.impact_count == 0))


def receive_control(env: ManagerBasedRlEnv) -> torch.Tensor:
    command = _command(env)
    receive = ~command.is_kick & ~command.allow_overspeed
    return ball_control(env) * receive


def recovery(env: ManagerBasedRlEnv) -> torch.Tensor:
    command = _command(env)
    speed_sq = env.scene["robot"].data.root_link_lin_vel_w[:, :2].square().sum(dim=-1)
    return speed_sq * command.is_kick * (command.time_since_impact >= 1.0)


def nonfoot_contact(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Count any non-foot ball contact once, including earlier physics substeps."""
    forces = env.scene["nonfoot_ball_contact"].data.force_history
    assert forces is not None
    return (forces != 0).flatten(1).any(dim=-1).to(forces.dtype)


def air_time(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Pay capped flight time at landing, only while approaching a distant ball."""
    command = _command(env)
    receive = ~command.is_kick & ~command.allow_overspeed
    active = torch.where(receive, controlled(env) == 0, command.impact_count == 0)
    sensor = env.scene["feet_ground_contact"]
    last_air_time = sensor.data.last_air_time
    assert last_air_time is not None
    first_contact = sensor.compute_first_contact(dt=env.step_dt)
    landing = (last_air_time.clamp(0.0, 0.5) * first_contact).sum(dim=-1)
    far = ((ball_distance(env) - 0.5) / 0.5).clamp(0.0, 1.0)
    return landing * far * (_approach_velocity(env) > 0.1) * active
