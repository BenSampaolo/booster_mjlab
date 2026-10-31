"""Per-episode ball properties and progressively harder rolling passes."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from booster_mjlab.tasks.ball_interception.ball import BALL_INERTIA_RATIO

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@requires_model_fields(
    "geom_size",
    "geom_rbound",
    "geom_aabb",
    "body_mass",
    "body_inertia",
    recompute=RecomputeLevel.set_const,
)
def reset_pass(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    progress: float | None = None,
    radius_range: tuple[float, float] = (0.0975, 0.1075),
) -> None:
    """Reset after the robot joint reset; ``progress=1`` gives full-range play.

    Assumes flat terrain and the single-sphere entity from ``get_ball_cfg``.
    ``ball.radius``/``mass`` are per-world model views. ``pass_target_pos_w``
    remains fixed throughout an episode, independently of subsequent robot motion.
    """
    env_ids = resolve_env_ids(env, env_ids)
    count = len(env_ids)
    if progress is None:
        progress = min(env.common_step_counter / 100_000, 1.0)

    robot = env.scene["robot"]
    ball = env.scene["ball"]
    model = env.sim.model
    geom_id = ball.indexing.geoms[0].id
    body_id = ball.indexing.root_body_id

    radius = torch.empty(count, device=env.device).uniform_(*radius_range)
    mass = torch.empty(count, device=env.device).uniform_(0.35, 0.39)
    model.geom_size[env_ids, geom_id, 0] = radius
    # Keep broadphase bounds and thin-shell inertia consistent with the sphere.
    model.geom_rbound[env_ids, geom_id] = radius
    model.geom_aabb[env_ids, geom_id, 1] = radius[:, None]
    model.body_mass[env_ids, body_id] = mass
    model.body_inertia[env_ids, body_id] = (
        BALL_INERTIA_RATIO * mass * radius.square()
    )[:, None]
    ball.radius = model.geom_size[:, geom_id, 0]
    ball.mass = model.body_mass[:, body_id]

    robot_state = robot.data.default_root_state[env_ids].clone()
    robot_state[:, :3] += env.scene.env_origins[env_ids]
    yaw = torch.empty(count, device=env.device).uniform_(
        -math.pi * progress, math.pi * progress
    )
    zero = torch.zeros_like(yaw)
    robot_state[:, 3:7] = quat_mul(
        quat_from_euler_xyz(zero, zero, yaw), robot_state[:, 3:7]
    )
    robot_state[:, 7:13] = 0.0
    robot.write_root_state_to_sim(robot_state, env_ids=env_ids)

    distance = torch.empty(count, device=env.device).uniform_(1.0, 8.0)
    # Preserve true horizontal distance without near-zero lead time at d=1 m.
    offset_bound = (0.6 * distance).clamp(max=progress)
    offset = torch.empty(count, device=env.device).uniform_(-1.0, 1.0) * offset_bound
    x_separation = torch.sqrt(distance.square() - offset.square())
    arrival_time = torch.empty(count, device=env.device).uniform_(1.6, 5.0)
    speed = (x_separation / arrival_time).clamp(0.2, 5.0)

    ball_state = torch.zeros((count, 13), device=env.device)
    ball_state[:, 0] = robot_state[:, 0] + x_separation
    ball_state[:, 1] = robot_state[:, 1] + offset
    ball_state[:, 2] = env.scene.env_origins[env_ids, 2] + radius + 0.001
    ball_state[:, 3] = 1.0
    ball_state[:, 7] = -speed
    # v + omega x (0, 0, -radius) = 0 at the ground contact.
    ball_state[:, 11] = -speed / radius
    ball.write_root_state_to_sim(ball_state, env_ids=env_ids)

    if not hasattr(env, "pass_target_pos_w"):
        env.pass_target_pos_w = torch.zeros((env.num_envs, 3), device=env.device)
    target = ball_state[:, :3].clone()
    target[:, 0] = robot_state[:, 0] - 2.0
    env.pass_target_pos_w[env_ids] = target
