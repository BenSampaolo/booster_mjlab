"""Ball model randomization is startup-only, never in partial resets."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields

from booster_mjlab.environment.ball.sphere import BALL_INERTIA_RATIO, BALL_RADIUS

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def randomize_ball_mass(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    mass_range: tuple[float, float] = (0.35, 0.39),
) -> None:
    env_ids = resolve_env_ids(env, env_ids)
    ball = env.scene["ball"]
    body_id = ball.indexing.root_body_id
    mass = torch.empty(len(env_ids), device=env.device).uniform_(*mass_range)
    env.sim.model.body_mass[env_ids, body_id] = mass
    env.sim.model.body_inertia[env_ids, body_id] = (
        BALL_INERTIA_RATIO * mass * BALL_RADIUS**2
    )[:, None]
    ball.mass = env.sim.model.body_mass[:, body_id]
    ball.radius = torch.full((env.num_envs,), BALL_RADIUS, device=env.device)
