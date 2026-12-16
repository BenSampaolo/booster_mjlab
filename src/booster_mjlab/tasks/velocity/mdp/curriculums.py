from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.tasks.velocity.mdp.curriculums import VelocityStage, commands_vel

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def reward_weight_linear(env, env_ids, reward_name: str, stages: list[dict]):
    weight = float(
        np.interp(
            env.common_step_counter,
            [stage["step"] for stage in stages],
            [stage["weight"] for stage in stages],
        )
    )
    cfg = env.reward_manager.get_term_cfg(reward_name)
    cfg.weight = weight
    return {"weight": weight}


def terrain_levels_linear(env, env_ids, num_steps: int = 60_000):
    """Select pre-generated difficulty rows on reset, never move live episodes."""
    terrain = env.scene.terrain
    if terrain.terrain_origins is None:
        return {}
    generator = terrain.cfg.terrain_generator
    if generator is None or not generator.curriculum:
        return {}
    progress = min(max(env.common_step_counter / num_steps, 0.0), 1.0)
    level = int(progress * (terrain.terrain_origins.shape[0] - 1))
    terrain.terrain_levels[env_ids] = level
    terrain.env_origins[env_ids] = terrain.terrain_origins[
        terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids]
    ]
    return {"mean": terrain.terrain_levels.float().mean()}


def commands_vel_linear(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    velocity_stages: list[VelocityStage],
) -> dict[str, torch.Tensor]:
    """Interpolate range limits at the restored training step, clamping endpoints."""
    step = env.common_step_counter
    interpolated: VelocityStage = {
        "step": step,
        "lin_vel_x": None,
        "lin_vel_y": None,
        "ang_vel_z": None,
    }
    for key in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
        points = []
        for stage in velocity_stages:
            bounds = stage[key]
            if bounds is not None:
                points.append((stage["step"], *bounds))
        if points:
            steps, lower, upper = zip(*points)
            interpolated[key] = (
                float(np.interp(step, steps, lower)),
                float(np.interp(step, steps, upper)),
            )
    return commands_vel(env, env_ids, command_name, [interpolated])
