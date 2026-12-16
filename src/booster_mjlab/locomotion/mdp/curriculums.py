from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.tasks.velocity.mdp.curriculums import VelocityStage, commands_vel

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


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
