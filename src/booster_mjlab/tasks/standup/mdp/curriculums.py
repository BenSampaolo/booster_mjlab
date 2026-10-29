from __future__ import annotations

from typing import TYPE_CHECKING

import warp as wp

if TYPE_CHECKING:
    import torch

    from mjlab.envs import ManagerBasedRlEnv


def standing_pose_weight(
    env: ManagerBasedRlEnv, env_ids: torch.Tensor | slice | None
) -> float:
    # 1,000–3,000 iterations at the configured 24 policy steps per iteration.
    progress = max(0.0, min((env.common_step_counter - 24_000) / 48_000, 1.0))
    weight = 0.25 + 0.75 * progress
    env.reward_manager.get_term_cfg("standing_pose").weight = weight
    return weight


def smoothness_weights(
    env: ManagerBasedRlEnv, env_ids: torch.Tensor | slice | None
) -> dict[str, float]:
    # 4,000–7,000 iterations at the configured 24 policy steps per iteration.
    progress = max(0.0, min((env.common_step_counter - 96_000) / 72_000, 1.0))
    weights = {
        "joint_acceleration": -1e-8 * (1.0 + 4.0 * progress),
        "joint_jerk": -1e-12 * (1.0 + 4.0 * progress),
    }
    for name, weight in weights.items():
        env.reward_manager.get_term_cfg(name).weight = weight
    return weights


def gravity_scale(
    env: ManagerBasedRlEnv, env_ids: torch.Tensor | slice | None
) -> float:
    scale = 0.2 + 0.8 * min(env.common_step_counter / 75_000, 1.0)
    gravity = tuple(value * scale for value in env.cfg.sim.mujoco.gravity)
    # Gravity is shared across worlds; reset-time curriculum updates apply globally.
    # Mutate the existing GPU array so captured simulation graphs see the change.
    env.sim.wp_model.opt.gravity.fill_(wp.vec3(*gravity))
    env.sim.mj_model.opt.gravity[:] = gravity
    return scale
