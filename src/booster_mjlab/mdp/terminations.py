"""Reusable termination terms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.terminations import bad_orientation
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def excessive_velocity(
    env: ManagerBasedRlEnv,
    max_root_linear_velocity: float = 10.0,
    max_joint_velocity: float = 60.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Detect 3D root speed or selected joint speeds strictly above their limits.

    Limits are in m/s and rad/s respectively. The default selection includes
    all joints, including passive joints. Tasks choose whether to use this term.
    """
    asset = env.scene[asset_cfg.name]
    root_speed = torch.linalg.vector_norm(asset.data.root_link_lin_vel_w, dim=-1)
    joint_speed = asset.data.joint_vel[:, asset_cfg.joint_ids].abs()
    return (root_speed > max_root_linear_velocity) | (
        joint_speed > max_joint_velocity
    ).any(dim=-1)


def stochastic_bad_orientation(
    env: ManagerBasedRlEnv,
    limit_angle: float,
    probability: float = 0.01,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Terminate independently with the given probability while tilted too far.

    ``limit_angle`` is in radians from upright.
    Sample once per environment per control step, only terminating if its current tilt exceeds the limit.
    At probability 0.01, a persistently tilted robot survives an expected 100 steps until termination (including the terminating step).
    Recovering below the limit immediately removes this termination risk; no countdown is retained.
    """
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between 0 and 1")
    tilted = bad_orientation(env, limit_angle, asset_cfg)
    return tilted & (torch.rand(tilted.shape, device=tilted.device) < probability)
