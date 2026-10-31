from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .observations import sole_positions_w

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def ball_distance(env: ManagerBasedRlEnv) -> torch.Tensor:
    delta = (
        sole_positions_w(env)[..., :2]
        - env.scene["ball"].data.root_link_pos_w[:, None, :2]
    )
    return torch.linalg.vector_norm(delta, dim=-1).amin(dim=-1)


def ball_speed(env: ManagerBasedRlEnv) -> torch.Tensor:
    return torch.linalg.vector_norm(env.scene["ball"].data.root_link_lin_vel_w, dim=-1)


def upright(env: ManagerBasedRlEnv) -> torch.Tensor:
    gravity = env.scene["robot"].data.projected_gravity_b
    return torch.exp(-gravity[:, :2].square().sum(dim=-1) / 0.25) * (
        -gravity[:, 2]
    ).clamp(0, 1)


def ball_proximity(env: ManagerBasedRlEnv) -> torch.Tensor:
    ball = env.scene["ball"]
    near = 1.0 / (1.0 + (ball_distance(env) / 0.5).square())
    height = ball.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    grounded = (1.0 - (height - ball.radius).clamp(min=0) / 0.1).clamp(0, 1)
    return near * grounded * upright(env)


def ball_control(env: ManagerBasedRlEnv) -> torch.Tensor:
    ball = env.scene["ball"]
    near = torch.exp(-(ball_distance(env) / 0.3).square())
    slow = 1.0 / (1.0 + (ball_speed(env) / 0.1).square())
    robot_speed_sq = (
        env.scene["robot"].data.root_link_lin_vel_w[:, :2].square().sum(dim=-1)
    )
    # Weight stillness by ball slowness without reversing the incentive to slow the ball.
    settled = 1.0 / (1.0 + slow * robot_speed_sq / 0.2**2)
    # XY proximity alone would also reward holding the ball above the feet.
    height = ball.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    grounded = (1.0 - (height - ball.radius).clamp(min=0) / 0.1).clamp(0, 1)
    return near * slow * settled * grounded * upright(env)


def controlled(env: ManagerBasedRlEnv) -> torch.Tensor:
    ball = env.scene["ball"]
    height = ball.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    robot_speed = torch.linalg.vector_norm(
        env.scene["robot"].data.root_link_lin_vel_w[:, :2], dim=-1
    )
    return (
        (ball_distance(env) <= 0.3)
        & (ball_speed(env) <= 0.1)
        & (robot_speed <= 0.2)
        & (env.scene["robot"].data.projected_gravity_b[:, 2] < -0.9)
        & (height <= ball.radius + 0.05)
    ).float()


def intercepted(env: ManagerBasedRlEnv) -> torch.Tensor:
    return (
        (env.scene["ball_robot_contact"].data.found > 0).flatten(1).any(dim=1).float()
    )


def missed(env: ManagerBasedRlEnv) -> torch.Tensor:
    return (
        env.termination_manager.get_term("ball_escaped")
        | env.termination_manager.get_term("target_reached")
    ).float()


def foot_slip(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    in_contact = env.scene["feet_ground_contact"].data.found > 0
    velocity = env.scene[asset_cfg.name].data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
    return (velocity.square().sum(dim=-1) * in_contact).sum(dim=-1)


class upper_body_posture_penalty:
    """Penalize upper-body joint deviation from the default pose."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        asset = env.scene[cfg.params["asset_cfg"].name]
        _, names = asset.find_joints(cfg.params["asset_cfg"].joint_names)
        self.std = torch.tensor(
            [0.05 if name.startswith("Head_") else 0.15 for name in names],
            device=env.device,
        )

    def __call__(
        self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
    ) -> torch.Tensor:
        data = env.scene[asset_cfg.name].data
        error = (
            data.joint_pos[:, asset_cfg.joint_ids]
            - data.default_joint_pos[:, asset_cfg.joint_ids]
        )
        return (error / self.std).square().mean(dim=-1)
