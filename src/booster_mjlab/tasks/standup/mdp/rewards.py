from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.reward_manager import RewardTermCfg


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def standing_pose(
    env: ManagerBasedRlEnv,
    command_name: str,
    height_sensor_name: str,
    pose_std: float = 0.6,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    error = (
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    )
    pose = torch.exp(-error.square().mean(dim=-1) / pose_std**2)
    # Multiplication prevents a correct joint pose lying on the floor from earning the full reward.
    return pose * standing(env, command_name, height_sensor_name, asset_cfg)


def standing(
    env: ManagerBasedRlEnv,
    command_name: str,
    height_sensor_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    upright = (
        ((1.0 - asset.data.projected_gravity_b[:, 2]) * 0.5).clamp(0.0, 1.0).square()
    )
    height = env.scene[height_sensor_name].data.heights[:, 0]
    target_height = asset.data.default_root_state[:, 2]
    height_score = (height / target_height).clamp(0.0, 1.0) ** 2
    return command[:, 0] * upright * height_score


class idle_position_match:
    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        names = env.observation_manager.active_terms["actor"]
        dims = env.observation_manager.group_obs_term_dim["actor"]
        index = names.index("joint_pos")
        end = sum(dim[0] for dim in dims[: index + 1])
        # Flattened term history is oldest-to-newest; match only the newest frame.
        joint_dim = env.action_manager.get_term("joint_pos").action_dim
        self._joint_slice = slice(end - joint_dim, end)

    def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        # compute() returns the cached, corrupted pre-action observation here.
        observed = env.observation_manager.compute()["actor"][:, self._joint_slice]
        action = env.action_manager.get_term("joint_pos")
        default = env.scene["robot"].data.default_joint_pos[:, action.target_ids]
        target = action.raw_action * action.scale + action.offset
        # Compare in encoder coordinates; apply_actions subtracts encoder bias.
        error = target - (observed + default)
        enabled = env.command_manager.get_command("standup")[:, 0]
        return (~enabled) * error.square().mean(dim=-1)


def joint_acceleration(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    acceleration = env.scene[asset_cfg.name].data.joint_acc[:, asset_cfg.joint_ids]
    enabled = env.command_manager.get_command("standup")[:, 0]
    return enabled * acceleration.square().sum(dim=-1)


def mechanical_power(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    torque = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
    velocity = asset.data.joint_vel[:, asset_cfg.joint_ids]
    enabled = env.command_manager.get_command("standup")[:, 0]
    return enabled * (torque * velocity).abs().mean(dim=-1)


class joint_jerk_l2:
    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        asset_cfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)
        self._previous_acc = torch.zeros_like(env.scene[asset_cfg.name].data.joint_acc)
        self._valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self._valid[slice(None) if env_ids is None else env_ids] = False

    def __call__(
        self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
    ) -> torch.Tensor:
        acceleration = env.scene[asset_cfg.name].data.joint_acc
        jerk = (
            acceleration[:, asset_cfg.joint_ids]
            - self._previous_acc[:, asset_cfg.joint_ids]
        ) / env.step_dt
        # Reset discontinuities are not physical jerk; wait for two real samples.
        penalty = torch.where(self._valid, jerk.square().sum(dim=-1), 0.0)
        self._previous_acc.copy_(acceleration)
        self._valid.fill_(True)
        enabled = env.command_manager.get_command("standup")[:, 0]
        return enabled * penalty


class excess_contact_force:
    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        robot = env.scene["robot"]
        body_ids = robot.indexing.body_ids.cpu().numpy()
        masses = env.sim.mj_model.body_mass[body_ids]
        head_ids, _ = robot.find_bodies(r"Head_[12]")
        # Nominal 1g allowances stay fixed across gravity/mass randomization.
        weight = float(masses.sum()) * 9.81
        head_weight = float(masses[head_ids].sum()) * 9.81
        self._allowances = {
            "torso_ground_contact": weight,
            "limbs_ground_contact": 0.5 * weight,
            "head_ground_contact": 1.5 * head_weight,
        }

    def __call__(
        self, env: ManagerBasedRlEnv, force_scale: float = 100.0
    ) -> torch.Tensor:
        penalty = torch.zeros(env.num_envs, device=env.device)
        for sensor_name, allowance in self._allowances.items():
            forces = env.scene[sensor_name].data.force_history
            assert forces is not None
            excess = (forces.norm(dim=-1) - allowance).clamp_min(0.0)
            # Square before averaging substeps; RewardManager applies policy dt.
            penalty += (excess / force_scale).square().mean(dim=-1).sum(dim=-1)
        return penalty
