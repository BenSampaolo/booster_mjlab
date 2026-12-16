from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch

from mjlab.entity import Entity
from mjlab.envs.mdp.rewards import joint_acc_l2
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor, TerrainHeightSensor
from mjlab.tasks.velocity.mdp.rewards import feet_swing_height as _FeetSwingHeight
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.lab_api.string import resolve_matching_names_values

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    from booster_mjlab.tasks.velocity.mdp.gait import GaitFrequencyAction


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def penalty_multiplier(env, final_multiplier: float = 3.0) -> float:
    return 1.0 + (final_multiplier - 1.0) * min(
        max(env.common_step_counter / 60_000, 0.0), 1.0
    )


def scheduled_joint_acceleration(env) -> torch.Tensor:
    return joint_acc_l2(env) * penalty_multiplier(env)


def _joint_torque(env) -> torch.Tensor:
    return env.sim.data.qfrc_actuator[:, env.scene["robot"].indexing.joint_v_adr]


def scheduled_mechanical_power(env) -> torch.Tensor:
    power = (_joint_torque(env) * env.scene["robot"].data.joint_vel).abs().sum(-1)
    return power * penalty_multiplier(env, final_multiplier=2.5)


class ScheduledTorqueLoad:
    """Two-second EMA of squared torque: a load proxy, not motor temperature."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        self.load = torch.zeros_like(env.scene["robot"].data.joint_vel)
        self.alpha = -math.expm1(-env.step_dt / 2.0)
        self._step = None

    def __call__(self, env) -> torch.Tensor:
        step = (env._sim_step_counter, env.common_step_counter)
        if self._step != step:
            self.load.lerp_(_joint_torque(env).square(), self.alpha)
            self._step = step
        return self.load.sum(-1) * penalty_multiplier(env)

    def reset(self, env_ids=None) -> None:
        self.load[slice(None) if env_ids is None else env_ids] = 0.0


class ProlongedFootContact:
    """Per-foot stance cost; brief contact dropouts cannot restart the grace period."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        shape = env.scene[cfg.params["sensor_name"]].data.found.shape
        self.contact_time = torch.zeros(shape, device=env.device)
        self.air_steps = torch.zeros(shape, device=env.device, dtype=torch.long)
        self._step = None

    def __call__(
        self, env, sensor_name: str, command_name: str,
        grace_s: float = 0.3, full_cost_s: float = 0.6,
        reset_air_s: float = 0.06, command_threshold: float = 0.05,
    ) -> torch.Tensor:
        contact = env.scene[sensor_name].data.found > 0
        command = env.command_manager.get_command(command_name)
        active = (command.norm(dim=-1) > command_threshold) & (
            -env.scene["robot"].data.projected_gravity_b[:, 2] >= math.cos(math.pi / 4)
        )
        step = (env._sim_step_counter, env.common_step_counter)
        if self._step != step:
            self.air_steps = torch.where(contact, 0, self.air_steps + 1)
            self.contact_time += contact * env.step_dt
            reset = self.air_steps >= math.ceil(reset_air_s / env.step_dt - 1e-9)
            self.contact_time.masked_fill_(reset | ~active[:, None], 0)
            self.air_steps.masked_fill_(~active[:, None], 0)
            self._step = step
        fraction = ((self.contact_time - grace_s) / (full_cost_s - grace_s)).clamp(0, 1)
        cost = fraction.square() * (3 - 2 * fraction)
        return (cost * contact).sum(-1) * active

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.contact_time[ids] = 0
        self.air_steps[ids] = 0


def track_linear_velocity(
    env: "ManagerBasedRlEnv",
    std: float,
    command_name: str,
    std_at_rest: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    relative_std: float = 0.75,
    progress_weight: float = 0.0,
) -> torch.Tensor:
    """Reward for tracking the commanded base linear velocity.

    The commanded z velocity is assumed to be zero. The progress term, when
    enabled, still scores the xy error only.
    """
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    actual = asset.data.root_link_lin_vel_b
    xy_error_sq = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
    z_error_sq = torch.square(actual[:, 2])

    cmd_norm = torch.norm(command[:, :2], dim=1)
    sigma = torch.clamp(relative_std * cmd_norm, min=std_at_rest, max=std)
    tracking = torch.exp(-(xy_error_sq + z_error_sq) / torch.square(sigma))
    if progress_weight <= 0.0:
        return tracking

    xy_error = torch.sqrt(xy_error_sq)
    progress = torch.clamp(
        1.0 - xy_error / torch.clamp(cmd_norm, min=std_at_rest), 0.0, 1.0
    )
    return (1.0 - progress_weight) * tracking + progress_weight * progress


def joint_action_rate_l2(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Penalize motor action changes, not the additional gait-frequency action."""
    joint_dim = env.action_manager.get_term("joint_pos").action_dim
    return torch.sum(
        torch.square(
            env.action_manager.action[:, :joint_dim]
            - env.action_manager.prev_action[:, :joint_dim]
        ),
        dim=1,
    )


def gait_frequency_rate_l2(
    env: "ManagerBasedRlEnv", max_rate: float = 1.0
) -> torch.Tensor:
    """Squared raw-frequency changes beyond the allowed rate in Hz/s."""
    gait = cast("GaitFrequencyAction", env.action_manager.get_term("gait_frequency"))
    excess = (gait.raw_delta.abs() - max_rate * env.step_dt).clamp(min=0.0)
    return excess.square().squeeze(-1)


def gait_frequency_second_difference_l2(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """Penalize changes in ramp slope, not a steady frequency ramp."""
    gait = cast("GaitFrequencyAction", env.action_manager.get_term("gait_frequency"))
    return gait.raw_second_difference.square().squeeze(-1)


def feet_swing(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
    command_name: str,
    swing_period: float = 0.2,
) -> torch.Tensor:
    """B-Human T1 swing-window reward, using MuJoCo foot-ground contacts."""
    gait = cast("GaitFrequencyAction", env.action_manager.get_term("gait_frequency"))
    phase = gait.phase[:, 0]
    sensor: ContactSensor = env.scene[sensor_name]
    found = sensor.data.found
    assert found is not None
    contact = found > 0
    command = env.command_manager.get_command(command_name)
    assert command is not None
    moving = (command != 0).any(dim=-1)
    left_swing = (phase - 0.25).abs() < 0.5 * swing_period
    right_swing = (phase - 0.75).abs() < 0.5 * swing_period
    return (
        (left_swing & ~contact[:, 0]).float() + (right_swing & ~contact[:, 1]).float()
    ) * moving


def feet_clearance_minimum(
    env: "ManagerBasedRlEnv",
    target_height: float,
    height_sensor_name: str,
    command_name: str | None = None,
    command_threshold: float = 0.01,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize clearance below the minimum, weighted by horizontal foot speed."""
    asset: Entity = env.scene[asset_cfg.name]
    height_sensor = env.scene[height_sensor_name]
    assert isinstance(height_sensor, TerrainHeightSensor)
    foot_height = height_sensor.data.heights
    foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
    deficit = (target_height - foot_height).clamp(min=0.0)
    cost = torch.sum(deficit * torch.norm(foot_vel_xy, dim=-1), dim=1)
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            total_command = torch.norm(command[:, :2], dim=1) + command[:, 2].abs()
            cost *= (total_command > command_threshold).float()
    return cost


class feet_swing_height_minimum(_FeetSwingHeight):
    """Penalize peak swing height below the minimum, evaluated at landing."""

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        sensor_name: str,
        height_sensor_name: str,
        target_height: float,
        command_name: str,
        command_threshold: float,
    ) -> torch.Tensor:
        contact_sensor: ContactSensor = env.scene[sensor_name]
        command = env.command_manager.get_command(command_name)
        assert command is not None
        height_sensor: TerrainHeightSensor = env.scene[height_sensor_name]
        foot_heights = height_sensor.data.heights
        in_air = contact_sensor.data.found == 0
        self.peak_heights = torch.where(
            in_air,
            torch.maximum(self.peak_heights, foot_heights),
            self.peak_heights,
        )
        first_contact = contact_sensor.compute_first_contact(dt=self.step_dt)
        total_command = torch.norm(command[:, :2], dim=1) + command[:, 2].abs()
        active = (total_command > command_threshold).float()
        deficit = (1.0 - self.peak_heights / target_height).clamp(min=0.0)
        cost = torch.sum(torch.square(deficit) * first_contact.float(), dim=1) * active
        num_landings = torch.sum(first_contact.float())
        peak_heights_at_landing = self.peak_heights * first_contact.float()
        mean_peak_height = torch.sum(peak_heights_at_landing) / torch.clamp(
            num_landings, min=1
        )
        env.extras["log"]["Metrics/peak_height_mean"] = mean_peak_height
        self.peak_heights = torch.where(
            first_contact,
            torch.zeros_like(self.peak_heights),
            self.peak_heights,
        )
        return cost


def standing_pose_reward(
    env: "ManagerBasedRlEnv",
    command_name: str,
    command_threshold: float = 0.05,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Allow 0.05 rad per joint; one 0.5 rad error halves the pose score."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."

    default = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    current = asset.data.joint_pos[:, asset_cfg.joint_ids]
    excess = (torch.abs(current - default) - 0.05).clamp(min=0.0)
    pose_score = torch.pow(0.5, (excess / 0.45).square().sum(dim=1))

    linear_speed = torch.norm(command[:, :2], dim=1)
    angular_speed = torch.abs(command[:, 2])
    total_speed = linear_speed + angular_speed
    standing_scale = 1.0 - (total_speed / command_threshold).clamp(max=1.0)

    return pose_score * standing_scale


def low_ground_supported_height(
    env: "ManagerBasedRlEnv",
    height_sensor_name: str,
    contact_sensor_name: str,
    free_height: float = 0.40,
    full_penalty_height: float = 0.20,
) -> torch.Tensor:
    """Penalize being down, without penalizing feet-supported low running."""
    height = env.scene[height_sensor_name].data.heights[:, 0]
    depth = ((free_height - height) / (free_height - full_penalty_height)).clamp(0, 1)
    depth = depth.square() * (3 - 2 * depth)
    gravity = env.scene["robot"].data.projected_gravity_b
    tilt = torch.acos((-gravity[:, 2]).clamp(-1, 1))
    tilted = ((tilt - math.pi / 4) / (math.pi / 12)).clamp(0, 1)
    tilted = tilted.square() * (3 - 2 * tilted)
    found = env.scene[contact_sensor_name].data.found
    ground_supported = (found > 0).flatten(1).any(dim=1).float()
    return depth * torch.maximum(tilted, ground_supported)


def acceleration_up_target(
    command: torch.Tensor,
    velocity_xy: torch.Tensor,
    response_time: float,
    max_lean_angle: float,
    gravity: float,
) -> torch.Tensor:
    """Desired torso-up vector in the level, heading-aligned frame."""
    acceleration = (command[:, :2] - velocity_xy) / response_time
    # A rotating velocity target needs centripetal acceleration even when its
    # body-frame components are already tracked perfectly.
    acceleration += command[:, 2:3] * torch.stack(
        (-velocity_xy[:, 1], velocity_xy[:, 0]), dim=-1
    )
    magnitude = torch.linalg.vector_norm(acceleration, dim=-1)
    angle = max_lean_angle * torch.tanh(
        torch.atan(magnitude / gravity) / max_lean_angle
    )
    target = torch.cat(
        (
            acceleration * (torch.sin(angle) / magnitude.clamp_min(1e-8))[:, None],
            torch.cos(angle)[:, None],
        ),
        dim=-1,
    )
    return target


def variable_upright(
    env: "ManagerBasedRlEnv",
    command_name: str,
    std: float,
    response_time: float,
    max_lean_angle: float,
    angular_tolerance: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward alignment with requested acceleration, including braking and turns."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    heading = asset.data.heading_w
    c, s = torch.cos(heading), torch.sin(heading)
    velocity = asset.data.root_link_lin_vel_w
    # Use a level frame: pitching the torso must not change the measured
    # horizontal speed or reinterpret vertical bounce as forward motion.
    velocity_xy = torch.stack(
        (c * velocity[:, 0] + s * velocity[:, 1],
         -s * velocity[:, 0] + c * velocity[:, 1]), dim=-1
    )
    target = acceleration_up_target(
        command, velocity_xy, response_time, max_lean_angle,
        abs(env.cfg.sim.mujoco.gravity[2]),
    )
    target_w = torch.stack(
        (c * target[:, 0] - s * target[:, 1],
         s * target[:, 0] + c * target[:, 1], target[:, 2]), dim=-1
    )
    alignment = quat_apply_inverse(asset.data.root_link_quat_w, target_w)[:, 2]
    error = torch.acos(alignment.clamp(-1, 1))
    excess = (error - angular_tolerance).clamp_min(0)
    return torch.exp(-torch.square(excess / std))


class upper_body_posture_penalty:
    """Penalize upper-body joint deviation from the default pose."""

    def __init__(self, cfg: RewardTermCfg, env: "ManagerBasedRlEnv"):
        asset: Entity = env.scene[cfg.params["asset_cfg"].name]
        default_joint_pos = asset.data.default_joint_pos
        assert default_joint_pos is not None
        self.default_joint_pos = default_joint_pos

        _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)
        self.joint_names = joint_names

        stds = {}
        for regime in ("std_standing", "std_walking", "std_running"):
            _, _, values = resolve_matching_names_values(
                data=cfg.params[regime],
                list_of_strings=joint_names,
            )
            stds[regime] = torch.tensor(values, device=env.device, dtype=torch.float32)
        self.std_standing = stds["std_standing"]
        self.std_walking = stds["std_walking"]
        self.std_running = stds["std_running"]

    def __call__(
        self,
        env: "ManagerBasedRlEnv",
        std_standing,
        std_walking,
        std_running,
        asset_cfg: SceneEntityCfg,
        command_name: str,
        walking_threshold: float = 0.05,
        running_threshold: float = 1.5,
    ) -> torch.Tensor:
        del std_standing, std_walking, std_running

        asset: Entity = env.scene[asset_cfg.name]
        command = env.command_manager.get_command(command_name)
        assert command is not None, f"Command '{command_name}' not found."

        linear_speed = torch.norm(command[:, :2], dim=1)
        angular_speed = torch.abs(command[:, 2])
        total_speed = linear_speed + angular_speed

        standing_mask = (total_speed < walking_threshold).float()
        walking_mask = (
            (total_speed >= walking_threshold) & (total_speed < running_threshold)
        ).float()
        running_mask = (total_speed >= running_threshold).float()

        std = (
            self.std_standing * standing_mask.unsqueeze(1)
            + self.std_walking * walking_mask.unsqueeze(1)
            + self.std_running * running_mask.unsqueeze(1)
        )

        current = asset.data.joint_pos[:, asset_cfg.joint_ids]
        desired = self.default_joint_pos[:, asset_cfg.joint_ids]
        error_squared = torch.square(current - desired)
        return torch.mean(error_squared / (std**2), dim=1)
