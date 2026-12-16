from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.envs.mdp.rewards import is_terminated, joint_pos_limits
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor, TerrainHeightSensor
from mjlab.tasks.velocity.mdp.rewards import (
    angular_momentum_penalty,
    body_angular_velocity_penalty,
    self_collision_cost,
    soft_landing,
)
from mjlab.utils.lab_api.math import quat_apply_inverse

from booster_mjlab.tasks.velocity.mdp.arm_control import (
    LEG_JOINTS,
    arm_aware_action_rate,
)
from booster_mjlab.tasks.velocity.mdp.rewards import (
    gait_frequency_rate_l2,
    gait_frequency_second_difference_l2,
    upper_body_posture_penalty as _UpperBodyPosturePenalty,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_TARGET_FOOT_HEIGHT = 0.06


def _command(env: ManagerBasedRlEnv):
    from .command import get_kick

    return get_kick(env)


def _approach_demand(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Requested locomotion demand, independent of the requested launch speed."""
    command = _command(env)
    demand = (command.stance_distance / 1.0).clamp(0.0, 2.0)
    return demand * ~command.has_ball_contact * (command.command[:, 2] > 0)


def _recovery_active(env: ManagerBasedRlEnv) -> torch.Tensor:
    command = _command(env)
    # Invalid leg touches must not unlock standing rewards earlier than foot strikes.
    # An explicit zero-speed request without a kick is already a standing task.
    follow_through_done = (command.requested_speed == 0) | (
        command.time_since_contact >= 1.0
    )
    return (command.command[:, 2] == 0) & follow_through_done


def _walking_scale(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Fade gait shaping near the ball and require useful approach progress."""
    command = _command(env)
    robot_xy = env.scene["robot"].data.root_link_pos_w[:, :2]
    ball_xy = env.scene["ball"].data.root_link_pos_w[:, :2]
    distance = torch.linalg.vector_norm(ball_xy - robot_xy, dim=-1)
    proximity_fade = ((distance - 0.4) / 0.4).clamp(0.0, 1.0)
    progress_gate = (command.approach_rate / 0.5).clamp(0.0, 1.0)
    return (
        proximity_fade
        * progress_gate
        * ~command.has_ball_contact
        * (command.command[:, 2] > 0)
    )


def outcome(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Pay phase-adjusted kick quality once; RewardManager applies policy dt."""
    command = _command(env)
    return command.outcome_pulse * command.outcome_quality / env.step_dt


class DirectedStrike:
    """Score pre-contact leg swing once, paid only with a valid measured outcome."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        del cfg
        self._previous_score = torch.zeros((env.num_envs, 2), device=env.device)
        self._strike_score = torch.zeros(env.num_envs, device=env.device)
        self._sample_step = torch.full(
            (env.num_envs,), -1, dtype=torch.long, device=env.device
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._previous_score[ids] = 0.0
        self._strike_score[ids] = 0.0
        self._sample_step[ids] = -1

    def __call__(
        self, env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
    ) -> torch.Tensor:
        from .command import _foot_contacts

        command = _command(env)
        step = env.episode_length_buf
        new_step = step != self._sample_step
        first_hit = (
            new_step & (step == self._sample_step + 1) & (command.time_since_hit == 0)
        )
        feet = _foot_contacts(env.scene["foot_ball_contact"], history=True).flip(-1)
        first_substep = feet.any(dim=1).float().argmax(dim=1)
        first_feet = feet.gather(
            2, first_substep[:, None, None].expand(-1, 2, 1)
        ).squeeze(-1)
        first_score = (self._previous_score * first_feet).sum(dim=1)
        first_score /= first_feet.sum(dim=1).clamp_min(1)
        self._strike_score.copy_(
            torch.where(first_hit, first_score, self._strike_score)
        )

        # Use the previous policy-step sample, not collision-altered foot velocity.
        # Relative forward speed prevents a rigid foot carried by the torso scoring.
        robot: Entity = env.scene[asset_cfg.name]
        foot_position = robot.data.site_pos_w[:, asset_cfg.site_ids]
        velocity = robot.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
        velocity_direction = velocity / velocity.norm(dim=-1, keepdim=True).clamp_min(
            1.0e-6
        )
        direction = command.direction_w[:, None, :]
        offset = foot_position - robot.data.root_link_pos_w[:, None, :]
        carried_velocity = robot.data.root_link_lin_vel_w[:, None, :] + torch.cross(
            robot.data.root_link_ang_vel_w[:, None, :].expand_as(offset), offset, dim=-1
        )
        relative_velocity = velocity - carried_velocity[:, :, :2]
        forward_speed = (relative_velocity * direction).sum(dim=-1)
        speed_score = (
            forward_speed / command.requested_speed[:, None].clamp_min(1.0e-6)
        ).clamp(0.0, 1.0)
        alignment = (velocity_direction * direction).sum(dim=-1).clamp(0.0, 1.0)
        to_ball = (
            env.scene["ball"].data.root_link_pos_w[:, None, :2]
            - foot_position[:, :, :2]
        )
        ball_direction = to_ball / to_ball.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
        approach_alignment = (
            (velocity_direction * ball_direction).sum(dim=-1).clamp(0.0, 1.0)
        )
        score = speed_score * alignment.square() * approach_alignment.square()
        self._previous_score.copy_(
            torch.where(new_step[:, None], score, self._previous_score)
        )
        self._sample_step.copy_(step)
        return torch.where(command.outcome_pulse, self._strike_score / env.step_dt, 0.0)


def approach(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Reward potential progress toward either valid stance point."""
    return _command(env).approach_rate


def upright(
    env: ManagerBasedRlEnv,
    std: float,
    min_lean_angle: float,
    max_lean_angle: float,
    max_lean_speed: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Allow more lean while the task still demands a fast approach."""
    asset: Entity = env.scene[asset_cfg.name]
    demand = _approach_demand(env)
    progress = (demand / max_lean_speed).clamp(max=1.0)
    allowed_lean = min_lean_angle + (max_lean_angle - min_lean_angle) * progress

    if asset_cfg.body_ids:
        body_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
    else:
        body_quat_w = asset.data.root_link_quat_w
    projected_gravity_b = quat_apply_inverse(body_quat_w, asset.data.gravity_vec_w)
    tilt = torch.acos((-projected_gravity_b[:, 2]).clamp(-1.0, 1.0))
    excess_tilt = (tilt - allowed_lean).clamp(min=0.0)
    return torch.exp(-torch.square(excess_tilt / std))


def torso_height_error(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Squared root-height error from the robot's default standing height."""
    asset: Entity = env.scene[asset_cfg.name]
    height = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    target = asset.data.default_root_state[:, 2]
    return torch.square(height - target)


def recovery_speed(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Penalize horizontal root speed after the one-second strike follow-through."""
    speed_sq = env.scene["robot"].data.root_link_lin_vel_w[:, :2].square().sum(dim=-1)
    return speed_sq * _recovery_active(env)


def _standing_pose_score(asset: Entity, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    default = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    current = asset.data.joint_pos[:, asset_cfg.joint_ids]
    excess = (torch.abs(current - default) - 0.05).clamp(min=0.0)
    return torch.pow(0.5, (excess / 0.45).square().sum(dim=1))


def standing_pose(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    leg_asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Reward recovery pose while excluding externally owned arms."""
    asset: Entity = env.scene[asset_cfg.name]
    body = _standing_pose_score(asset, asset_cfg)
    legs = _standing_pose_score(asset, leg_asset_cfg)
    arm_override = env.action_manager.get_term("joint_pos").arm_override
    active = _recovery_active(env)
    return torch.where(arm_override, legs, body) * active


class ApproachAwareUpperBodyPosture(_UpperBodyPosturePenalty):
    """Velocity-task arm posture with kick approach demand and ownership masking."""

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        std_standing,
        std_walking,
        std_running,
        asset_cfg: SceneEntityCfg,
        walking_threshold: float = 0.05,
        running_threshold: float = 1.0,
    ) -> torch.Tensor:
        del std_standing, std_walking, std_running

        demand = _approach_demand(env)
        standing_mask = (demand < walking_threshold).float()
        walking_mask = (
            (demand >= walking_threshold) & (demand < running_threshold)
        ).float()
        running_mask = (demand >= running_threshold).float()
        std = (
            self.std_standing * standing_mask[:, None]
            + self.std_walking * walking_mask[:, None]
            + self.std_running * running_mask[:, None]
        )

        asset: Entity = env.scene[asset_cfg.name]
        current = asset.data.joint_pos[:, asset_cfg.joint_ids]
        desired = self.default_joint_pos[:, asset_cfg.joint_ids]
        cost = torch.mean(torch.square(current - desired) / torch.square(std), dim=1)
        arm_override = env.action_manager.get_term("joint_pos").arm_override
        return cost * ~arm_override


def feet_swing(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    swing_period: float = 0.2,
) -> torch.Tensor:
    """B-Human swing-window reward gated by useful pre-strike approach."""
    gait = env.action_manager.get_term("gait_frequency")
    phase = gait.phase[:, 0]
    sensor: ContactSensor = env.scene[sensor_name]
    found = sensor.data.found
    assert found is not None
    contact = found > 0
    left_swing = (phase - 0.25).abs() < 0.5 * swing_period
    right_swing = (phase - 0.75).abs() < 0.5 * swing_period
    score = (left_swing & ~contact[:, 0]).float() + (
        right_swing & ~contact[:, 1]
    ).float()
    return score * _walking_scale(env)


def feet_air_time(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    threshold_min: float = 0.05,
    threshold_max: float = 0.5,
) -> torch.Tensor:
    """Reward bounded foot flight time during useful pre-strike approach."""
    sensor: ContactSensor = env.scene[sensor_name]
    current_air_time = sensor.data.current_air_time
    assert current_air_time is not None
    in_range = (current_air_time > threshold_min) & (current_air_time < threshold_max)
    return in_range.float().sum(dim=1) * _walking_scale(env)


def feet_clearance_minimum(
    env: ManagerBasedRlEnv,
    target_height: float,
    height_sensor_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize clearance below the minimum during useful approach steps."""
    asset: Entity = env.scene[asset_cfg.name]
    height_sensor = env.scene[height_sensor_name]
    assert isinstance(height_sensor, TerrainHeightSensor)
    deficit = (target_height - height_sensor.data.heights).clamp(min=0.0)
    foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
    cost = (deficit * torch.linalg.vector_norm(foot_vel_xy, dim=-1)).sum(dim=1)
    return cost * _walking_scale(env)


class FeetSwingHeightMinimum:
    """Penalize peak swing height below the minimum at gated landings."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        height_sensor = env.scene[cfg.params["height_sensor_name"]]
        assert isinstance(height_sensor, TerrainHeightSensor)
        self.peak_heights = torch.zeros(
            (env.num_envs, height_sensor.num_frames),
            device=env.device,
            dtype=torch.float32,
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self.peak_heights[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        sensor_name: str,
        height_sensor_name: str,
        target_height: float,
    ) -> torch.Tensor:
        contact_sensor: ContactSensor = env.scene[sensor_name]
        height_sensor = env.scene[height_sensor_name]
        assert isinstance(height_sensor, TerrainHeightSensor)
        foot_heights = height_sensor.data.heights
        found = contact_sensor.data.found
        assert found is not None
        in_air = found == 0
        self.peak_heights = torch.where(
            in_air,
            torch.maximum(self.peak_heights, foot_heights),
            self.peak_heights,
        )
        first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)
        deficit = (1.0 - self.peak_heights / target_height).clamp(min=0.0)
        cost = (deficit.square() * first_contact.float()).sum(dim=1)
        self.peak_heights = torch.where(
            first_contact, torch.zeros_like(self.peak_heights), self.peak_heights
        )
        return cost * _walking_scale(env)


def foot_slip(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize support-foot sliding in every phase of the attempt."""
    sensor: ContactSensor = env.scene[sensor_name]
    found = sensor.data.found
    assert found is not None
    velocity = env.scene[asset_cfg.name].data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
    return (velocity.square().sum(dim=-1) * (found > 0)).sum(dim=-1)


class NonfootContactEvents:
    """Count threshold-crossing non-foot ball contacts, including substep events."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        del cfg
        self._last_contact = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        self._last_contact[slice(None) if env_ids is None else env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        sensor_names: tuple[str, ...],
        force_threshold: float = 1.0,
    ) -> torch.Tensor:
        contact = None
        for sensor_name in sensor_names:
            history = env.scene[sensor_name].data.force_history
            assert history is not None
            sensor_contact = (history.norm(dim=-1) > force_threshold).any(dim=1)
            if contact is not None and contact.shape != sensor_contact.shape:
                raise ValueError(
                    "Non-foot contact sensors must share a history length."
                )
            contact = sensor_contact if contact is None else contact | sensor_contact
        assert contact is not None

        contact = contact.flip(dims=(1,))
        previous = torch.cat((self._last_contact[:, None], contact[:, :-1]), dim=1)
        new_events = (contact & ~previous).sum(dim=1)
        self._last_contact.copy_(contact[:, -1])
        return new_events.float() / env.step_dt


def make_kick_reward_cfg() -> dict[str, RewardTermCfg]:
    """Build the complete kick reward set without mutating the velocity task cfg."""
    trunk = SceneEntityCfg("robot", body_names=("Trunk",))
    feet = SceneEntityCfg("robot", site_names=("left_foot", "right_foot"))
    policy_joints = SceneEntityCfg("robot", joint_names=(r"(?!Head_).*",))
    leg_joints = SceneEntityCfg("robot", joint_names=LEG_JOINTS)

    return {
        "termination": RewardTermCfg(func=is_terminated, weight=-100.0),
        "outcome": RewardTermCfg(func=outcome, weight=20.0),
        "directed_strike": RewardTermCfg(
            func=DirectedStrike, weight=2.0, params={"asset_cfg": feet}
        ),
        "approach": RewardTermCfg(func=approach, weight=2.0),
        "upright": RewardTermCfg(
            func=upright,
            weight=1.0,
            params={
                "std": math.sqrt(0.20),
                "min_lean_angle": math.radians(10.0),
                "max_lean_angle": math.radians(60.0),
                "max_lean_speed": 2.0,
                "asset_cfg": trunk,
            },
        ),
        "body_ang_vel": RewardTermCfg(
            func=body_angular_velocity_penalty,
            weight=-0.01,
            params={"asset_cfg": trunk},
        ),
        "angular_momentum": RewardTermCfg(
            func=angular_momentum_penalty,
            weight=-0.005,
            params={"sensor_name": "robot/root_angmom"},
        ),
        "dof_pos_limits": RewardTermCfg(func=joint_pos_limits, weight=-1.0),
        "action_rate_l2": RewardTermCfg(func=arm_aware_action_rate, weight=-0.01),
        "gait_frequency_rate": RewardTermCfg(
            func=gait_frequency_rate_l2,
            weight=-0.001,
            params={"max_rate": 1.0},
        ),
        "gait_frequency_consistency": RewardTermCfg(
            func=gait_frequency_second_difference_l2,
            weight=-0.0001,
        ),
        "feet_swing": RewardTermCfg(
            func=feet_swing,
            weight=3.0,
            params={"sensor_name": "feet_ground_contact", "swing_period": 0.2},
        ),
        "air_time": RewardTermCfg(
            func=feet_air_time,
            weight=0.1,
            params={
                "sensor_name": "feet_ground_contact",
                "threshold_min": 0.05,
                "threshold_max": 0.5,
            },
        ),
        "foot_clearance": RewardTermCfg(
            func=feet_clearance_minimum,
            weight=-2.0,
            params={
                "target_height": _TARGET_FOOT_HEIGHT,
                "height_sensor_name": "foot_height_scan",
                "asset_cfg": feet,
            },
        ),
        "foot_swing_height": RewardTermCfg(
            func=FeetSwingHeightMinimum,
            weight=-0.25,
            params={
                "sensor_name": "feet_ground_contact",
                "height_sensor_name": "foot_height_scan",
                "target_height": _TARGET_FOOT_HEIGHT,
            },
        ),
        "foot_slip": RewardTermCfg(
            func=foot_slip,
            weight=-0.2,
            params={"sensor_name": "feet_ground_contact", "asset_cfg": feet},
        ),
        "soft_landing": RewardTermCfg(
            func=soft_landing,
            weight=-0.001,
            params={"sensor_name": "feet_ground_contact"},
        ),
        "self_collisions": RewardTermCfg(
            func=self_collision_cost,
            weight=-1.0,
            params={"sensor_name": "self_collision"},
        ),
        "upper_body_posture": RewardTermCfg(
            func=ApproachAwareUpperBodyPosture,
            weight=-0.1,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=(r".*_Shoulder_.*", r".*_Elbow_.*")
                ),
                "std_standing": {
                    r".*_Shoulder_.*": 0.15,
                    r".*_Elbow_.*": 0.15,
                },
                "std_walking": {
                    r".*_Shoulder_.*": 0.15,
                    r".*_Elbow_.*": 0.15,
                },
                "std_running": {
                    r".*_Shoulder_Pitch": 0.5,
                    r".*_Shoulder_Roll": 0.2,
                    r".*_Elbow_.*": 0.35,
                },
                "walking_threshold": 0.05,
                "running_threshold": 1.0,
            },
        ),
        "standing_pose": RewardTermCfg(
            func=standing_pose,
            weight=0.5,
            params={"asset_cfg": policy_joints, "leg_asset_cfg": leg_joints},
        ),
        "recovery_speed": RewardTermCfg(func=recovery_speed, weight=-0.5),
        "nonfoot_ball_contact": RewardTermCfg(
            func=NonfootContactEvents,
            weight=-1.0,
            params={
                "sensor_names": ("leg_ball_contact", "forbidden_ball_contact"),
                "force_threshold": 1.0,
            },
        ),
    }
