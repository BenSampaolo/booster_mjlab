"""Flat-ground ball interception, adapted from the velocity task."""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from booster_mjlab.mdp.terrain import randomize_terrain_contact
from booster_mjlab.mdp.terminations import (
    excessive_velocity,
    stochastic_bad_orientation,
)
from .mdp.events import reset_pass
from .mdp.observations import ball_state
from .mdp import rewards as ball_rewards
from .mdp.terminations import ball_escaped, target_reached


def make_ball_interception_env_cfg() -> ManagerBasedRlEnvCfg:
    """Create the shared ball-interception task configuration."""

    ##
    # Observations
    ##

    actor_terms = {
        "base_ang_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_ang_vel"},
            noise=Unoise(n_min=-0.2, n_max=0.2),
        ),
        "projected_gravity": ObservationTermCfg(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        ),
        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel,
            params={"biased": True},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel,
            noise=Unoise(n_min=-1.5, n_max=1.5),
        ),
        "actions": ObservationTermCfg(func=mdp.last_action),
        "ball": ObservationTermCfg(func=ball_state, params={"noisy": True}),
    }
    critic_terms = {
        **actor_terms,
        # The critic gets ground-truth joint state without encoder bias or noise.
        "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
        "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
        "ball": ObservationTermCfg(func=ball_state),
        "base_lin_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_lin_vel"},
        ),
        "foot_height": ObservationTermCfg(
            func=mdp.foot_height, params={"sensor_name": "foot_height_scan"}
        ),
        "foot_air_time": ObservationTermCfg(
            func=mdp.foot_air_time, params={"sensor_name": "feet_ground_contact"}
        ),
        "foot_contact": ObservationTermCfg(
            func=mdp.foot_contact, params={"sensor_name": "feet_ground_contact"}
        ),
        "foot_contact_forces": ObservationTermCfg(
            func=mdp.foot_contact_forces, params={"sensor_name": "feet_ground_contact"}
        ),
    }
    observations = {
        "actor": ObservationGroupCfg(
            terms=actor_terms,
            concatenate_terms=True,
            enable_corruption=True,
            history_length=10,
        ),
        "critic": ObservationGroupCfg(
            terms=critic_terms,
            concatenate_terms=True,
            enable_corruption=False,
        ),
    }

    ##
    # Actions
    ##

    actions = {
        "joint_pos": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=(".*",),
            scale=0.5,  # Override per robot
            use_default_offset=True,
        )
    }

    ##
    # Events
    ##

    events = {
        "terrain_contact": EventTermCfg(
            func=randomize_terrain_contact,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("terrain"),
                "solref_ranges": {0: (0.006, 0.03), 1: (0.95, 1.05)},
                "solimp_ranges": {0: (0.88, 0.92), 1: (0.94, 0.99), 2: (0.003, 0.01)},
                "shared_random": True,
            },
        ),
        "reset_robot_joints": EventTermCfg(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-0.1, 0.1),
                "velocity_range": (-0.1, 0.1),
                "asset_cfg": SceneEntityCfg("robot"),
            },
        ),
        "reset_pass": EventTermCfg(func=reset_pass, mode="reset"),
        "foot_friction": EventTermCfg(
            mode="startup",
            func=mdp.dr.geom_friction,
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=()),
                "operation": "abs",
                "ranges": (0.75, 1.25),
                "shared_random": True,  # Both feet share the same friction.
            },
        ),
        "encoder_bias": EventTermCfg(
            mode="startup",
            func=mdp.dr.encoder_bias,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "bias_range": (-0.015, 0.015),
            },
        ),
        "pd_gains": EventTermCfg(
            mode="startup",
            func=mdp.dr.pd_gains,
            params={
                "asset_cfg": SceneEntityCfg("robot", actuator_names=".*"),
                "operation": "scale",
                "kp_range": (0.8, 1.2),
                "kd_range": (0.8, 1.2),
            },
        ),
        # The trunk carries the payload, so its mass and COM move much further than the limbs'.
        "trunk_inertia": EventTermCfg(
            mode="startup",
            func=mdp.dr.pseudo_inertia,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=()),
                "alpha_range": (-0.05, 0.05),
                "t_range": (-0.05, 0.05),
            },
        ),
        "limb_inertia": EventTermCfg(
            mode="startup",
            func=mdp.dr.pseudo_inertia,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=()),
                "alpha_range": (-0.05, 0.05),
                "t_range": (-0.025, 0.025),
            },
        ),
    }

    ##
    # Rewards
    ##

    rewards = {
        # Rewards are dt-scaled: -5 gives -0.1 per failure at 50 Hz.
        "termination": RewardTermCfg(func=mdp.is_terminated, weight=-5.0),
        "ball_proximity": RewardTermCfg(func=ball_rewards.ball_proximity, weight=1.0),
        "ball_control": RewardTermCfg(func=ball_rewards.ball_control, weight=4.25),
        "upright": RewardTermCfg(func=ball_rewards.upright, weight=1.0),
        "body_ang_vel": RewardTermCfg(
            func=mdp.body_angular_velocity_penalty,
            weight=-0.01,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=())},
        ),
        "angular_momentum": RewardTermCfg(
            func=mdp.angular_momentum_penalty,
            weight=-0.005,
            params={"sensor_name": "robot/root_angmom"},
        ),
        "dof_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0),
        "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01),
        "foot_slip": RewardTermCfg(
            func=ball_rewards.foot_slip,
            weight=-0.2,
            params={"asset_cfg": SceneEntityCfg("robot", site_names=())},
        ),
        "soft_landing": RewardTermCfg(
            func=mdp.soft_landing,
            weight=-0.001,
            params={"sensor_name": "feet_ground_contact"},
        ),
        "self_collisions": RewardTermCfg(
            func=mdp.self_collision_cost,
            weight=-1.0,
            params={"sensor_name": "self_collision"},
        ),
        "upper_body_posture": RewardTermCfg(
            func=ball_rewards.upper_body_posture_penalty,
            weight=-0.1,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=(r"Head_.*", r".*_Shoulder_.*", r".*_Elbow_.*")
                )
            },
        ),
    }
    metrics = {
        "ball_distance": MetricsTermCfg(func=ball_rewards.ball_distance),
        "ball_speed": MetricsTermCfg(func=ball_rewards.ball_speed),
        "controlled_fraction": MetricsTermCfg(func=ball_rewards.controlled),
        "intercepted": MetricsTermCfg(func=ball_rewards.intercepted, reduce="max"),
        "missed": MetricsTermCfg(func=ball_rewards.missed, reduce="max"),
    }
    terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "ball_escaped": TerminationTermCfg(func=ball_escaped),
        "target_reached": TerminationTermCfg(func=target_reached),
        "excessive_velocity": TerminationTermCfg(
            func=excessive_velocity,
            params={"max_base_speed": 10, "max_joint_speed": 60},
        ),
        "out_of_terrain_bounds": TerminationTermCfg(
            func=mdp.out_of_terrain_bounds, time_out=True
        ),
        "fell_over": TerminationTermCfg(
            func=stochastic_bad_orientation,
            params={"limit_angle": math.radians(63.0), "probability": 0.02},
        ),
        "illegal_contact": TerminationTermCfg(
            func=mdp.illegal_contact,
            params={"sensor_name": "non_foot_ground_contact"},
        ),
    }
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            num_envs=1,
            extent=12.0,
        ),
        observations=observations,
        actions=actions,
        commands={},
        events=events,
        rewards=rewards,
        terminations=terminations,
        curriculum={},
        metrics=metrics,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="",
            distance=5.0,
            elevation=-15.0,
            azimuth=90.0,
        ),
        sim=SimulationCfg(
            nconmax=80,
            njmax=1500,
            mujoco=MujocoCfg(
                timestep=0.005, iterations=10, ls_iterations=20, cone="elliptic"
            ),
        ),
        decimation=4,
        episode_length_s=10.0,
    )
