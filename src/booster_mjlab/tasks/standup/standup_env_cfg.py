from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.config import flat, hf_pyramid_slope, perlin_noise, random_rough
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.utils.spec_config import CollisionCfg
from mjlab.viewer import ViewerConfig

from booster_mjlab.mdp.terrain import randomize_terrain_contact
from booster_mjlab.mdp.terminations import excessive_velocity
from booster_mjlab.tasks.standup.mdp.curriculums import (
    gravity_scale,
    smoothness_weights,
    standing_pose_weight,
)
from booster_mjlab.tasks.standup.mdp.events import (
    cache_disabled_state,
    reset_random_fall,
)
from booster_mjlab.tasks.standup.mdp.rewards import (
    excess_contact_force,
    idle_position_match,
    joint_acceleration,
    joint_jerk_l2,
    mechanical_power,
    standing,
    standing_pose,
)
from booster_mjlab.tasks.standup.mdp.standup_command import StandupCommandCfg

STANDUP_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    # Ten rows produce ten terrain levels from flat to 10 cm of relief.
    num_rows=10,
    num_cols=4,
    sub_terrains={
        "flat": flat(proportion=0.25),
        "heightfield": hf_pyramid_slope(
            proportion=0.25,
            # With an 8 m patch and 2 m center platform, this produces a
            # 10 cm maximum elevation difference at difficulty 1.0.
            slope_range=(0.0, 0.048),
            platform_width=2.0,
            border_width=0.25,
        ),
        "random_noise": random_rough(
            proportion=0.25,
            noise_range=(-0.05, 0.05),
            noise_step=0.01,
            border_width=0.25,
            scale_with_difficulty=True,
        ),
        "perlin_noise": perlin_noise(
            proportion=0.25,
            height_range=(0.0, 0.10),
            # Match the other heightfields' 10 cm grid. The preset's 5 cm
            # grid creates 160x160 cells and can exceed MuJoCo's per-hfield
            # collision candidate limit under a foot. Doubling
            # horizontal_scale preserves the Perlin feature size.
            resolution=0.1,
            horizontal_scale=0.2,
        ),
    },
    add_lights=True,
)


def make_standup_env_cfg() -> ManagerBasedRlEnvCfg:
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
        "command": ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "standup"},
        ),
    }
    critic_terms = {
        **actor_terms,
        # The critic gets ground-truth joint state without encoder bias or noise.
        "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
        "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
        "base_lin_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_lin_vel"},
        ),
        "foot_height": ObservationTermCfg(
            func=mdp.foot_height,
            params={"sensor_name": "foot_height_scan"},
        ),
        "foot_air_time": ObservationTermCfg(
            func=mdp.foot_air_time,
            params={"sensor_name": "feet_ground_contact"},
        ),
        "foot_contact": ObservationTermCfg(
            func=mdp.foot_contact,
            params={"sensor_name": "feet_ground_contact"},
        ),
        "foot_contact_forces": ObservationTermCfg(
            func=mdp.foot_contact_forces,
            params={"sensor_name": "feet_ground_contact"},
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
            terms=critic_terms, concatenate_terms=True, enable_corruption=False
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
    # Commands
    ##

    commands = {"standup": StandupCommandCfg()}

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
        "cache_disabled_state": EventTermCfg(func=cache_disabled_state, mode="step"),
        "reset_falling": EventTermCfg(
            func=reset_random_fall,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot")},
        ),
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
        "standing": RewardTermCfg(
            func=standing,
            weight=5.0,
            params={
                "command_name": "standup",
                "height_sensor_name": "trunk_height",
            },
        ),
        "standing_pose": RewardTermCfg(
            func=standing_pose,
            weight=0.25,
            params={
                "command_name": "standup",
                "height_sensor_name": "trunk_height",
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),
        "idle_position_match": RewardTermCfg(func=idle_position_match, weight=-1.0),
        "mechanical_power": RewardTermCfg(
            func=mechanical_power,
            weight=-0.0001,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
        ),
        "joint_acceleration": RewardTermCfg(
            func=joint_acceleration,
            weight=-1e-8,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
        ),
        "joint_jerk": RewardTermCfg(
            func=joint_jerk_l2,
            weight=-1e-12,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
        ),
        "excess_contact_force": RewardTermCfg(
            func=excess_contact_force,
            weight=-1.0,
            params={"force_scale": 100.0},
        ),
    }
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(
                # Preserve the terrain contact policy used by the standup checkpoints.
                collisions=(
                    CollisionCfg(
                        geom_names_expr=(".*",),
                        contype=1,
                        conaffinity=1,
                        condim=3,
                        priority=0,
                        friction=(0.01, 0.01, 0.01),
                        solmix=1.0,
                    ),
                ),
                terrain_type="generator",
                terrain_generator=replace(STANDUP_ROUGH_TERRAINS_CFG),
                max_init_terrain_level=2,
            ),
            num_envs=1,
            extent=2.0,
        ),
        observations=observations,
        actions=actions,
        commands=commands,
        events=events,
        rewards=rewards,
        terminations={
            "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
            "excessive_velocity": TerminationTermCfg(
                func=excessive_velocity,
                params={"max_base_speed": 10, "max_joint_speed": 60},
            ),
            "out_of_terrain_bounds": TerminationTermCfg(
                func=mdp.out_of_terrain_bounds,
                time_out=True,
            ),
        },
        curriculum={
            "gravity_scale": CurriculumTermCfg(func=gravity_scale),
            "standing_pose_weight": CurriculumTermCfg(func=standing_pose_weight),
            "smoothness_weights": CurriculumTermCfg(func=smoothness_weights),
        },
        metrics={},
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="",
            distance=3.0,
            elevation=-5.0,
            azimuth=90.0,
        ),
        sim=SimulationCfg(
            nconmax=80,
            njmax=1500,
            mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20),
        ),
        decimation=4,
        episode_length_s=5.0,
    )
