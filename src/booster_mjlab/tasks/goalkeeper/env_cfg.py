"""Serial K1 goalkeeper on flat ground."""

from dataclasses import dataclass

import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg, mdp as common
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity.mdp import self_collision_cost
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.noise import UniformNoiseCfg

from booster_mjlab.environment.goal.goal_constants import get_spec
from booster_mjlab.robots.booster_k1.k1_constants import get_spec as get_robot_spec
from booster_mjlab.environment.ball.sphere import get_ball_cfg
from booster_mjlab.mdp.terrain import randomize_terrain_contact
from booster_mjlab.mdp.terminations import excessive_velocity
from booster_mjlab.robots import K1_ACTION_SCALE, get_k1_robot_cfg
from booster_mjlab.tasks.velocity.mdp.arm_control import (
    ArmControlAction,
    ArmControlActionCfg,
)
from booster_mjlab.tasks.velocity.mdp.events import DurationCoupledPush

from . import mdp
from .command import KickCommandCfg, change_request, kick_observation, kick_reward
from .shaping import Approach, DirectedStrike, positioning, scheduled_penalty
from .geometry import AREA_HALF_WIDTH, DEPTH


class GoalkeeperArmAction(ArmControlAction):
    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        # Long cooldowns alone would never trigger during an eight-second episode.
        early = torch.rand(self.num_envs, device=self.device) < 0.1
        onset = self._sample_steps(0.5, 4.0)
        self._duration[ids] = torch.where(early, onset, self._duration)[ids]

    def _sample_steps(self, low, high):
        # Reuse the velocity task's motion library but make takeovers infrequent.
        if (low, high) == (3.0, 8.0):
            low, high = 30.0, 80.0
        return super()._sample_steps(low, high)


@dataclass(kw_only=True)
class GoalkeeperArmActionCfg(ArmControlActionCfg):
    def build(self, env):
        return GoalkeeperArmAction(self, env)


def ball_spec():
    spec = get_ball_cfg().spec_fn()
    # Underdamped sphere contact permits actual ground/post bounces without obstacles.
    spec.geom("ball_collision").solref = (0.02, 0.6)
    return spec


def goalkeeper_robot_spec():
    spec = get_robot_spec()
    head = spec.geom("head_2_collision")
    # Local bounding box of Head_2_Collision.STL (half extents in metres).
    head.type = mujoco.mjtGeom.mjGEOM_BOX
    head.meshname = ""
    head.pos = (0.00021, -0.00010, 0.06213)
    head.size = (0.06230, 0.07834, 0.08894)
    return spec


def goal_spec():
    spec = get_spec()
    # Keep the front frame at y=0; the rear and side supports sit behind it.
    for geom in list(spec.geoms):
        if geom.type == mujoco.mjtGeom.mjGEOM_BOX and geom.pos[1] < 0:
            spec.delete(geom)
    for body in spec.bodies:
        if body.name != "world":
            body.name = "goal_frame"
    # Noncolliding geometry is visible in both viewers without per-step CPU transfers.
    for i, (start, end) in enumerate(
        (
            ((-AREA_HALF_WIDTH, 0), (AREA_HALF_WIDTH, 0)),
            ((-AREA_HALF_WIDTH, DEPTH), (AREA_HALF_WIDTH, DEPTH)),
            ((-AREA_HALF_WIDTH, 0), (-AREA_HALF_WIDTH, DEPTH)),
            ((AREA_HALF_WIDTH, 0), (AREA_HALF_WIDTH, DEPTH)),
        )
    ):
        spec.worldbody.add_geom(
            name=f"allowed_area_{i}",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=(*start, 0.008, *end, 0.008),
            size=(0.008, 0, 0),
            contype=0,
            conaffinity=0,
            group=2,
            rgba=(0.1, 0.9, 0.2, 0.6),
        )
    return spec


def _randomization():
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
            func=common.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-0.1, 0.1),
                "velocity_range": (-0.1, 0.1),
                "asset_cfg": SceneEntityCfg("robot"),
            },
        ),
        "foot_friction": EventTermCfg(
            func=common.dr.geom_friction,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", geom_names=("left_foot_collision", "right_foot_collision")
                ),
                "operation": "abs",
                "ranges": (0.75, 1.25),
                "shared_random": True,
            },
        ),
        "encoder_bias": EventTermCfg(
            func=common.dr.encoder_bias,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "bias_range": (-0.015, 0.015),
            },
        ),
        "pd_gains": EventTermCfg(
            func=common.dr.pd_gains,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", actuator_names=".*"),
                "operation": "scale",
                "kp_range": (0.8, 1.2),
                "kd_range": (0.8, 1.2),
            },
        ),
    }
    for name, pattern, shift in (
        ("trunk", "Trunk", 0.05),
        ("limb", r"(?!Trunk$).*", 0.025),
    ):
        events[f"{name}_inertia"] = EventTermCfg(
            func=common.dr.pseudo_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=(pattern,)),
                "alpha_range": (-0.05, 0.05),
                "t_range": (-shift, shift),
            },
        )
    return events


def goalkeeper_env_cfg(play=False):
    robot = get_k1_robot_cfg()
    robot.spec_fn = goalkeeper_robot_spec
    ball = get_ball_cfg()
    ball.spec_fn = ball_spec
    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            num_envs=1 if play else 10_240,
            extent=12.0,
            entities={
                "robot": robot,
                "ball": ball,
                "goal": EntityCfg(spec_fn=goal_spec),
            },
        ),
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="Trunk",
            distance=6.0,
            elevation=-15.0,
            azimuth=90.0,
        ),
        sim=SimulationCfg(
            nconmax=80,
            njmax=192,
            contact_sensor_maxmatch=64,
            mujoco=MujocoCfg(
                timestep=0.005,
                solver="cg",
                iterations=6,
                ls_iterations=20,
                cone="elliptic",
                ccd_iterations=60,
            ),
        ),
        decimation=4,
        episode_length_s=8.0,
        commands={"kick": KickCommandCfg(play=play)},
        events=_randomization(),
        actions={
            "joint_pos": GoalkeeperArmActionCfg(
                entity_name="robot",
                actuator_names=(r"(?!Head_).*",),
                scale={
                    name: scale
                    for name, scale in K1_ACTION_SCALE.items()
                    if not name.startswith("Head_")
                },
                use_default_offset=True,
                intermittent=True,
            )
        },
    )
    cfg.events["reset_shot"] = EventTermCfg(func=mdp.reset_shot, mode="reset")
    if not play:
        cfg.events["change_kick"] = EventTermCfg(
            func=change_request, mode="interval", interval_range_s=(0.5, 2.0)
        )
    cfg.events["opponent_kick"] = EventTermCfg(
        func=mdp.opponent_kick,
        mode="interval",
        interval_range_s=(0.5, 2.0),
    )
    cfg.events["push_robot"] = EventTermCfg(
        func=DurationCoupledPush,
        mode="step",
        params={
            "max_linear_impulse": 25.0,
            "object_mass": 20.0,
            "object_speed": 1.0,
            "angular_impulse_range": (-0.25, 0.25),
            "duration_s": (0.2, 2.0),
            "cooldown_s": (2.0, 10.0),
            "asset_cfg": SceneEntityCfg("robot", body_names=("Trunk",)),
        },
    )
    cfg.scene.sensors = (
        ContactSensorCfg(
            name="feet_ground_contact",
            primary=ContactMatch(
                mode="subtree",
                pattern=r"^(left_foot_link|right_foot_link)$",
                entity="robot",
            ),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
            track_air_time=True,
        ),
        ContactSensorCfg(
            name="self_collision",
            primary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
            fields=("found",),
            reduce="none",
            num_slots=1,
        ),
        ContactSensorCfg(
            name="ball_robot_contact",
            primary=ContactMatch(mode="body", pattern="ball", entity="ball"),
            secondary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
            fields=("force",),
            reduce="netforce",
            num_slots=1,
            history_length=cfg.decimation,
        ),
        *(
            ContactSensorCfg(
                name=name,
                primary=ContactMatch(mode="body", pattern="ball", entity="ball"),
                secondary=ContactMatch(
                    mode="body", pattern=pattern, entity="robot", exclude=exclude
                ),
                fields=("force",),
                reduce="netforce",
                num_slots=1,
                history_length=cfg.decimation,
            )
            for name, pattern, exclude in (
                ("ball_foot_contact", "^(left_foot_link|right_foot_link)$", ()),
                ("ball_nonfoot_contact", ".*", ("left_foot_link", "right_foot_link")),
            )
        ),
        ContactSensorCfg(
            name="robot_goal_contact",
            primary=ContactMatch(mode="body", pattern=".*", entity="robot"),
            secondary=ContactMatch(mode="body", pattern="goal_frame", entity="goal"),
            fields=("force",),
            reduce="netforce",
            num_slots=1,
            history_length=cfg.decimation,
        ),
    )
    actor = ObservationGroupCfg(
        history_length=3,
        concatenate_terms=True,
        enable_corruption=not play,
        terms={
            "base_ang_vel": ObservationTermCfg(
                func=common.builtin_sensor,
                params={"sensor_name": "robot/imu_ang_vel"},
                noise=UniformNoiseCfg(n_min=-0.2, n_max=0.2),
            ),
            "projected_gravity": ObservationTermCfg(
                func=common.projected_gravity,
                noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05),
            ),
            "joint_pos": ObservationTermCfg(
                func=common.joint_pos_rel,
                params={
                    "biased": True,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
                },
                noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01),
            ),
            "joint_vel": ObservationTermCfg(
                func=common.joint_vel_rel, noise=UniformNoiseCfg(n_min=-1.5, n_max=1.5)
            ),
            "actions": ObservationTermCfg(func=common.last_action),
            "ball": ObservationTermCfg(
                func=mdp.ball_observation, params={"noisy": not play}
            ),
            "kick": ObservationTermCfg(func=kick_observation),
        },
    )
    cfg.observations["actor"] = actor
    actor.terms["goal_pose"] = ObservationTermCfg(
        func=mdp.goal_pose,
        noise=UniformNoiseCfg(n_min=-0.03, n_max=0.03),
    )
    critic = dict(actor.terms)
    critic["ball"] = ObservationTermCfg(func=mdp.ball_observation)
    critic["joint_pos"] = ObservationTermCfg(func=common.joint_pos_rel)
    cfg.observations["critic"] = ObservationGroupCfg(
        terms=critic, concatenate_terms=True, enable_corruption=False
    )
    cfg.rewards = {
        "alive": RewardTermCfg(func=mdp.alive, weight=2.0),
        "positioning": RewardTermCfg(func=positioning, weight=1.0),
        "first_contact": RewardTermCfg(
            func=mdp.tracked,
            weight=0.5,
            params={"field": "contact_bonus", "event": True},
        ),
        "clearance": RewardTermCfg(
            func=mdp.tracked,
            weight=3.0,
            params={"field": "clearance_bonus", "event": True},
        ),
        "conceded": RewardTermCfg(
            func=mdp.tracked, weight=-12.0, params={"field": "conceded"}
        ),
        "termination": RewardTermCfg(func=common.is_terminated, weight=-50.0),
        "outside": RewardTermCfg(func=mdp.outside, weight=-0.2),
        "commanded_kick": RewardTermCfg(func=kick_reward, weight=3.0),
        "goal_contact": RewardTermCfg(func=mdp.goal_contact, weight=-0.002),
        "upright": RewardTermCfg(func=mdp.upright, weight=0.05),
        "posture": RewardTermCfg(func=mdp.posture, weight=-0.15),
        "action_rate": RewardTermCfg(
            func=scheduled_penalty, weight=-0.015, params={"penalty": mdp.motion}
        ),
        "joint_acc": RewardTermCfg(
            func=scheduled_penalty,
            weight=-1e-7,
            params={"penalty": common.joint_acc_l2},
        ),
        "effort": RewardTermCfg(func=common.joint_torques_l2, weight=-0.0001),
        "energy": RewardTermCfg(func=mdp.energy, weight=-0.0005),
        "tiredness": RewardTermCfg(
            func=scheduled_penalty, weight=-0.0001, params={"penalty": mdp.tiredness}
        ),
        "joint_limits": RewardTermCfg(func=common.joint_pos_limits, weight=-1.0),
        "foot_slip": RewardTermCfg(
            func=mdp.foot_slip,
            weight=-0.2,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", site_names=("left_foot", "right_foot")
                )
            },
        ),
        "approach": RewardTermCfg(func=Approach, weight=2.0),
        "directed_strike": RewardTermCfg(
            func=DirectedStrike,
            weight=2.0,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", site_names=("left_foot", "right_foot")
                )
            },
        ),
        "self_collision": RewardTermCfg(
            func=self_collision_cost,
            weight=-1.0,
            params={"sensor_name": "self_collision"},
        ),
    }
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=common.time_out, time_out=True),
        "goalkeeper_failure": TerminationTermCfg(func=mdp.failure),
        "excessive_velocity": TerminationTermCfg(
            func=excessive_velocity,
            params={"max_base_speed": 10, "max_joint_speed": 60},
        ),
    }
    cfg.metrics = {
        name: MetricsTermCfg(func=mdp.tracked, params={"field": field}, reduce="max")
        for name, field in (
            ("contact", "touched"),
            ("clearance", "paid"),
            ("conceded", "conceded"),
        )
    }
    return cfg
