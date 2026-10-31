"""Serial K1 receive/clear/pass/shoot task, sharing the interception setup."""

import mujoco

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import generated_commands, joint_torques_l2
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from booster_mjlab.robots.booster_k1.k1_constants import K1_XML, get_spec
from booster_mjlab.tasks.ball_interception.ball import BALL_RADIUS
from booster_mjlab.tasks.ball_interception.config.k1.env_cfgs import (
    booster_k1_flat_env_cfg,
)

from .mdp.command import BallControlCommandCfg
from .mdp.metrics import impact_count, outcome_score
from .mdp.observations import impact_history
from .mdp import rewards, terminations


def _robot_spec() -> mujoco.MjSpec:
    spec = get_spec()
    for side in ("Left", "Right"):
        name = f"{side}_Foot_Collision"
        if spec.mesh(name) is None:
            spec.add_mesh(name=name, file=str(K1_XML.parent / "meshes" / f"{name}.STL"))
        spec.geom(f"{side.lower()}_foot_collision").meshname = name
    return spec


def ball_control_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = booster_k1_flat_env_cfg(play=play)
    cfg.scene.entities["robot"].spec_fn = _robot_spec
    cfg.events["reset_pass"].params["radius_range"] = (BALL_RADIUS, BALL_RADIUS)
    cfg.commands = {"ball_control": BallControlCommandCfg(debug_vis=play)}
    for group in ("actor", "critic"):
        cfg.observations[group].terms.update(
            {
                "command": ObservationTermCfg(
                    func=generated_commands, params={"command_name": "ball_control"}
                ),
                "impact_history": ObservationTermCfg(func=impact_history),
            }
        )

    cfg.scene.sensors = tuple(
        sensor for sensor in cfg.scene.sensors if sensor.name != "ball_robot_contact"
    ) + (
        ContactSensorCfg(
            name="foot_ball_contact",
            primary=ContactMatch(
                mode="body", entity="robot", pattern=r"(left|right)_foot_link"
            ),
            secondary=ContactMatch(mode="body", entity="ball", pattern="ball"),
            fields=("force",),
            reduce="netforce",
            num_slots=1,
            history_length=cfg.decimation,
        ),
        ContactSensorCfg(
            name="nonfoot_ball_contact",
            primary=ContactMatch(
                mode="body",
                entity="robot",
                pattern=".*",
                exclude=("left_foot_link", "right_foot_link"),
            ),
            secondary=ContactMatch(mode="body", entity="ball", pattern="ball"),
            fields=("force",),
            reduce="netforce",
            num_slots=1,
            history_length=cfg.decimation,
        ),
    )
    cfg.rewards["ball_proximity"] = RewardTermCfg(func=rewards.proximity, weight=1.0)
    cfg.rewards["ball_control"] = RewardTermCfg(
        func=rewards.receive_control, weight=4.25
    )
    cfg.rewards.update(
        {
            "ball_outcome": RewardTermCfg(func=rewards.outcome, weight=20.0),
            "approach": RewardTermCfg(func=rewards.approach, weight=1.0),
            "kick_recovery": RewardTermCfg(func=rewards.recovery, weight=-0.5),
            "nonfoot_ball_contact": RewardTermCfg(
                func=rewards.nonfoot_contact, weight=-1.0
            ),
            "air_time": RewardTermCfg(func=rewards.air_time, weight=0.1),
            "joint_torques_l2": RewardTermCfg(func=joint_torques_l2, weight=-0.0001),
        }
    )
    cfg.terminations["ball_escaped"].func = terminations.ball_escaped
    cfg.terminations["target_reached"].func = terminations.TargetReached
    # Contact is only an event, not evidence of a successful receive or clearance.
    cfg.metrics.pop("intercepted")
    cfg.metrics["impact_count"] = MetricsTermCfg(func=impact_count, reduce="max")
    cfg.metrics["outcome_score"] = MetricsTermCfg(func=outcome_score, reduce="max")
    return cfg
