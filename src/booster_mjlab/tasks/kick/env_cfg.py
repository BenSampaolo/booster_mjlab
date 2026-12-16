"""One-attempt, stationary-ball kicking with external arm takeover."""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import generated_commands
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp as velocity_mdp

from booster_mjlab.mdp.terminations import stochastic_bad_orientation
from booster_mjlab.robots import get_k1_robot_cfg

from booster_mjlab.tasks.velocity.config.k1.arm_cfg import (
    booster_k1_arm_control_env_cfg,
)

from booster_mjlab.tasks.velocity.mdp.gait import gait_frequency, gait_phase

from .ball import get_kick_ball_cfg
from .mdp.actions import KickGaitFrequencyActionCfg
from .mdp.command import KickCommandCfg, forbidden_contact
from .mdp.events import randomize_ball_mass
from .mdp.metrics import make_kick_metrics_cfg
from .mdp.observations import ball_state, kick_tracker
from .mdp.rewards import make_kick_reward_cfg
from .mdp.terminations import (
    SpawnSelfCollision,
    delayed_illegal_contact,
    ignore_rejected_spawn,
    kick_episode_done,
    stochastic_low_height,
)

FOOT_BODIES = ("left_foot_link", "right_foot_link")
LEG_BODIES = tuple(
    f"{side}_{part}"
    for side in ("Left", "Right")
    for part in ("Hip_Pitch", "Hip_Roll", "Hip_Yaw", "Shank", "Ankle_Cross")
)


def kick_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    # Play retains training failures and episode timing so kick evaluation is honest.
    cfg = booster_k1_arm_control_env_cfg(intermittent=True, play=False)
    # Keep kicking's existing physics and hazards independent of walking recovery.
    cfg.sim.mujoco.solver = "newton"
    cfg.sim.mujoco.iterations = 10
    cfg.events["push_robot"].params["cooldown_s"] = (2.0, 10.0)
    cfg.curriculum["soft_landing_weight"].func = velocity_mdp.reward_curriculum
    cfg.curriculum["soft_landing_weight"].params["stages"] = [
        {"step": 0, "weight": -0.001},
        {"step": 1000 * 24, "weight": -0.001},
        {"step": 7000 * 24, "weight": -0.005},
    ]
    cfg.scene.sensors = tuple(
        sensor for sensor in cfg.scene.sensors if sensor.name != "base_height_scan"
    )
    cfg.scene.entities["robot"].spec_fn = get_k1_robot_cfg().spec_fn
    cfg.observations["actor"].history_length = 10
    cfg.actions["joint_pos"].curriculum_steps = 240_000
    cfg.actions["joint_pos"].single_takeover_probability = None
    cfg.episode_length_s = 10.0
    cfg.sim.nconmax = 80
    cfg.sim.njmax = 1500
    cfg.scene.entities["ball"] = get_kick_ball_cfg()
    cfg.commands = {"kick": KickCommandCfg(debug_vis=play)}
    cfg.actions["gait_frequency"] = KickGaitFrequencyActionCfg(
        entity_name="robot", command_name="kick",
    )
    cfg.curriculum.pop("command_vel")
    cfg.curriculum.pop("low_height_weight")
    cfg.events["reset_base"].params["velocity_range"] = {}
    cfg.events["ball_mass"] = EventTermCfg(func=randomize_ball_mass, mode="startup")

    actor = cfg.observations["actor"]
    critic = cfg.observations["critic"]
    actor.enable_corruption = not play
    for group in (actor, critic):
        # Preserve the kick checkpoint layout: gait terms precede arm_override.
        terms = list(group.terms.items())
        index = list(group.terms).index("arm_override")
        terms[index:index] = [
            ("gait_phase", ObservationTermCfg(func=gait_phase)),
            ("gait_frequency", ObservationTermCfg(func=gait_frequency)),
        ]
        group.terms = dict(terms)
        group.terms["command"] = ObservationTermCfg(
            func=generated_commands, params={"command_name": "kick"}
        )
    actor.terms["ball"] = ObservationTermCfg(
        func=ball_state, params={"noisy": not play}
    )
    # Symmetry requires the critic's uncorrupted actor prefix before privileged data.
    original_critic = critic.terms
    critic.terms = {
        name: original_critic[name] for name in actor.terms if name != "ball"
    }
    critic.terms["ball"] = ObservationTermCfg(func=ball_state, params={"noisy": False})
    critic.terms.update(
        {
            name: term
            for name, term in original_critic.items()
            if name not in actor.terms
        }
    )
    critic.terms["kick_tracker"] = ObservationTermCfg(func=kick_tracker)

    ball_match = ContactMatch(mode="body", entity="ball", pattern="ball")
    contacts = (
        ("foot_ball_contact", "|".join(FOOT_BODIES), ()),
        ("leg_ball_contact", "|".join(LEG_BODIES), ()),
        ("forbidden_ball_contact", ".*", FOOT_BODIES + LEG_BODIES),
    )
    cfg.scene.sensors += tuple(
        ContactSensorCfg(
            name=name,
            primary=ContactMatch(
                mode="body", entity="robot", pattern=pattern, exclude=exclude
            ),
            secondary=ball_match,
            fields=("force",),
            reduce="netforce",
            num_slots=1,
            history_length=cfg.decimation,
        )
        for name, pattern, exclude in contacts
    )
    cfg.rewards = make_kick_reward_cfg()
    cfg.metrics = make_kick_metrics_cfg()
    original = cfg.terminations
    cfg.terminations = {
        "kick_episode_done": TerminationTermCfg(func=kick_episode_done, time_out=True),
        "time_out": original["time_out"],
        "spawn_self_collision": TerminationTermCfg(
            func=SpawnSelfCollision,
            time_out=True,
            params={"sensor_name": "self_collision", "max_retries": 10},
        ),
        "fell_over": TerminationTermCfg(
            func=stochastic_bad_orientation,
            params={"limit_angle": math.radians(70.0), "probability": 0.02},
        ),
        "illegal_contact": TerminationTermCfg(
            func=delayed_illegal_contact,
            params={
                "sensor_name": "non_foot_ground_contact",
                "probability": 0.9,
                "until_step": 3000 * 24,
            },
        ),
        "excessive_velocity": original["excessive_velocity"],
        "low_height": TerminationTermCfg(
            func=stochastic_low_height,
            params={"min_height": 0.35, "probability": 0.05},
        ),
        "out_of_terrain_bounds": original["out_of_terrain_bounds"],
        "forbidden_ball_contact": TerminationTermCfg(func=forbidden_contact),
    }
    for term in cfg.terminations.values():
        if not term.time_out:
            term.params = {"condition": term.func, **term.params}
            term.func = ignore_rejected_spawn
    return cfg
