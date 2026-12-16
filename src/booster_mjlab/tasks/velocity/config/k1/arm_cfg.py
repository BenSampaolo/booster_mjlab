"""Serial flat velocity variants with externally driven arms."""

from dataclasses import fields

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from booster_mjlab.tasks.velocity.mdp.arm_control import (
    LEG_JOINTS,
    ArmAwarePosturePenalty,
    ArmControlActionCfg,
    arm_aware_action_rate,
    arm_aware_standing_pose,
    arm_override,
)

from .env_cfgs import booster_k1_flat_env_cfg


def booster_k1_arm_control_env_cfg(
    *, intermittent: bool, play: bool = False
) -> ManagerBasedRlEnvCfg:
    cfg = booster_k1_flat_env_cfg(play=play)
    original = cfg.actions["joint_pos"]
    action = ArmControlActionCfg(
        **{f.name: getattr(original, f.name) for f in fields(original)},
        intermittent=intermittent,
        curriculum_steps=60_000,
        single_takeover_probability=0.2 if intermittent else None,
    )
    cfg.actions["joint_pos"] = action
    if not intermittent:
        action.actuator_names = LEG_JOINTS
        action.scale = {
            name: scale
            for name, scale in action.scale.items()
            if "Shoulder" not in name and "Elbow" not in name
        }
        cfg.rewards["upper_body_posture"].weight = 0.0
        cfg.rewards["standing_pose"].params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=LEG_JOINTS
        )
    else:
        actor = cfg.observations["actor"]
        critic = cfg.observations["critic"]
        # Keep the critic's policy prefix identical to one actor frame for symmetry.
        critic_terms = list(critic.terms.items())
        critic_terms.insert(
            len(actor.terms), ("arm_override", ObservationTermCfg(func=arm_override))
        )
        critic.terms = dict(critic_terms)
        actor.terms["arm_override"] = ObservationTermCfg(func=arm_override)
        cfg.rewards["upper_body_posture"].func = ArmAwarePosturePenalty
        cfg.rewards["standing_pose"].func = arm_aware_standing_pose
        cfg.rewards["standing_pose"].params["leg_asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=LEG_JOINTS
        )
        cfg.rewards["action_rate_l2"].func = arm_aware_action_rate
    return cfg
