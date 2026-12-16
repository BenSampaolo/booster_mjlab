"""Booster K1 standup configs for the parallel (closed-loop) ankle model."""

from booster_mjlab.robots.booster_k1.k1_parallel_constants import (
    K1_PARALLEL_ACTUATED_JOINTS,
)
from booster_mjlab.tasks.standup.config.k1.env_cfgs import (
    booster_k1_flat_env_cfg,
    booster_k1_rough_env_cfg,
)
from booster_mjlab.tasks.standup.config.robot import (
    get_standup_robot_cfg,
    standup_action_scale,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg


def actuated_joints_cfg(preserve_order: bool = True) -> SceneEntityCfg:
    """Scene entity selecting the 22 actuated joints in canonical order."""
    return SceneEntityCfg(
        "robot",
        joint_names=K1_PARALLEL_ACTUATED_JOINTS,
        preserve_order=preserve_order,
    )


def _restrict_joint_terms(cfg: ManagerBasedRlEnvCfg) -> None:
    """Point every joint-enumerating term at the actuated joints only."""
    for group in cfg.observations.values():
        for name in ("joint_pos", "joint_vel"):
            term = group.terms.get(name)
            if term is not None:
                term.params = {**term.params, "asset_cfg": actuated_joints_cfg()}

    cfg.events["encoder_bias"].params["asset_cfg"] = actuated_joints_cfg()

    cfg.rewards["standing_pose"].params["asset_cfg"] = actuated_joints_cfg()
    cfg.rewards["joint_acceleration"].params["asset_cfg"] = actuated_joints_cfg()
    cfg.rewards["joint_jerk"].params["asset_cfg"] = actuated_joints_cfg()
    cfg.rewards["mechanical_power"].params["asset_cfg"] = actuated_joints_cfg()


def make_parallel_ankle_cfg(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """Convert a serial-ankle K1 standup config to the parallel-ankle model."""
    cfg.scene.entities = {"robot": get_standup_robot_cfg(parallel=True)}

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = standup_action_scale(cfg.scene.entities["robot"])

    _restrict_joint_terms(cfg)

    # Four `connect` equalities add 12 constraint rows per environment. Extra
    # solver iterations measurably do not reduce the residual (it is constraint
    # compliance, not convergence), so only the budget goes up.
    cfg.sim.njmax += 100

    return cfg


def booster_k1_parallel_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Parallel-ankle K1 rough terrain standup configuration."""
    cfg = booster_k1_rough_env_cfg(play=play)
    return make_parallel_ankle_cfg(cfg)


def booster_k1_parallel_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Parallel-ankle K1 flat terrain standup configuration."""
    cfg = booster_k1_flat_env_cfg(play=play)
    return make_parallel_ankle_cfg(cfg)
