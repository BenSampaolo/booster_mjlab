"""Keep the October standup policies on their original robot calibration."""

from dataclasses import replace
from functools import partial

import mujoco
from mjlab.entity import EntityCfg

from booster_mjlab.robots.booster_k1 import k1_constants, k1_parallel_constants


def _get_spec(parallel: bool) -> mujoco.MjSpec:
    source = k1_parallel_constants if parallel else k1_constants
    spec = source.get_spec()
    # These policies were trained before the simplified head/foot collision meshes.
    spec.geom("head_2_collision").meshname = "Head_2"
    spec.geom("left_foot_collision").meshname = "Left_Foot"
    spec.geom("right_foot_collision").meshname = "Right_Foot"
    spec.body("Head_1").add_geom(
        name="head_1_collision",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="Head_1",
        rgba=(0.75294, 0.75294, 0.75294, 1),
        group=3,
    )
    return spec


def get_standup_robot_cfg(parallel: bool = False) -> EntityCfg:
    cfg = (
        k1_parallel_constants.get_k1_parallel_robot_cfg()
        if parallel
        else k1_constants.get_k1_robot_cfg()
    )
    assert cfg.articulation is not None
    actuators = []
    for actuator in cfg.articulation.actuators:
        updates = {}
        if actuator.target_names_expr == (".*_Knee_Pitch",):
            updates["effort_limit"] = 112.0
        elif actuator.target_names_expr == (".*_Hip_Pitch",):
            updates["effort_limit"] = 68.0
        elif actuator.target_names_expr == (".*_Hip_Roll",):
            updates["effort_limit"] = 76.0
        elif actuator.target_names_expr == ("Head_.*",):
            updates.update(stiffness=4.0, damping=0.25)
        actuators.append(
            replace(
                actuator,
                motor=replace(actuator.motor, **updates),
                delay_min_lag=2,
                delay_max_lag=8,
                **updates,
            )
        )
    cfg.articulation = replace(cfg.articulation, actuators=tuple(actuators))
    cfg.spec_fn = partial(_get_spec, parallel=parallel)
    return cfg


def standup_action_scale(cfg: EntityCfg) -> dict[str, float]:
    assert cfg.articulation is not None
    return k1_constants._build_action_scale(cfg.articulation)
