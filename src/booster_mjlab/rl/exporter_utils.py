"""ONNX metadata helpers for passive joints and Python-PD actuators."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import onnx

from mjlab.actuator.pd_actuator import IdealPdActuator
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionAction
from mjlab.rl.exporter_utils import (
    attach_metadata_to_onnx as _mjlab_attach_metadata_to_onnx,
)
from mjlab.rl.exporter_utils import (
    get_base_metadata as _mjlab_get_base_metadata,
)
from mjlab.rl.exporter_utils import list_to_csv_str

# mjlab writes 3 decimals, which rounds gains and action scales the deployment reads back.
METADATA_DECIMALS = 8

if TYPE_CHECKING:
    from booster_mjlab.tasks.velocity.mdp.gait import GaitFrequencyActionCfg

__all__ = (
    "attach_base_metadata",
    "attach_metadata_to_onnx",
    "attach_exclusion_metadata",
    "get_base_metadata",
)


def attach_metadata_to_onnx(
    onnx_path: str, metadata: dict[str, list | str | float]
) -> None:
    """Attach metadata, replacing properties that already use the same key."""
    model = onnx.load(onnx_path)
    replaced_keys = metadata.keys()
    for index in range(len(model.metadata_props) - 1, -1, -1):
        if model.metadata_props[index].key in replaced_keys:
            del model.metadata_props[index]
    onnx.save(model, onnx_path)
    _mjlab_attach_metadata_to_onnx(
        onnx_path,
        {
            key: list_to_csv_str(value, decimals=METADATA_DECIMALS)
            if isinstance(value, list)
            else value
            for key, value in metadata.items()
        },
    )


def attach_base_metadata(env: ManagerBasedRlEnv, onnx_path: str) -> None:
    """Replace mjlab's base metadata while preserving the exported run path."""
    model = onnx.load(onnx_path)
    run_path = next(
        (entry.value for entry in model.metadata_props if entry.key == "run_path"),
        "local",
    )
    attach_metadata_to_onnx(onnx_path, get_base_metadata(env, run_path))


def attach_exclusion_metadata(env: ManagerBasedRlEnv, onnx_path: str) -> None:
    """Append joint/EE exclusion metadata to an exported ONNX, if the env has any.

    Excluded joints are controlled independently of the policy, so the
    deployment side needs to know them to keep
    the exported action dim and the joint mapping consistent. Reads the generic
    ``_excluded_joint_names`` / ``_excluded_ee_names`` env attributes. No-op when the env
    declares no exclusions, so it is safe to call from any runner's ``save``.
    """
    joints = list(getattr(env, "_excluded_joint_names", None) or [])
    ee = list(getattr(env, "_excluded_ee_names", None) or [])
    if not (joints or ee):
        return
    extra: dict[str, list | str | float] = {}
    if joints:
        extra["excluded_joint_names"] = joints
    if ee:
        extra["excluded_ee_names"] = ee
    attach_metadata_to_onnx(str(onnx_path), extra)


def get_base_metadata(
    env: ManagerBasedRlEnv, run_path: str
) -> dict[str, list | str | float]:
    """Build ONNX metadata, fixing PD gains for python-PD-backed actuators."""
    from booster_mjlab.tasks.velocity.mdp.arm_control import (
        ARM_ACCELERATION_LIMIT,
        ARM_CURRICULUM_STEPS,
        ARM_FINAL_SPEED_RANGE,
        ARM_MAX_REVERSALS,
        ARM_REVERSAL_INTERVAL,
        ArmControlAction,
    )
    from booster_mjlab.tasks.velocity.mdp.arm_motion_library import ARM_SPEED_RANGE

    robot: Entity = env.scene["robot"]
    md = _mjlab_get_base_metadata(env, run_path)
    joint_action = cast(JointPositionAction, env.action_manager.get_term("joint_pos"))
    _remove_passive_joints_from_metadata(robot, md, joint_action.target_names)

    if isinstance(joint_action, ArmControlAction):
        # Observed arms remain in proprioception even when absent from policy outputs.
        actor_group = env.cfg.observations["actor"]
        actor_group = getattr(actor_group, "source", None) or actor_group
        observed = actor_group.terms["joint_pos"].params["asset_cfg"]
        ids, names = robot.find_joints(
            observed.joint_names, preserve_order=observed.preserve_order
        )
        md.update(
            observation_joint_names=names,
            observation_default_joint_pos=robot.data.default_joint_pos[0, ids]
            .cpu()
            .tolist(),
            observation_default_joint_vel=robot.data.default_joint_vel[0, ids]
            .cpu()
            .tolist(),
            arm_joint_names=joint_action.arm_names,
            arm_target_speed_range=list(joint_action.speed_range),
            arm_initial_target_speed_range=list(ARM_SPEED_RANGE),
            arm_final_target_speed_range=list(ARM_FINAL_SPEED_RANGE),
            arm_motion_curriculum_steps=ARM_CURRICULUM_STEPS,
            arm_target_acceleration_limit=ARM_ACCELERATION_LIMIT,
            arm_reversal_interval_range=list(ARM_REVERSAL_INTERVAL),
            arm_max_reversals=ARM_MAX_REVERSALS,
            arm_control_mode="intermittent"
            if joint_action.cfg.intermittent
            else "external",
        )
        if joint_action.cfg.intermittent:
            md.update(
                arm_override_observation="arm_override",
                arm_override_semantics="0=policy;1=external_including_handover",
                arm_handover_mode="policy_snapshot_via_default_pose",
            )

    gait_cfg = cast(
        "GaitFrequencyActionCfg | None", env.cfg.actions.get("gait_frequency")
    )
    if gait_cfg is not None:
        low, high = gait_cfg.frequency_range
        # Joint metadata stays motor-only; identify the extra non-motor output separately.
        md.update(
            action_names=list(env.action_manager.active_terms),
            action_dims=env.action_manager.action_term_dim,
            gait_frequency_range=[low, high],
            gait_initial_frequency=gait_cfg.initial_frequency,
            gait_frequency_action_clip=[
                low - gait_cfg.base_frequency,
                high - gait_cfg.base_frequency,
            ],
            gait_frequency_action_scale=1.0,
            gait_frequency_action_offset=gait_cfg.base_frequency,
            policy_step_dt=env.step_dt,
        )

    if not any(isinstance(a, IdealPdActuator) for a in robot.actuators):
        return md

    overrides: dict[str, tuple[float, float]] = {}
    for act in robot.actuators:
        if not isinstance(act, IdealPdActuator):
            continue
        # stiffness/damping have shape (num_envs, num_joints); env 0 is canonical.
        kp = act.stiffness[0].cpu().tolist()
        kd = act.damping[0].cpu().tolist()
        for name, p, d in zip(act.target_names, kp, kd):
            overrides[name] = (p, d)

    new_kp: list[float] = []
    new_kd: list[float] = []
    for jname, kp_default, kd_default in zip(
        md["joint_names"], md["joint_stiffness"], md["joint_damping"]
    ):
        if jname in overrides:
            p, d = overrides[jname]
            new_kp.append(p)
            new_kd.append(d)
        else:
            new_kp.append(kp_default)
            new_kd.append(kd_default)
    md["joint_stiffness"] = new_kp
    md["joint_damping"] = new_kd
    return md


def _remove_passive_joints_from_metadata(
    robot: Entity, md: dict, policy_joint_names: list[str]
) -> None:
    """Align motor metadata with the policy's controlled joints and action order."""
    actuated_names = {
        name for actuator in robot.actuators for name in actuator.target_names
    }
    natural_actuated_names = [
        name for name in robot.joint_names if name in actuated_names
    ]
    # Upstream gains omit passive joints but still include independently driven joints.
    gain_ids = [natural_actuated_names.index(name) for name in policy_joint_names]
    for key in ("joint_stiffness", "joint_damping"):
        md[key] = [md[key][index] for index in gain_ids]
    joint_ids = [robot.joint_names.index(name) for name in policy_joint_names]
    md["joint_names"] = list(policy_joint_names)
    md["default_joint_pos"] = robot.data.default_joint_pos[0, joint_ids].cpu().tolist()
    excluded = [
        name for name in natural_actuated_names if name not in policy_joint_names
    ]
    if excluded:
        md["excluded_joint_names"] = excluded

    joint_field_lengths = {
        key: len(md[key])
        for key in (
            "joint_names",
            "joint_stiffness",
            "joint_damping",
            "default_joint_pos",
            "action_scale",
        )
    }
    if len(set(joint_field_lengths.values())) != 1:
        raise ValueError(f"ONNX joint metadata is misaligned: {joint_field_lengths}")
