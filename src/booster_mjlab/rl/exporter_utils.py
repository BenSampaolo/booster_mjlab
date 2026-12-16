"""ONNX metadata helpers for passive joints and Python-PD actuators."""

from __future__ import annotations

import onnx
import torch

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

    Excluded joints are held at their default pose by their PD controller and are
    not actuated by the policy, so the deployment side needs to know them to keep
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
    """Build joint metadata in the position action's target order.

    Builtin gains use global control indices; Python PD gains come from the
    actuator itself. Environment zero supplies the canonical export values.
    """
    robot: Entity = env.scene["robot"]
    action = env.action_manager.get_term("joint_pos")
    if not isinstance(action, JointPositionAction) or action.cfg.entity_name != "robot":
        raise ValueError("ONNX joint metadata requires a robot JointPositionAction")
    md = _mjlab_get_base_metadata(env, run_path)
    gains: dict[str, tuple[float, float]] = {}
    for act in robot.actuators:
        if isinstance(act, IdealPdActuator):
            kp = act.stiffness[0].cpu().tolist()
            kd = act.damping[0].cpu().tolist()
        else:
            ctrl_ids = act.global_ctrl_ids.cpu().numpy()
            kp = env.sim.mj_model.actuator_gainprm[ctrl_ids, 0].tolist()
            kd = (-env.sim.mj_model.actuator_biasprm[ctrl_ids, 2]).tolist()
        for name, p, d in zip(act.target_names, kp, kd, strict=True):
            if name in gains:
                raise ValueError(f"Multiple actuators target joint {name!r}")
            gains[name] = (p, d)

    names = list(action.target_names)
    missing = [name for name in names if name not in gains]
    if missing:
        raise ValueError(f"No actuator gains for action joints: {missing}")
    md["joint_names"] = names
    md["joint_stiffness"] = [gains[name][0] for name in names]
    md["joint_damping"] = [gains[name][1] for name in names]
    md["default_joint_pos"] = (
        robot.data.default_joint_pos[0, action.target_ids].cpu().tolist()
    )
    md["action_scale"] = (
        action.scale[0].cpu().tolist()
        if isinstance(action.scale, torch.Tensor)
        else [action.scale] * len(names)
    )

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
    return md
