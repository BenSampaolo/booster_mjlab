"""A spherical, thin-shell soccer ball for the interception task."""

import mujoco
from mjlab.entity import EntityCfg

BALL_RADIUS = 0.1025
BALL_MASS = 0.37
BALL_INERTIA_RATIO = 2.0 / 3.0


def _get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="ball")
    body.add_freejoint(name="ball_joint")
    body.add_geom(
        name="ball_collision",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=(BALL_RADIUS, 0.0, 0.0),
        mass=BALL_MASS,
        typeinertia=mujoco.mjtGeomInertia.mjINERTIA_SHELL,
        condim=6,
        # Override the floor's contact parameters, including rolling friction.
        priority=1,
        # Light, uncalibrated rolling resistance keeps slow passes moving.
        friction=(0.6, 0.002, 0.00005),
        solref=(0.02, 1.0),
        rgba=(0.95, 0.95, 0.95, 1.0),
    )
    return spec


def get_ball_cfg() -> EntityCfg:
    return EntityCfg(
        spec_fn=_get_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(4.0, 0.0, BALL_RADIUS + 0.001)),
    )
