"""Surface resistance for kick training."""

import mujoco
from mjlab.entity import EntityCfg

from booster_mjlab.environment.ball.sphere import get_ball_cfg

# Native MuJoCo CPU sweep: approximately 0.30 m/s² at 0.5–5 m/s in pure roll.
# This is a provisional turf model, not a measured real-surface calibration.
ROLLING_FRICTION = 0.00522


def _get_spec() -> mujoco.MjSpec:
    spec = get_ball_cfg().spec_fn()
    geom = spec.geom("ball_collision")
    geom.friction = (*geom.friction[:2], ROLLING_FRICTION)
    return spec


def get_kick_ball_cfg() -> EntityCfg:
    cfg = get_ball_cfg()
    cfg.spec_fn = _get_spec
    return cfg
