"""Experimental output-shaft torque fits for the K1 velocity tasks."""

from dataclasses import fields

from booster_mjlab.robots.booster_k1.actuators import MotorPositionActuatorCfg
from booster_mjlab.robots.booster_k1.k1_constants import (
    ACTUATOR_E4310,
    ACTUATOR_E4315,
    ACTUATOR_E6408,
    ACTUATOR_E6416,
    ACTUATOR_K1_ANKLE,
)
from booster_mjlab.robots.booster_k1.k1_parallel_constants import (
    ACTUATOR_K1_ANKLE_DRIVE,
)
from booster_mjlab.robots.booster_k1.torque_speed import (
    BoosterPositionActuatorCfg,
    TorqueSpeedCurve,
)

# User-supplied EC-A4310-P2-36, EC-A4315-P2-36, EC-A6408-P2-30.25H,
# and EC-A6416-P2-25 fits. Speeds are gearbox-output RPM; torques are Nm.
E4310 = TorqueSpeedCurve(
    86.19493768,
    (
        36.9,
        -55.65943609,
        222.6377444,
        -519.4880702,
        136.6267481,
        1791.189323,
        -3764.547644,
        3449.392868,
        -1661.506337,
        364.9548036,
    ),
)
E4315 = TorqueSpeedCurve(
    116.2819680,
    (
        54.0,
        -55.36883483,
        221.4753393,
        -683.9599339,
        905.1569145,
        209.5206846,
        -1960.285540,
        2259.971821,
        -1124.305378,
        174.4949268,
    ),
)
E6408 = TorqueSpeedCurve(
    125.7741806,
    (
        69.1,
        -126.5146236,
        506.0584945,
        -1180.803154,
        805.6254197,
        1793.445291,
        -4264.168177,
        3735.820900,
        -1543.265598,
        205.3014474,
    ),
)
E6416 = TorqueSpeedCurve(
    120.8028756,
    (
        56.1,
        -36.31536318,
        145.2614527,
        -793.5662150,
        2554.217799,
        -4600.020513,
        4885.171643,
        -3067.836759,
        1059.216720,
        -201.5287653,
    ),
)

_CURVES = {
    ACTUATOR_E4310: E4310,
    ACTUATOR_E4315: E4315,
    ACTUATOR_E6408: E6408,
    ACTUATOR_E6416: E6416,
    ACTUATOR_K1_ANKLE: E4310,
    ACTUATOR_K1_ANKLE_DRIVE: E4310,
}


def polynomial_actuator_cfg(
    actuator: MotorPositionActuatorCfg,
) -> BoosterPositionActuatorCfg:
    curve = _CURVES.get(actuator.motor)
    params = {f.name: getattr(actuator, f.name) for f in fields(actuator)}
    if curve is not None:
        # Change the physical cap without rebuilding the existing policy action scales.
        params["effort_limit"] = curve.coefficients[0]
    return BoosterPositionActuatorCfg(**params, torque_speed_curve=curve)
