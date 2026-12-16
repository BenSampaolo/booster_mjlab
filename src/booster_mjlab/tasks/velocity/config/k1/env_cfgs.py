"""Booster K1 velocity tracking environment configurations."""

from dataclasses import fields, replace
from functools import partial

import mujoco

from booster_mjlab.robots.booster_k1.sensors import (
    FootClearanceSensorCfg,
    FootSoleGridPatternCfg,
)

from booster_mjlab.robots import K1_ACTION_SCALE, get_k1_robot_cfg
from booster_mjlab.robots.booster_k1.torque_speed import (
    BoosterEntityCfg,
    initialize_torque_speed_limits,
)

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    GridPatternCfg,
    TerrainHeightSensorCfg,
    ObjRef,
)
from mjlab.tasks.velocity import mdp

from booster_mjlab.tasks.velocity.config.k1.torque_curves import polynomial_actuator_cfg
from booster_mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg


def box_head_spec(spec_fn):
    spec = spec_fn()
    head = spec.geom("head_2_collision")
    # Same mesh-local bounding box as the goalkeeper (metres, half extents).
    head.type = mujoco.mjtGeom.mjGEOM_BOX
    head.meshname = ""
    head.pos = (0.00021, -0.00010, 0.06213)
    head.size = (0.06230, 0.07834, 0.08894)
    return spec


def booster_k1_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create Booster K1 rough terrain velocity tracking configuration."""
    cfg = make_velocity_env_cfg()

    robot_cfg = get_k1_robot_cfg()
    robot_cfg.spec_fn = partial(box_head_spec, robot_cfg.spec_fn)
    assert robot_cfg.articulation is not None
    robot_cfg.articulation = replace(
        robot_cfg.articulation,
        actuators=tuple(
            polynomial_actuator_cfg(actuator)
            for actuator in robot_cfg.articulation.actuators
        ),
    )
    cfg.scene.entities = {
        "robot": BoosterEntityCfg(
            **{f.name: getattr(robot_cfg, f.name) for f in fields(robot_cfg)}
        )
    }
    cfg.events["initialize_torque_speed_limits"] = EventTermCfg(
        mode="startup", func=initialize_torque_speed_limits
    )

    site_names = ("left_foot", "right_foot")
    sole_site_names = ("left_foot_sole", "right_foot_sole")
    geom_names = ("left_foot_collision", "right_foot_collision")
    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="subtree",
            pattern=r"^(left_foot_link|right_foot_link)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )
    nonfoot_ground_cfg = ContactSensorCfg(
        name="non_foot_ground_contact",
        primary=ContactMatch(
            mode="body",
            entity="robot",
            pattern=r".*",
            # Exclude the bodies that are allowed to touch the ground or handled separately.
            exclude=("left_foot_link", "right_foot_link"),
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    )
    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )

    foot_height_scan = FootClearanceSensorCfg(
        name="foot_height_scan",
        frame=tuple(
            ObjRef(type="site", name=s, entity="robot") for s in sole_site_names
        ),
        # Sample the inner sole contact area without spilling past the foot.
        pattern=FootSoleGridPatternCfg(),
        ray_alignment="yaw",
        max_distance=1.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),
        debug_vis=True,
        viz=FootClearanceSensorCfg.VizCfg(
            show_rays=True,
            hit_color=(1.0, 0.0, 1.0, 0.8),
            hit_sphere_color=(1.0, 0.0, 1.0, 1.0),
        ),
    )
    cfg.scene.sensors = (
        feet_ground_cfg,
        nonfoot_ground_cfg,
        self_collision_cfg,
        foot_height_scan,
        TerrainHeightSensorCfg(
            name="base_height_scan",
            frame=ObjRef(type="body", name="Trunk", entity="robot"),
            pattern=GridPatternCfg(size=(0.0, 0.0)),
            ray_alignment="yaw",
            max_distance=2.0,
            exclude_parent_body=True,
            include_geom_groups=(0,),
        ),
    )

    if (
        cfg.scene.terrain is not None
        and cfg.scene.terrain.terrain_generator is not None
    ):
        cfg.scene.terrain.terrain_generator.curriculum = True

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = {
        name: scale
        for name, scale in K1_ACTION_SCALE.items()
        if not name.startswith("Head_")
    }

    cfg.viewer.body_name = "Trunk"

    assert cfg.commands is not None
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, mdp.UniformVelocityCommandCfg)
    twist_cmd.rel_standing_envs = 0.2
    twist_cmd.viz.z_offset = 1.15

    cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
    cfg.events["trunk_inertia"].params["asset_cfg"].body_names = ("Trunk",)
    cfg.events["push_robot"].params["asset_cfg"].body_names = ("Trunk",)
    # Every body but the trunk. Name resolution is a fullmatch, so the lookahead excludes exactly "Trunk".
    cfg.events["limb_inertia"].params["asset_cfg"].body_names = (r"(?!Trunk$).*",)

    cfg.rewards["upright"].params["asset_cfg"].body_names = ("Trunk",)
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("Trunk",)

    for reward_name in [
        "foot_clearance",
        "foot_slip",
    ]:
        cfg.rewards[reward_name].params["asset_cfg"].site_names = site_names

    for metric_cfg in cfg.metrics.values():
        if "asset_cfg" in metric_cfg.params:
            metric_cfg.params["asset_cfg"].site_names = site_names

    assert cfg.curriculum is not None
    assert "command_vel" in cfg.curriculum

    # Apply play mode overrides.
    if play:
        # Keep full command limits through resets and viewer progress changes.
        final_stage = cfg.curriculum.pop("command_vel").params["velocity_stages"][-1]
        for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
            setattr(twist_cmd.ranges, axis, final_stage[axis])

        # Effectively infinite episode length.
        cfg.episode_length_s = int(1e9)

        cfg.observations["actor"].enable_corruption = False
        # cfg.events.pop("push_robot", None)
        cfg.terminations.pop("illegal_contact", None)

        if cfg.scene.terrain is not None:
            if cfg.scene.terrain.terrain_generator is not None:
                cfg.scene.terrain.terrain_generator.curriculum = False
                cfg.scene.terrain.terrain_generator.num_cols = 5
                cfg.scene.terrain.terrain_generator.num_rows = 5
                cfg.scene.terrain.terrain_generator.border_width = 10.0

    return cfg


def booster_k1_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create Booster K1 flat terrain velocity tracking configuration."""
    cfg = booster_k1_rough_env_cfg(play=play)

    cfg.sim.njmax = 192
    cfg.sim.mujoco.ccd_iterations = 60
    cfg.sim.contact_sensor_maxmatch = 64
    cfg.sim.nconmax = 50

    # Switch to flat terrain.
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None

    # Disable terrain curriculum on flat terrain.
    assert cfg.curriculum is not None
    cfg.curriculum.pop("terrain_levels", None)

    return cfg
