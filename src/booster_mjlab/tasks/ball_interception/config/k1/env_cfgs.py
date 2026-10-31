"""Booster K1 flat-ground ball interception configuration."""

from booster_mjlab.robots.booster_k1.sensors import (
    FootClearanceSensorCfg,
    FootSoleGridPatternCfg,
)

from booster_mjlab.robots import K1_ACTION_SCALE, get_k1_robot_cfg

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    ObjRef,
)
from ...ball import get_ball_cfg
from ...ball_interception_env_cfg import make_ball_interception_env_cfg


def booster_k1_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create Booster K1 flat-ground ball interception configuration."""
    cfg = make_ball_interception_env_cfg()

    cfg.scene.entities = {"robot": get_k1_robot_cfg(), "ball": get_ball_cfg()}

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
        ContactSensorCfg(
            name="ball_robot_contact",
            primary=ContactMatch(mode="body", pattern="ball", entity="ball"),
            secondary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
            fields=("found",),
            reduce="none",
            num_slots=1,
        ),
    )
    cfg.sim.mujoco.ccd_iterations = 60
    cfg.sim.contact_sensor_maxmatch = 64

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = K1_ACTION_SCALE

    cfg.viewer.body_name = "Trunk"

    cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
    cfg.events["trunk_inertia"].params["asset_cfg"].body_names = ("Trunk",)
    # Every body but the trunk. Name resolution is a fullmatch, so the lookahead excludes exactly "Trunk".
    cfg.events["limb_inertia"].params["asset_cfg"].body_names = (r"(?!Trunk$).*",)

    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("Trunk",)

    cfg.rewards["foot_slip"].params["asset_cfg"].site_names = site_names

    # Apply play mode overrides.
    if play:
        cfg.observations["actor"].enable_corruption = False
        cfg.observations["actor"].terms["ball"].params["noisy"] = False

    return cfg
