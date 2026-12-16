from booster_mjlab.robots.booster_k1.sensors import (
    FootClearanceSensorCfg,
    FootSoleGridPatternCfg,
)

from booster_mjlab.tasks.standup.config.robot import (
    get_standup_robot_cfg,
    standup_action_scale,
)

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    ObjRef,
    TerrainHeightSensorCfg,
)

from booster_mjlab.tasks.standup.standup_env_cfg import make_standup_env_cfg


def booster_k1_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create Booster K1 rough terrain standup configuration."""
    cfg = make_standup_env_cfg()

    cfg.scene.entities = {"robot": get_standup_robot_cfg()}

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
    head_ground_cfg = ContactSensorCfg(
        name="head_ground_contact",
        primary=ContactMatch(mode="subtree", pattern="Head_1", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        history_length=cfg.decimation,
    )
    torso_ground_cfg = ContactSensorCfg(
        name="torso_ground_contact",
        primary=ContactMatch(mode="body", pattern="Trunk", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("force",),
        reduce="netforce",
        num_slots=1,
        history_length=cfg.decimation,
    )
    limbs_ground_cfg = ContactSensorCfg(
        name="limbs_ground_contact",
        primary=ContactMatch(
            mode="subtree",
            pattern=r"^(Left_Arm_1|Right_Arm_1|Left_Hip_Pitch|Right_Hip_Pitch)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("force",),
        reduce="netforce",
        num_slots=1,
        history_length=cfg.decimation,
    )
    trunk_height = TerrainHeightSensorCfg(
        name="trunk_height",
        frame=ObjRef(type="body", name="Trunk", entity="robot"),
        ray_alignment="world",
        max_distance=5.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),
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
        head_ground_cfg,
        torso_ground_cfg,
        limbs_ground_cfg,
        foot_height_scan,
        trunk_height,
    )

    if (
        cfg.scene.terrain is not None
        and cfg.scene.terrain.terrain_generator is not None
    ):
        cfg.scene.terrain.terrain_generator.curriculum = True

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = standup_action_scale(cfg.scene.entities["robot"])

    cfg.viewer.body_name = "Trunk"

    cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
    cfg.events["trunk_inertia"].params["asset_cfg"].body_names = ("Trunk",)
    # Every body but the trunk. Name resolution is a fullmatch, so the lookahead excludes exactly "Trunk".
    cfg.events["limb_inertia"].params["asset_cfg"].body_names = (r"(?!Trunk$).*",)

    # Apply play mode overrides.
    if play:
        cfg.curriculum.pop("gravity_scale")
        # Effectively infinite episode length.
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False

        if cfg.scene.terrain is not None:
            if cfg.scene.terrain.terrain_generator is not None:
                cfg.scene.terrain.terrain_generator.curriculum = False
                cfg.scene.terrain.terrain_generator.num_cols = 5
                cfg.scene.terrain.terrain_generator.num_rows = 5
                cfg.scene.terrain.terrain_generator.border_width = 10.0

    return cfg


def booster_k1_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create Booster K1 flat terrain standup configuration."""
    cfg = booster_k1_rough_env_cfg(play=play)

    cfg.sim.mujoco.ccd_iterations = 60
    cfg.sim.contact_sensor_maxmatch = 64
    cfg.sim.nconmax = 50

    # Switch to flat terrain.
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "plane"
    # Disable terrain curriculum on flat terrain.
    cfg.scene.terrain.terrain_generator = None

    return cfg
