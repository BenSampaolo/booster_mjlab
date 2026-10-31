from mjlab.envs import mdp
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg


def with_amp_obs_group(
    cfg,
    include_base_lin_vel: bool = False,
):
    """Add discriminator observations without changing ball-task resets."""

    # Discriminator features cover the legs only; the arms and head are excluded
    # so their style from the dataset does not drive the style reward.
    amp_joint_names = (
        r".*_Hip_.*",
        r".*_Knee_.*",
        r".*_Ankle_.*",
    )

    # Term order must match the expert layout in the motion loader:
    # [joint_pos, joint_vel, (base_lin_vel), (base_ang_vel), (projected_gravity)]. The loader selects each optional
    # block by term name, so renaming a term here silently drops it from the expert side.
    amp_terms = {
        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=amp_joint_names)},
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=amp_joint_names)},
        ),
    }
    if include_base_lin_vel:
        amp_terms["base_lin_vel"] = ObservationTermCfg(func=mdp.base_lin_vel)

    amp_terms["projected_gravity"] = ObservationTermCfg(func=mdp.projected_gravity)

    cfg.observations["amp"] = ObservationGroupCfg(
        terms=amp_terms,
        concatenate_terms=True,
        enable_corruption=False,
    )

    return cfg
