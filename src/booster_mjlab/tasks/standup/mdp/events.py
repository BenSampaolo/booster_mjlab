from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import sample_uniform

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.event_manager import EventTermCfg

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def cache_disabled_state(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
    env.command_manager.get_term("standup").cache_disabled_state()


class reset_random_fall:
    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
        asset = env.scene[cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG).name]
        model = env.sim.mj_model
        root_id = asset.root_body.id
        body_ids = asset.indexing.body_ids.cpu().tolist()
        geom_ids = asset.indexing.geom_ids.cpu().numpy()

        # Triangle-inequality bound for every joint configuration, including
        # rotations about off-centre anchors. Computed once, not at each reset.
        reach = {root_id: 0.0}
        for body_id in body_ids:
            if body_id == root_id:
                continue
            reach[body_id] = reach[int(model.body_parentid[body_id])] + float(
                np.linalg.norm(model.body_pos[body_id])
            )
            start = model.body_jntadr[body_id]
            for joint_id in range(start, start + model.body_jntnum[body_id]):
                if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
                    raise ValueError("Random fall reset requires hinge limb joints")
                reach[body_id] += 2.0 * float(np.linalg.norm(model.jnt_pos[joint_id]))
        self._radius = max(
            reach[int(model.geom_bodyid[g])]
            + float(np.linalg.norm(model.geom_pos[g]))
            + float(model.geom_rbound[g])
            for g in geom_ids
        )

        # Bound the entire static terrain, so yaw/XY randomization and terrain
        # curriculum changes need neither ray casts nor per-reset contacts.
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        terrain_ids = env.scene["terrain"].indexing.geom_ids.cpu().tolist()
        heights = []
        for geom_id in terrain_ids:
            rotation = data.geom_xmat[geom_id].reshape(3, 3)
            if model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_PLANE:
                if not np.allclose(rotation[2, :2], 0.0, atol=1e-6):
                    raise ValueError(
                        "Random fall reset requires horizontal ground planes"
                    )
                heights.append(float(data.geom_xpos[geom_id, 2]))
            else:
                center, extent = model.geom_aabb[geom_id].reshape(2, 3)
                heights.append(
                    float(
                        data.geom_xpos[geom_id, 2]
                        + rotation[2] @ center
                        + np.abs(rotation[2]) @ extent
                    )
                )
        self._terrain_top = max(heights)

        # Randomizing the closed loop would start the ankles with a violated
        # constraint, so resets only perturb joints outside it.
        parallel = any(name.endswith("Ankle_A") for name in asset.joint_names)
        self._joint_ids = torch.tensor(
            [
                i
                for i, name in enumerate(asset.joint_names)
                if not (parallel and "Ankle" in name)
            ],
            device=env.device,
            dtype=torch.long,
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        pass

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | None,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ) -> None:
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        asset = env.scene[asset_cfg.name]
        count = len(env_ids)
        joint_pos = asset.data.default_joint_pos[env_ids].clone()
        joint_vel = torch.zeros_like(joint_pos)
        limits = asset.data.soft_joint_pos_limits[env_ids][:, self._joint_ids]
        joint_pos[:, self._joint_ids] = sample_uniform(
            limits[..., 0], limits[..., 1], limits.shape[:-1], env.device
        )
        joint_vel[:, self._joint_ids] = sample_uniform(
            -1.0, 1.0, limits.shape[:-1], env.device
        )
        # Keep every parallel ankle coordinate (including crank drives) at its
        # closed-loop default with zero relative velocity, not just passive rods.
        asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

        position = env.scene.env_origins[env_ids].clone()
        position[:, :2] += sample_uniform(-0.5, 0.5, (count, 2), env.device)
        position[:, 2] = (
            self._terrain_top
            + self._radius
            + sample_uniform(0.02, 0.15, (count,), env.device)
        )
        # Normalizing an isotropic Gaussian gives uniform rotations on SO(3).
        orientation = torch.randn((count, 4), device=env.device)
        orientation /= orientation.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        asset.write_root_link_pose_to_sim(
            torch.cat((position, orientation), dim=-1), env_ids=env_ids
        )
        velocity = sample_uniform(-0.5, 0.5, (count, 6), env.device)
        velocity[:, 3:] *= 2.0
        asset.write_root_link_velocity_to_sim(velocity, env_ids=env_ids)
