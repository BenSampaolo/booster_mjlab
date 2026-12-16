from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.events import apply_body_impulse
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.event_manager import EventTermCfg


@requires_model_fields("body_mass")
class DurationCoupledPush(apply_body_impulse):
    """Inelastic, relative-speed horizontal shoves using the upstream lifecycle."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        if self._num_bodies != 1:
            raise ValueError("DurationCoupledPush requires exactly one target body")

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | None,
        max_linear_impulse: float,
        object_mass: float,
        object_speed: float,
        angular_impulse_range: tuple[float, float],
        duration_s: tuple[float, float],
        cooldown_s: tuple[float, float],
        asset_cfg: SceneEntityCfg,
    ) -> None:
        was_active = self._active.clone()
        super().__call__(
            env,
            env_ids,
            force_range=(0.0, 0.0),
            torque_range=(0.0, 0.0),
            duration_s=duration_s,
            cooldown_s=cooldown_s,
            asset_cfg=asset_cfg,
        )
        started = self._active & ~was_active
        if not started.any():
            return
        ids = started.nonzero(as_tuple=False).squeeze(-1)
        size = (len(ids), 1, 3)

        # Wrenches persist for whole policy steps. Budget impulse against that
        # actual duration, with a half-step expiry margin against float roundoff.
        steps = torch.ceil(self._time_remaining[ids] / self._step_dt)
        duration = steps * self._step_dt
        self._time_remaining[ids] = (steps - 0.5) * self._step_dt
        duration = duration[:, None, None]

        angle = torch.rand((len(ids), 1), device=self._device) * (2 * torch.pi)
        direction = torch.stack(
            (angle.cos(), angle.sin(), torch.zeros_like(angle)), dim=-1
        )
        # Step events precede the final forward pass; derived link velocities
        # can lag a physics substep. Free-joint translation velocity is world-frame.
        velocity_ids = self._asset.indexing.free_joint_v_adr[:3]
        velocity = env.sim.data.qvel[ids][:, velocity_ids][:, None, :]
        closing_speed = (
            object_speed - (velocity * direction).sum(-1, keepdim=True)
        ).clamp_min(0.0)
        mass = env.sim.model.body_mass[ids][:, self._asset.indexing.body_ids].sum(-1)
        effective_mass = (mass * object_mass / (mass + object_mass))[:, None, None]
        # Freeze the onset impulse; changing speed during the shove must not
        # change its budget. The effective-mass estimate ignores ground support.
        magnitude = (effective_mass * closing_speed).clamp_max(max_linear_impulse)
        force = direction * magnitude / duration
        low, high = angular_impulse_range
        torque = (low + (high - low) * torch.rand(size, device=self._device)) / duration
        self._asset.write_external_wrench_to_sim(
            force, torque, env_ids=ids, body_ids=self._body_ids
        )
