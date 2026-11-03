from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.events import apply_body_impulse
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.event_manager import EventTermCfg


class DurationCoupledPush(apply_body_impulse):
    """Reuse the upstream lifecycle, but sample impulse rather than fixed strength."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        if self._num_bodies != 1:
            raise ValueError("DurationCoupledPush requires exactly one target body")

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | None,
        max_linear_impulse: float,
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

        direction = torch.randn(size, device=self._device)
        direction /= direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        magnitude = (
            torch.rand((len(ids), 1, 1), device=self._device) * max_linear_impulse
        )
        force = direction * magnitude / duration
        low, high = angular_impulse_range
        torque = (low + (high - low) * torch.rand(size, device=self._device)) / duration
        self._asset.write_external_wrench_to_sim(
            force, torque, env_ids=ids, body_ids=self._body_ids
        )
