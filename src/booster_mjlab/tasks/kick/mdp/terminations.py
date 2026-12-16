from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.tasks.velocity.mdp.terminations import illegal_contact

from .command import get_kick

if TYPE_CHECKING:
    from collections.abc import Callable

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.termination_manager import TerminationTermCfg


def kick_episode_done(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Advance tracking first; allow one second each for follow-through and recovery."""
    command = get_kick(env)
    return (command.requested_speed > 0) & (command.time_since_contact >= 2.0)


class SpawnSelfCollision:
    """Reject the first simulated frame without losing retry counts across resets."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRlEnv):
        del cfg
        self._retries = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._first_frame = torch.ones_like(self._retries, dtype=torch.bool)
        self._rejected = torch.zeros_like(self._first_frame)
        self._last_step = torch.full_like(self._retries, -1)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._retries[ids] = torch.where(self._rejected[ids], self._retries[ids], 0)
        self._first_frame[ids] = True
        self._rejected[ids] = False
        self._last_step[ids] = -1

    def __call__(
        self, env: ManagerBasedRlEnv, sensor_name: str, max_retries: int = 10
    ) -> torch.Tensor:
        step = env.episode_length_buf
        new_step = step != self._last_step
        first = self._first_frame & new_step & (step > 0)
        found = env.scene[sensor_name].data.found
        assert found is not None
        collision = (found > 0).flatten(start_dim=1).any(dim=1)
        rejected = first & collision & (self._retries < max_retries)
        self._retries.copy_(
            torch.where(
                first, torch.where(rejected, self._retries + 1, 0), self._retries
            )
        )
        self._rejected.copy_(torch.where(new_step, rejected, self._rejected))
        self._first_frame &= ~first
        self._last_step.copy_(step)
        return self._rejected


def delayed_illegal_contact(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    probability: float,
    until_step: int,
) -> torch.Tensor:
    """Leave ground-contact failures off until the restored training clock reaches the delay."""
    if env.common_step_counter < until_step:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    contact = illegal_contact(env, sensor_name=sensor_name)
    return contact & (torch.rand(env.num_envs, device=env.device) < probability)


def stochastic_low_height(
    env: ManagerBasedRlEnv, min_height: float, probability: float
) -> torch.Tensor:
    """Measure Trunk height above the flat task's terrain origin."""
    height = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return (height < min_height) & (
        torch.rand(env.num_envs, device=env.device) < probability
    )


def ignore_rejected_spawn(
    env: ManagerBasedRlEnv, condition: Callable[..., torch.Tensor], **params
) -> torch.Tensor:
    """A rejected spawn is a timeout, even when another failure test also fires."""
    return condition(env, **params) & ~env.termination_manager.get_term(
        "spawn_self_collision"
    )
