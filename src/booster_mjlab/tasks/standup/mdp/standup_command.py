"""Episode-local standup trigger with a training-step delay curriculum."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class StandupCommand(CommandTerm):
    cfg: StandupCommandCfg

    def __init__(self, cfg: StandupCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._command = torch.zeros(
            (self.num_envs, 1), dtype=torch.bool, device=self.device
        )
        self._delay = torch.zeros(self.num_envs, device=self.device)
        self._gui_standup = None

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def create_gui(
        self, name, server, get_env_idx, on_change=None, request_action=None
    ) -> None:
        self._gui_standup = server.gui.add_checkbox(
            "Standup",
            initial_value=bool(self._command[get_env_idx(), 0].item()),
            hint="Override the standup timer for all environments, including after reset.",
        )
        if on_change is not None:
            self._gui_standup.on_update(lambda event: on_change())

    def set_enabled(self, enabled: bool) -> None:
        """Update play override and command together on the simulation thread."""
        if self._gui_standup is not None:
            self._gui_standup.value = enabled
        self._command.fill_(enabled)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        # Only episode resets may resample this one-way trigger.
        self.time_left[env_ids] = float("inf")
        self._command[env_ids] = False
        # Keep curriculum progress absolute; mjlab restores common_step_counter on resume.
        progress = min(self._env.common_step_counter / 100_000, 1.0)
        self._delay[env_ids] = torch.rand(len(env_ids), device=self.device) + 2.0 * (
            1.0 - progress
        )

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        if self._gui_standup is not None:
            # Read on the simulation thread; GUI callbacks must not write GPU state.
            self._command[ids, 0] = self._gui_standup.value
            return
        episode_steps = self._env.episode_length_buf[ids]
        # A zero sampled delay still leaves the reset observation false.
        ready = (episode_steps > 0) & (
            episode_steps * self._env.step_dt >= self._delay[ids]
        )
        self._command[ids, 0] |= ready

    def _update_metrics(self) -> None:
        pass


@dataclass(kw_only=True)
class StandupCommandCfg(CommandTermCfg):
    resampling_time_range: tuple[float, float] = field(default=(0.0, 0.0), init=False)

    def build(self, env: ManagerBasedRlEnv) -> StandupCommand:
        return StandupCommand(self, env)
