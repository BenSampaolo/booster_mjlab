"""Episode-fixed standup modes with optional state carryover from disabled episodes."""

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
        self._has_episode = torch.zeros_like(self._command[:, 0])
        self._carry_valid = torch.zeros_like(self._has_episode)
        self._carry_qpos = torch.empty_like(env.sim.data.qpos)
        self._carry_qvel = torch.empty_like(env.sim.data.qvel)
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
            hint="Override the episode's standup flag for all environments, including after reset.",
        )
        if on_change is not None:
            self._gui_standup.on_update(lambda event: on_change())

    def set_enabled(self, enabled: bool) -> None:
        """Update play override and command together on the simulation thread."""
        if self._gui_standup is not None:
            self._gui_standup.value = enabled
        self._command.fill_(enabled)

    def cache_disabled_state(self) -> None:
        env = self._env
        # Step events run after termination evaluation but before sim.reset().
        self._carry_valid[:] = (
            ~self._command[:, 0]
            & env.termination_manager.get_term("time_out")
            & ~env.termination_manager.get_term("out_of_terrain_bounds")
            & ~env.reset_terminated
        )
        ids = self._carry_valid.nonzero(as_tuple=False).flatten()
        self._carry_qpos[ids] = env.sim.data.qpos[ids]
        self._carry_qvel[ids] = env.sim.data.qvel[ids]

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self.time_left[env_ids] = float("inf")
        count = len(env_ids)
        randomize = getattr(self._env, "_play_randomization_enabled", True)
        # Randomize the first mode, then alternate at every episode boundary.
        enabled = (
            torch.where(
                self._has_episode[env_ids],
                ~self._command[env_ids, 0],
                torch.rand(count, device=self.device) < 0.5,
            )
            if randomize
            else torch.ones(count, dtype=torch.bool, device=self.device)
        )
        if self._gui_standup is not None:
            enabled.fill_(self._gui_standup.value)
        carry = (
            enabled
            & self._carry_valid[env_ids]
            & (
                (torch.rand(count, device=self.device) < 2.0 / 3.0)
                if randomize
                else False
            )
        )
        carry_ids = env_ids[carry]
        # Reset events already supplied fresh scrambled states. Restore selected
        # completed off states before the environment's post-reset forward().
        self._env.sim.data.qpos[carry_ids] = self._carry_qpos[carry_ids]
        self._env.sim.data.qvel[carry_ids] = self._carry_qvel[carry_ids]
        self._command[env_ids, 0] = enabled
        self._has_episode[env_ids] = True
        self._carry_valid[env_ids] = False

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        if self._gui_standup is not None:
            # Read on the simulation thread; GUI callbacks must not write GPU state.
            self._command[ids, 0] = self._gui_standup.value
            return

    def _update_metrics(self) -> None:
        pass


@dataclass(kw_only=True)
class StandupCommandCfg(CommandTermCfg):
    resampling_time_range: tuple[float, float] = field(default=(0.0, 0.0), init=False)

    def build(self, env: ManagerBasedRlEnv) -> StandupCommand:
        return StandupCommand(self, env)
