from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class GaitFrequencyActionCfg(ActionTermCfg):
    command_name: str = "twist"
    frequency_range: tuple[float, float] = (1.0, 2.0)
    base_frequency: float = 1.5
    # HULK's initial offset saturates at +0.5 Hz.
    initial_frequency: float = 2.0

    def __post_init__(self) -> None:
        low, high = self.frequency_range
        if not (0 < low < high and math.isfinite(high)):
            raise ValueError(
                "Gait frequency range must be finite, positive and increasing"
            )
        if not low <= self.base_frequency <= high:
            raise ValueError("Base gait frequency must be within the frequency range")
        if not low <= self.initial_frequency <= high:
            raise ValueError(
                "Initial gait frequency must be within the frequency range"
            )

    def build(self, env: ManagerBasedRlEnv) -> GaitFrequencyAction:
        return GaitFrequencyAction(self, env)


class GaitFrequencyAction(ActionTerm):
    """A non-motor action controlling a gait clock in full cycles per second."""

    cfg: GaitFrequencyActionCfg

    def __init__(self, cfg: GaitFrequencyActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._raw_action = torch.zeros((env.num_envs, 1), device=env.device)
        self.frequency = torch.full_like(self._raw_action, cfg.initial_frequency)
        self.phase = torch.zeros_like(self._raw_action)
        self.raw_delta = torch.zeros_like(self._raw_action)
        self.raw_second_difference = torch.zeros_like(self._raw_action)
        self._history_length = torch.zeros_like(self._raw_action, dtype=torch.long)

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw_action

    def _moving(self) -> torch.Tensor:
        command = self._env.command_manager.get_command(self.cfg.command_name)
        assert command is not None
        return (command != 0).any(dim=-1, keepdim=True)

    def process_actions(self, actions: torch.Tensor) -> None:
        # Track before clipping so saturated exploration still incurs a cost.
        delta = actions - self._raw_action
        self.raw_second_difference.copy_(
            torch.where(self._history_length >= 2, delta - self.raw_delta, 0.0)
        )
        self.raw_delta.copy_(torch.where(self._history_length >= 1, delta, 0.0))
        self._history_length.add_(1).clamp_(max=2)
        self._raw_action.copy_(actions)
        low, high = self.cfg.frequency_range
        # Each output replaces the offset from the base, rather than accumulating it.
        offset = actions.clamp(
            low - self.cfg.base_frequency, high - self.cfg.base_frequency
        )
        self.frequency.copy_(self.cfg.base_frequency + offset)
        # Processing runs once per policy step; applying runs every physics substep.
        self.phase.copy_(
            torch.where(
                self._moving(),
                (self.phase + self._env.step_dt * self.frequency).remainder(1.0),
                0.0,
            )
        )

    def apply_actions(self) -> None:
        pass

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._raw_action[env_ids] = 0.0
        self.frequency[env_ids] = self.cfg.initial_frequency
        self.phase[env_ids] = 0.0
        self.raw_delta[env_ids] = 0.0
        self.raw_second_difference[env_ids] = 0.0
        self._history_length[env_ids] = 0

    @property
    def phase_encoding(self) -> torch.Tensor:
        angle = 2 * math.pi * self.phase
        encoding = torch.cat((angle.cos(), angle.sin()), dim=-1)
        return torch.where(self._moving(), encoding, 0.0)


def gait_phase(env: ManagerBasedRlEnv) -> torch.Tensor:
    action = cast(GaitFrequencyAction, env.action_manager.get_term("gait_frequency"))
    return action.phase_encoding


def gait_frequency(env: ManagerBasedRlEnv) -> torch.Tensor:
    action = cast(GaitFrequencyAction, env.action_manager.get_term("gait_frequency"))
    return action.frequency
