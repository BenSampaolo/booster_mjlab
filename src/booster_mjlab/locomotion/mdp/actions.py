from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class BodyJointPositionActionCfg(JointPositionActionCfg):
    def build(self, env: ManagerBasedRlEnv) -> BodyJointPositionAction:
        return BodyJointPositionAction(self, env)


class BodyJointPositionAction(JointPositionAction):
    """Policy-controlled body joints with independent, deterministic head sweeps."""

    def __init__(self, cfg: BodyJointPositionActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        head_ids, _ = self._entity.find_joints(
            ("Head_Yaw", "Head_Pitch"), preserve_order=True
        )
        self._head_ids = torch.tensor(head_ids, device=self.device)
        self._head_target = torch.zeros(self.num_envs, 2, device=self.device)
        self._head_amplitude = torch.tensor(
            (math.radians(30), math.radians(10)), device=self.device
        )
        self._head_omega = torch.tensor(
            (2 * math.pi / 8, 2 * math.pi / 6), device=self.device
        )

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        # The viewer can pin the curriculum clock; episode time still advances.
        time = (self._env.episode_length_buf + 1).unsqueeze(-1) * self._env.step_dt
        self._head_target.copy_(
            self._head_amplitude * torch.sin(time * self._head_omega)
        )

    def apply_actions(self) -> None:
        super().apply_actions()
        self._entity.set_joint_position_target(
            self._head_target, joint_ids=self._head_ids
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        self._head_target[env_ids] = 0.0
        neutral = self._head_target[env_ids]
        # Action reset runs after reset events, including AMP motion-pose resets.
        self._entity.write_joint_state_to_sim(
            neutral, torch.zeros_like(neutral), self._head_ids, env_ids
        )
        self._entity.set_joint_position_target(neutral, self._head_ids, env_ids)
