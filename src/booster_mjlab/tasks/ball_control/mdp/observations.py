from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from booster_mjlab.tasks.ball_interception.mdp.observations import (
    flip_k1_action_left_right,
    flip_k1_critic_obs_left_right,
    flip_k1_policy_obs_left_right,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from rsl_rl.env import VecEnv


def impact_history(env: ManagerBasedRlEnv) -> torch.Tensor:
    command = env.command_manager.get_term("ball_control")
    command.update()
    return torch.stack(
        (
            command.impact_count.float(),
            command.time_since_impact,
            command.measurement_time,
        ),
        dim=-1,
    )


def augment_symmetries(
    env: VecEnv, obs: TensorDict | None, actions: torch.Tensor | None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    del env
    if obs is not None:
        mirrored = obs.clone()
        # New terms follow the complete inherited observation layout, including history.
        for key, base_dim, history, flip in (
            ("actor", 760, 10, flip_k1_policy_obs_left_right),
            ("critic", 91, 1, flip_k1_critic_obs_left_right),
        ):
            if obs[key].shape[-1] != base_dim + 6 * history:
                raise ValueError(
                    f"Unexpected {key} observation shape: {obs[key].shape}"
                )
            mirrored[key][:, :base_dim] = flip(obs[key][:, :base_dim])
            commands = mirrored[key][:, base_dim : base_dim + 3 * history]
            commands.reshape(-1, history, 3)[..., 1] *= -1
            # Impact count and both elapsed times are reflection-invariant.
        obs = torch.cat((obs, mirrored), dim=0)
    if actions is not None:
        actions = torch.cat((actions, flip_k1_action_left_right(actions)), dim=0)
    return obs, actions
