from __future__ import annotations

from typing import TYPE_CHECKING

from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat
from rsl_rl.env import VecEnv
from tensordict import TensorDict

import torch

from booster_mjlab.tasks.velocity.mdp.observations import (
    K1_INVERTED_JOINT_INDICES,
    _switch_k1_joints_left_right,
    flip_k1_action_left_right as _flip_velocity_action_left_right,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

POLICY_FRAME_DIM = 78
POLICY_HISTORY_LENGTH = 10
ACTOR_OBSERVATION_DIM = POLICY_FRAME_DIM * POLICY_HISTORY_LENGTH
VELOCITY_CRITIC_EXTRA_DIM = 15
KICK_TRACKER_DIM = 13
CRITIC_OBSERVATION_DIM = POLICY_FRAME_DIM + VELOCITY_CRITIC_EXTRA_DIM + KICK_TRACKER_DIM
ACTION_DIM = 21

# Term order must match the actor observation group. History is flattened per term.
_POLICY_TERM_WIDTHS = (3, 3, 20, 20, 21, 3, 2, 1, 1, 4)


def sole_positions_w(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    ids = [robot.body_names.index(name) for name in ("left_foot_link", "right_foot_link")]
    pos = robot.data.body_link_pos_w[:, ids]
    # The sole sites are forward of the ankle axes; use the points directly below them.
    offset = pos.new_tensor([0.0, 0.0, -0.038]).expand_as(pos)
    return pos + quat_apply(robot.data.body_link_quat_w[:, ids], offset)


def ball_state(env: ManagerBasedRlEnv, noisy: bool = False) -> torch.Tensor:
    """Position relative to the soles and absolute velocity in the robot's yaw frame."""
    ball = env.scene["ball"].data
    heading = yaw_quat(env.scene["robot"].data.root_link_quat_w)
    origin = sole_positions_w(env).mean(dim=1)
    position = quat_apply_inverse(heading, ball.root_link_pos_w - origin)[:, :2]
    velocity = quat_apply_inverse(heading, ball.root_link_lin_vel_w)[:, :2]
    state = torch.cat((position, velocity), dim=-1)
    if noisy:
        bearing_cos = position[:, 0] / position.norm(dim=-1).clamp_min(1e-8)
        behind = (1.0 - bearing_cos.clamp(-1.0, 1.0)) * 0.5
        width = state.new_tensor([0.02, 0.02, 0.1, 0.1]) + behind[:, None] * (
            state.new_tensor([0.03, 0.03, 0.15, 0.15])
        )
        state = state + (2.0 * torch.rand_like(state) - 1.0) * width
    return state


def kick_tracker(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Return 13 Ground tracker values, ending with phase-adjusted quality [0, 1.25]."""
    # Keep this import local: command tracking may reuse the Ground-frame helpers
    # re-exported by this module.
    from .command import contact_state, get_kick

    command = get_kick(env)
    ball = env.scene["ball"]
    robot = env.scene["robot"]

    ball_height = ball.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    ball_vertical_velocity = ball.data.root_link_lin_vel_w[:, 2]
    current_contact = contact_state(env).to(dtype=ball_height.dtype)

    velocity_w = torch.cat(
        (command.mean_velocity_w, command.mean_velocity_w.new_zeros((env.num_envs, 1))),
        dim=-1,
    )
    mean_velocity_ground = quat_apply_inverse(
        yaw_quat(robot.data.root_link_quat_w), velocity_w
    )[:, :2]

    return torch.cat(
        (
            ball_height[:, None],
            ball_vertical_velocity[:, None],
            current_contact,
            command.has_ball_contact[:, None].to(ball_height.dtype),
            command.has_foot_contact[:, None].to(ball_height.dtype),
            command.invalid_attempt[:, None].to(ball_height.dtype),
            # Recovery starts after any touch, including an invalid leg strike.
            command.time_since_contact[:, None],
            command.measurement_elapsed[:, None],
            mean_velocity_ground,
            command.outcome_quality[:, None],
        ),
        dim=-1,
    )


# A descriptive alias for observation configuration code.
tracker_state = kick_tracker


def flip_k1_action_left_right(action: torch.Tensor) -> torch.Tensor:
    """Mirror 20 body-joint actions and leave the gait-frequency action invariant."""
    if action.ndim != 2 or action.shape[1] != ACTION_DIM:
        raise ValueError(
            f"Unsupported action shape: {tuple(action.shape)}. "
            f"Expected (batch, {ACTION_DIM})."
        )
    return _flip_velocity_action_left_right(action, K1_INVERTED_JOINT_INDICES)


def flip_k1_policy_obs_left_right(obs: torch.Tensor) -> torch.Tensor:
    """Mirror one 78-value frame or a term-major 10-frame actor history."""
    if obs.ndim != 2 or obs.shape[1] not in (POLICY_FRAME_DIM, ACTOR_OBSERVATION_DIM):
        raise ValueError(
            f"Unsupported policy observation shape: {tuple(obs.shape)}. Expected "
            f"(batch, {POLICY_FRAME_DIM}) or (batch, {ACTOR_OBSERVATION_DIM})."
        )

    history = obs.shape[1] // POLICY_FRAME_DIM
    terms = [
        term.reshape(obs.shape[0], history, width)
        for term, width in zip(
            obs.split([width * history for width in _POLICY_TERM_WIDTHS], dim=1),
            _POLICY_TERM_WIDTHS,
            strict=True,
        )
    ]

    # Base angular velocity and projected gravity.
    terms[0] = terms[0] * obs.new_tensor([-1.0, 1.0, -1.0])
    terms[1] = terms[1] * obs.new_tensor([1.0, -1.0, 1.0])

    # Body joint position, velocity, and previous motor/gait actions.
    for index in (2, 3):
        terms[index] = _switch_k1_joints_left_right(
            terms[index].reshape(-1, 20), K1_INVERTED_JOINT_INDICES
        ).reshape(obs.shape[0], history, 20)
    terms[4] = flip_k1_action_left_right(terms[4].reshape(-1, ACTION_DIM)).reshape(
        obs.shape[0], history, ACTION_DIM
    )

    # Kick command is [unit direction x, unit direction y, requested speed].
    # Speed is a scalar and must not receive the yaw-command sign flip.
    terms[5] = terms[5] * obs.new_tensor([1.0, -1.0, 1.0])
    # Mirroring exchanges the feet by a half gait cycle. Frequency and arm
    # takeover state are invariant.
    terms[6] = -terms[6]
    # Ball state is [x, y, vx, vy] in the same Ground frame.
    terms[9] = terms[9] * obs.new_tensor([1.0, -1.0, 1.0, -1.0])

    return torch.cat([term.flatten(start_dim=1) for term in terms], dim=1)


def flip_k1_critic_obs_left_right(obs: torch.Tensor) -> torch.Tensor:
    """Mirror the 78-value policy prefix, velocity extras, and tracker state."""
    if obs.ndim != 2 or obs.shape[1] != CRITIC_OBSERVATION_DIM:
        raise ValueError(
            f"Unsupported critic observation shape: {tuple(obs.shape)}. "
            f"Expected (batch, {CRITIC_OBSERVATION_DIM})."
        )

    mirrored = obs.clone()
    mirrored[:, :POLICY_FRAME_DIM] = flip_k1_policy_obs_left_right(
        obs[:, :POLICY_FRAME_DIM]
    )

    extras_start = POLICY_FRAME_DIM
    # Base linear velocity [x, y, z].
    mirrored[:, extras_start : extras_start + 3] *= obs.new_tensor([1.0, -1.0, 1.0])

    foot_height_start = extras_start + 3
    foot_air_time_start = foot_height_start + 2
    foot_contact_start = foot_air_time_start + 2
    foot_force_start = foot_contact_start + 2
    for start in (foot_height_start, foot_air_time_start, foot_contact_start):
        mirrored[:, [start, start + 1]] = obs[:, [start + 1, start]]
    mirrored[:, foot_force_start : foot_force_start + 6] = (
        obs[:, foot_force_start : foot_force_start + 6].reshape(-1, 2, 3)[:, [1, 0], :]
        * obs.new_tensor([1.0, -1.0, 1.0])
    ).reshape(-1, 6)

    tracker_start = POLICY_FRAME_DIM + VELOCITY_CRITIC_EXTRA_DIM
    # Tracker: z/vz, current L/R/nonfoot, latched flags, timers,
    # mean outgoing Ground velocity x/y, phase-adjusted quality.
    mirrored[:, [tracker_start + 2, tracker_start + 3]] = obs[
        :, [tracker_start + 3, tracker_start + 2]
    ]
    mirrored[:, tracker_start + 11] *= -1
    return mirrored


def _augment_symmetries(
    obs: TensorDict | None, actions: torch.Tensor | None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    if obs is not None:
        actor_obs = obs["actor"]
        critic_obs = obs["critic"]
        if actor_obs.ndim != 2 or actor_obs.shape[1] != ACTOR_OBSERVATION_DIM:
            raise ValueError(
                f"Actor observation shape mismatch: got {tuple(actor_obs.shape)}, "
                f"expected (batch, {ACTOR_OBSERVATION_DIM})."
            )
        if critic_obs.ndim != 2 or critic_obs.shape[1] != CRITIC_OBSERVATION_DIM:
            raise ValueError(
                f"Critic observation shape mismatch: got {tuple(critic_obs.shape)}, "
                f"expected (batch, {CRITIC_OBSERVATION_DIM})."
            )
        if actor_obs.shape[0] != critic_obs.shape[0]:
            raise ValueError("Actor and critic observation batch sizes must match.")

        actor_augmented = torch.cat(
            (actor_obs, flip_k1_policy_obs_left_right(actor_obs)), dim=0
        )
        critic_augmented = torch.cat(
            (critic_obs, flip_k1_critic_obs_left_right(critic_obs)), dim=0
        )
        obs = TensorDict(
            {"actor": actor_augmented, "critic": critic_augmented},
            batch_size=(actor_augmented.shape[0],),
        )

    if actions is not None:
        actions = torch.cat((actions, flip_k1_action_left_right(actions)), dim=0)

    return obs, actions


def augment_symmetries(
    env: VecEnv, obs: TensorDict | None, actions: torch.Tensor | None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Apply serial-ankle K1 left/right data augmentation."""
    del env
    return _augment_symmetries(obs, actions)
