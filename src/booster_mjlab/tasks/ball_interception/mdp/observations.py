from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat
from rsl_rl.env import VecEnv
from tensordict import TensorDict

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

K1_JOINT_DIM = 22
K1_ACTION_DIM = 22

# Joint slots whose axes change sign under a left/right mirror.
K1_INVERTED_JOINT_INDICES: tuple[int, ...] = (
    0,
    3,
    5,
    7,
    9,
    11,
    12,
    15,
    17,
    18,
    21,
)

# The parallel ankle's A/B crank axes both point along +y. Unlike serial ankle
# roll, neither crank changes sign under a left/right mirror.
K1_PARALLEL_INVERTED_JOINT_INDICES: tuple[int, ...] = tuple(
    index for index in K1_INVERTED_JOINT_INDICES if index not in (15, 21)
)
POLICY_FRAME_DIM = 76
POLICY_HISTORY_LENGTH = 10
SUPPORTED_POLICY_DIMS = (POLICY_FRAME_DIM, POLICY_FRAME_DIM * POLICY_HISTORY_LENGTH)
CRITIC_EXTRA_DIM = 15


def sole_positions_w(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Return left/right modeled sole reference positions, shape (B, 2, 3)."""
    robot = env.scene["robot"]
    body_names = robot.body_names
    foot_ids = [
        body_names.index(name) for name in ("left_foot_link", "right_foot_link")
    ]
    foot_pos = robot.data.body_link_pos_w[:, foot_ids]
    foot_quat = robot.data.body_link_quat_w[:, foot_ids]
    # Both K1 XMLs place these link origins at the pitch/roll axis intersection.
    # The existing *_foot_sole sites are offset forward and are not this reference.
    sole_offset = foot_pos.new_tensor([0.0, 0.0, -0.038]).expand_as(foot_pos)
    return foot_pos + quat_apply(foot_quat, sole_offset)


def ball_state(env: ManagerBasedRlEnv, noisy: bool = False) -> torch.Tensor:
    """Ball [x, y, vx, vy] in the leveled, trunk-heading Ground frame.

    The origin is the midpoint of both sole references, including a lifted foot.
    Velocity is physical ball velocity, not a derivative of relative position.
    History and sample caching are owned by the observation manager.
    """
    robot = env.scene["robot"]
    ball = env.scene["ball"]
    origin_w = sole_positions_w(env).mean(dim=1)
    # For R_WB = Rz(yaw) Ry(pitch) Rx(roll), leveling cancels Rx/Ry,
    # leaving Rz(yaw)^T for world vectors; no global heading observation is needed.
    heading_w = yaw_quat(robot.data.root_link_quat_w)
    position = quat_apply_inverse(heading_w, ball.data.root_link_pos_w - origin_w)
    velocity = quat_apply_inverse(heading_w, ball.data.root_link_lin_vel_w)
    state = torch.cat((position[:, :2], velocity[:, :2]), dim=-1)
    if noisy:
        bearing_cos = position[:, 0] / position[:, :2].norm(dim=-1).clamp_min(1e-8)
        behind = (1.0 - bearing_cos.clamp(-1.0, 1.0)) * 0.5
        halfwidth = state.new_tensor([0.02, 0.02, 0.1, 0.1]) + behind[:, None] * (
            state.new_tensor([0.03, 0.03, 0.15, 0.15])
        )
        state = state + (2.0 * torch.rand_like(state) - 1.0) * halfwidth
    return state


def _augment_symmetries(
    obs: TensorDict | None,
    actions: torch.Tensor | None,
    inverted_indices: tuple[int, ...],
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Apply symmetry augmentations to observations and actions."""

    if obs is not None:
        actor_obs = obs["actor"]
        critic_obs = obs["critic"]
        actor_dim = actor_obs.shape[1]
        critic_dim = critic_obs.shape[1]
        expected_actor_dim = POLICY_FRAME_DIM * POLICY_HISTORY_LENGTH
        if actor_dim != expected_actor_dim:
            raise ValueError(
                f"Unsupported actor observation dim: {actor_dim}. "
                f"Expected {expected_actor_dim}."
            )
        expected_critic_dim = POLICY_FRAME_DIM + CRITIC_EXTRA_DIM
        if critic_dim != expected_critic_dim:
            raise ValueError(
                f"Critic observation dim mismatch: got {critic_dim}, "
                f"expected {expected_critic_dim}."
            )

        n_envs = actor_obs.shape[0]

        # augment the batch size to 2 different symmetries
        actor_aug = torch.zeros(n_envs * 2, actor_obs.shape[1], device=actor_obs.device)
        actor_aug[:n_envs] = actor_obs
        actor_aug[n_envs : 2 * n_envs] = flip_k1_policy_obs_left_right(
            actor_obs, inverted_indices
        )

        critic_aug = torch.zeros(
            n_envs * 2, critic_obs.shape[1], device=critic_obs.device
        )
        critic_aug[:n_envs] = critic_obs
        critic_aug[n_envs : 2 * n_envs] = flip_k1_critic_obs_left_right(
            critic_obs, inverted_indices
        )

        obs = TensorDict(
            {"actor": actor_aug, "critic": critic_aug}, batch_size=(n_envs * 2,)
        )

    if actions is not None:
        if actions.shape[1] != K1_ACTION_DIM:
            raise ValueError(
                f"Unsupported action dim: {actions.shape[1]}. Expected {K1_ACTION_DIM}."
            )

        n_envs = actions.shape[0]

        # augment the batch size to 2 different symmetries
        actions_aug = torch.zeros(n_envs * 2, actions.shape[1], device=actions.device)
        actions_aug[:n_envs] = actions[:]
        actions_aug[n_envs : 2 * n_envs] = flip_k1_action_left_right(
            actions, inverted_indices
        )

        actions = actions_aug

    return obs, actions


def augment_symmetries(
    env: VecEnv, obs: TensorDict | None, actions: torch.Tensor | None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Apply left/right symmetry for the serial-ankle K1."""
    del env
    return _augment_symmetries(obs, actions, K1_INVERTED_JOINT_INDICES)


def augment_symmetries_parallel(
    env: VecEnv, obs: TensorDict | None, actions: torch.Tensor | None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Apply left/right symmetry for the parallel-ankle K1."""
    del env
    return _augment_symmetries(obs, actions, K1_PARALLEL_INVERTED_JOINT_INDICES)


def flip_k1_action_left_right(
    action: torch.Tensor,
    inverted_indices: tuple[int, ...] = K1_INVERTED_JOINT_INDICES,
) -> torch.Tensor:
    action = action.clone()
    # switch left and right joints
    action = _switch_k1_joints_left_right(action, inverted_indices)
    return action


def flip_k1_policy_obs_left_right(
    obs: torch.Tensor,
    inverted_indices: tuple[int, ...] = K1_INVERTED_JOINT_INDICES,
) -> torch.Tensor:
    """Mirror a raw frame or term-major, oldest-to-newest actor history."""
    policy_dim = obs.shape[1]
    if policy_dim not in SUPPORTED_POLICY_DIMS:
        raise ValueError(
            f"Unsupported policy observation dim: {policy_dim}. "
            f"Expected one of {SUPPORTED_POLICY_DIMS}."
        )
    history = policy_dim // POLICY_FRAME_DIM
    widths = (3, 3, K1_JOINT_DIM, K1_JOINT_DIM, K1_ACTION_DIM, 4)
    terms = [
        term.reshape(obs.shape[0], history, width)
        for term, width in zip(
            obs.split([width * history for width in widths], dim=1), widths
        )
    ]
    terms[0] = terms[0] * obs.new_tensor([-1.0, 1.0, -1.0])
    terms[1] = terms[1] * obs.new_tensor([1.0, -1.0, 1.0])
    for index in (2, 3, 4):
        terms[index] = _switch_k1_joints_left_right(
            terms[index].reshape(-1, K1_JOINT_DIM), inverted_indices
        ).reshape(obs.shape[0], history, K1_JOINT_DIM)
    terms[5] = terms[5] * obs.new_tensor([1.0, -1.0, 1.0, -1.0])
    return torch.cat([term.flatten(start_dim=1) for term in terms], dim=1)


def flip_k1_critic_obs_left_right(
    obs: torch.Tensor,
    inverted_indices: tuple[int, ...] = K1_INVERTED_JOINT_INDICES,
) -> torch.Tensor:
    obs = obs.clone()
    policy_dim = obs.shape[1] - CRITIC_EXTRA_DIM
    if policy_dim != POLICY_FRAME_DIM:
        raise ValueError(
            f"Unsupported critic observation dim: {obs.shape[1]}. "
            f"Expected {POLICY_FRAME_DIM + CRITIC_EXTRA_DIM}."
        )

    # policy obs
    obs[:, :policy_dim] = flip_k1_policy_obs_left_right(
        obs[:, :policy_dim], inverted_indices
    )

    # base lin vel: [x, y, z] -> [x, -y, z]
    base_lin_vel_start = policy_dim
    obs[:, base_lin_vel_start : base_lin_vel_start + 3] = obs[
        :, base_lin_vel_start : base_lin_vel_start + 3
    ] * obs.new_tensor([1.0, -1.0, 1.0])

    foot_height_start = policy_dim + 3
    foot_air_time_start = foot_height_start + 2
    foot_contact_start = foot_air_time_start + 2
    foot_contact_forces_start = foot_contact_start + 2

    # foot height
    obs[:, [foot_height_start, foot_height_start + 1]] = obs[
        :, [foot_height_start + 1, foot_height_start]
    ]
    # foot air time
    obs[:, [foot_air_time_start, foot_air_time_start + 1]] = obs[
        :, [foot_air_time_start + 1, foot_air_time_start]
    ]
    # foot contact
    obs[:, [foot_contact_start, foot_contact_start + 1]] = obs[
        :, [foot_contact_start + 1, foot_contact_start]
    ]
    # foot contact forces
    obs[
        :,
        [
            foot_contact_forces_start,
            foot_contact_forces_start + 1,
            foot_contact_forces_start + 2,
            foot_contact_forces_start + 3,
            foot_contact_forces_start + 4,
            foot_contact_forces_start + 5,
        ],
    ] = obs[
        :,
        [
            foot_contact_forces_start + 3,
            foot_contact_forces_start + 4,
            foot_contact_forces_start + 5,
            foot_contact_forces_start,
            foot_contact_forces_start + 1,
            foot_contact_forces_start + 2,
        ],
    ] * obs.new_tensor([1.0, -1.0, 1.0, 1.0, -1.0, 1.0])

    return obs


def _switch_k1_joints_left_right(
    joints: torch.Tensor,
    inverted_indices: tuple[int, ...] = K1_INVERTED_JOINT_INDICES,
) -> torch.Tensor:
    """Switch left and right joints in the K1 joint tensor.

    Joint order:

    'Head_Yaw' (Inverted), 'Head_Pitch',
    'Left_Shoulder_Pitch', 'Left_Shoulder_Roll' (Inverted), 'Left_Elbow_Pitch', 'Left_Elbow_Yaw' (Inverted),
    'Right_Shoulder_Pitch', 'Right_Shoulder_Roll' (Inverted), 'Right_Elbow_Pitch', 'Right_Elbow_Yaw' (Inverted),
    'Left_Hip_Pitch', 'Left_Hip_Roll' (Inverted), 'Left_Hip_Yaw' (Inverted), 'Left_Knee_Pitch', 'Left_Ankle_Pitch', 'Left_Ankle_Roll' (Inverted),
    'Right_Hip_Pitch', 'Right_Hip_Roll' (Inverted), 'Right_Hip_Yaw' (Inverted), 'Right_Knee_Pitch', 'Right_Ankle_Pitch', 'Right_Ankle_Roll' (Inverted)

    Joints marked as "Inverted" need to have their sign flipped when calculating the left-right symmetry.

    Args:
        joint_tensor (torch.Tensor): The joint tensor of shape (..., 22).
    """
    if joints.shape[1] != K1_JOINT_DIM:
        raise ValueError(
            f"Unsupported joint tensor dim: {joints.shape[1]}. Expected {K1_JOINT_DIM}."
        )
    joints_flipped = torch.zeros_like(joints)

    # Head joints
    joints_flipped[:, :2] = joints[:, :2]
    # Shoulders and Elbows
    joints_flipped[:, 2:6] = joints[:, 6:10]
    joints_flipped[:, 6:10] = joints[:, 2:6]
    # Hips, Knees, Ankles
    joints_flipped[:, 10:16] = joints[:, 16:22]
    joints_flipped[:, 16:22] = joints[:, 10:16]

    joints_flipped[:, list(inverted_indices)] = -joints_flipped[
        :, list(inverted_indices)
    ]

    return joints_flipped


flip_k1_parallel_action_left_right = partial(
    flip_k1_action_left_right,
    inverted_indices=K1_PARALLEL_INVERTED_JOINT_INDICES,
)
flip_k1_parallel_policy_obs_left_right = partial(
    flip_k1_policy_obs_left_right,
    inverted_indices=K1_PARALLEL_INVERTED_JOINT_INDICES,
)
flip_k1_parallel_critic_obs_left_right = partial(
    flip_k1_critic_obs_left_right,
    inverted_indices=K1_PARALLEL_INVERTED_JOINT_INDICES,
)
