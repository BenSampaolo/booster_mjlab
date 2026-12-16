from __future__ import annotations

from functools import partial

from rsl_rl.env import VecEnv
from tensordict import TensorDict

import torch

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
POLICY_DIM_NO_BASE_LIN_VEL = 75
GAIT_POLICY_DIM = 79
GAIT_ACTION_DIM = 23
HEADLESS_POLICY_DIM = 73
HEADLESS_JOINT_DIM = 20
HEADLESS_ACTION_DIM = 21
LEG_JOINT_DIM = 12
LEG_ACTION_DIM = 13
EXTERNAL_ARMS_POLICY_DIM = 65
ARM_TAKEOVER_POLICY_DIM = 74
CRITIC_EXTRA_DIM = 15
POLICY_LAYOUTS = {
    POLICY_DIM_NO_BASE_LIN_VEL: (K1_JOINT_DIM, K1_ACTION_DIM),
    GAIT_POLICY_DIM: (K1_JOINT_DIM, GAIT_ACTION_DIM),
    HEADLESS_POLICY_DIM: (HEADLESS_JOINT_DIM, HEADLESS_ACTION_DIM),
    EXTERNAL_ARMS_POLICY_DIM: (HEADLESS_JOINT_DIM, LEG_ACTION_DIM),
    ARM_TAKEOVER_POLICY_DIM: (HEADLESS_JOINT_DIM, HEADLESS_ACTION_DIM),
    # Motor-only layouts drop one previous action and three gait observations.
    HEADLESS_POLICY_DIM - 4: (HEADLESS_JOINT_DIM, HEADLESS_JOINT_DIM),
    EXTERNAL_ARMS_POLICY_DIM - 4: (HEADLESS_JOINT_DIM, LEG_JOINT_DIM),
    ARM_TAKEOVER_POLICY_DIM - 4: (HEADLESS_JOINT_DIM, HEADLESS_JOINT_DIM),
}
GAIT_ACTION_DIMS = (GAIT_ACTION_DIM, HEADLESS_ACTION_DIM, LEG_ACTION_DIM)
SUPPORTED_ACTION_DIMS = tuple(dict.fromkeys(action_dim for _, action_dim in POLICY_LAYOUTS.values()))


def _augment_symmetries(
    obs: TensorDict | None,
    actions: torch.Tensor | None,
    inverted_indices: tuple[int, ...],
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Apply symmetry augmentations to observations and actions."""

    expected_action_dims = SUPPORTED_ACTION_DIMS
    if obs is not None:
        actor_obs = obs["actor"]
        critic_obs = obs["critic"]
        actor_dim = actor_obs.shape[1]
        critic_dim = critic_obs.shape[1]
        frame_dim = critic_dim - CRITIC_EXTRA_DIM
        if frame_dim not in SUPPORTED_POLICY_FRAME_DIMS:
            raise ValueError(f"Unsupported critic observation dim: {critic_dim}.")
        if actor_dim <= 0 or actor_dim % frame_dim:
            raise ValueError(
                f"Unsupported actor observation dim: {actor_dim}. "
                f"Expected a positive multiple of {frame_dim}."
            )
        expected_action_dims = (POLICY_LAYOUTS[frame_dim][1],)

        n_envs = actor_obs.shape[0]

        # augment the batch size to 2 different symmetries
        actor_aug = torch.zeros(n_envs * 2, actor_obs.shape[1], device=actor_obs.device)
        actor_aug[:n_envs] = actor_obs
        actor_aug[n_envs : 2 * n_envs] = flip_k1_policy_obs_left_right(
            actor_obs, inverted_indices, frame_dim=frame_dim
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
        if actions.shape[1] not in expected_action_dims:
            raise ValueError(
                f"Unsupported action dim: {actions.shape[1]}. "
                f"Expected one of {expected_action_dims}."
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
    if action.shape[1] not in SUPPORTED_ACTION_DIMS:
        raise ValueError(f"Unsupported action dim: {action.shape[1]}.")
    joint_dim = action.shape[1] - int(action.shape[1] in GAIT_ACTION_DIMS)
    action = action.clone()
    # switch left and right joints, leaving the gait-frequency action unchanged
    action[:, :joint_dim] = _switch_k1_joints_left_right(
        action[:, :joint_dim], inverted_indices
    )
    return action


def flip_k1_policy_obs_left_right(
    obs: torch.Tensor,
    inverted_indices: tuple[int, ...] = K1_INVERTED_JOINT_INDICES,
    *,
    frame_dim: int | None = None,
) -> torch.Tensor:
    policy_dim = obs.shape[1]
    if frame_dim is None:
        candidates = [
            dim
            for dim in SUPPORTED_POLICY_FRAME_DIMS
            if policy_dim > 0 and policy_dim % dim == 0
        ]
        # Some widths fit multiple layouts (e.g. 75×79); callers with a critic know which.
        if len(candidates) != 1:
            raise ValueError(
                f"Unsupported or ambiguous policy observation dim: {policy_dim}. "
                "Specify frame_dim for ambiguous histories."
            )
        frame_dim = candidates[0]
    if (
        frame_dim not in SUPPORTED_POLICY_FRAME_DIMS
        or policy_dim <= 0
        or policy_dim % frame_dim
    ):
        raise ValueError(
            f"Policy observation dim {policy_dim} does not fit frame_dim {frame_dim}."
        )
    history_length = policy_dim // frame_dim
    if history_length > 1:
        # mjlab flattens history per term, not as consecutive full frames.
        joint_dim, action_dim = POLICY_LAYOUTS[frame_dim]
        widths = (3, 3, joint_dim, joint_dim, action_dim, 3)
        if action_dim in GAIT_ACTION_DIMS:
            widths += (2, 1)
        if frame_dim in (ARM_TAKEOVER_POLICY_DIM, ARM_TAKEOVER_POLICY_DIM - 4):
            widths += (1,)
        n_envs = obs.shape[0]
        frames = torch.cat(
            [
                term.reshape(n_envs, history_length, width)
                for term, width in zip(
                    obs.split([history_length * w for w in widths], dim=1), widths
                )
            ],
            dim=2,
        )
        mirrored = flip_k1_policy_obs_left_right(
            frames.reshape(-1, frame_dim), inverted_indices
        ).reshape(n_envs, history_length, frame_dim)
        return torch.cat(
            [
                term.reshape(n_envs, history_length * width)
                for term, width in zip(mirrored.split(widths, dim=2), widths)
            ],
            dim=1,
        )

    obs = obs.clone()
    num_linear_obs_blocks = _get_num_linear_obs_blocks(policy_dim)
    if num_linear_obs_blocks is None:
        raise ValueError(
            f"Unsupported policy observation dim: {policy_dim}. "
            f"Expected one of {SUPPORTED_POLICY_FRAME_DIMS}."
        )

    # No leading base linear terms in the current velocity policy layout.
    # Each 3D vector mirrors with [x, y, z] -> [x, -y, z].
    for i in range(num_linear_obs_blocks):
        start = i * 3
        obs[:, start : start + 3] = obs[:, start : start + 3] * obs.new_tensor(
            [1.0, -1.0, 1.0]
        )

    base_offset = num_linear_obs_blocks * 3

    # base ang vel
    obs[:, base_offset : base_offset + 3] = obs[
        :, base_offset : base_offset + 3
    ] * obs.new_tensor([-1.0, 1.0, -1.0])
    # projected gravity
    obs[:, base_offset + 3 : base_offset + 6] = obs[
        :, base_offset + 3 : base_offset + 6
    ] * obs.new_tensor([1.0, -1.0, 1.0])

    joint_dim, action_dim = POLICY_LAYOUTS[policy_dim]
    joint_pos_start = base_offset + 6
    joint_vel_start = joint_pos_start + joint_dim
    last_actions_start = joint_vel_start + joint_dim
    command_start = last_actions_start + action_dim

    # joint pos
    obs[:, joint_pos_start:joint_vel_start] = _switch_k1_joints_left_right(
        obs[:, joint_pos_start:joint_vel_start], inverted_indices
    )
    # joint vel
    obs[:, joint_vel_start:last_actions_start] = _switch_k1_joints_left_right(
        obs[:, joint_vel_start:last_actions_start], inverted_indices
    )
    # last actions
    obs[:, last_actions_start:command_start] = flip_k1_action_left_right(
        obs[:, last_actions_start:command_start], inverted_indices
    )
    # velocity command
    obs[:, command_start : command_start + 3] = obs[
        :, command_start : command_start + 3
    ] * obs.new_tensor([1.0, -1.0, -1.0])

    if action_dim in GAIT_ACTION_DIMS:
        # Swap the feet's gait timing by half a cycle; standing zeros stay zero.
        obs[:, command_start + 3 : command_start + 5] *= -1

    return obs


def flip_k1_critic_obs_left_right(
    obs: torch.Tensor,
    inverted_indices: tuple[int, ...] = K1_INVERTED_JOINT_INDICES,
) -> torch.Tensor:
    obs = obs.clone()
    policy_dim = obs.shape[1] - CRITIC_EXTRA_DIM
    if policy_dim not in SUPPORTED_POLICY_FRAME_DIMS:
        raise ValueError(
            f"Unsupported critic observation dim: {obs.shape[1]}. "
            f"Expected one of {tuple(dim + CRITIC_EXTRA_DIM for dim in SUPPORTED_POLICY_FRAME_DIMS)}."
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


SUPPORTED_POLICY_FRAME_DIMS = tuple(POLICY_LAYOUTS)


def _get_num_linear_obs_blocks(policy_dim: int) -> int | None:
    """Infer number of leading 3D base linear vectors from policy dim.

    Layout is:
    [base_ang_vel(3), projected_gravity(3), joint_pos(20 or 22), joint_vel(20 or 22),
     last_action(12, 13, 20, 21, 22 or 23), command(3), optional gait_phase(2)
     and gait_frequency(1), optional arm_override(1)]
    """
    if policy_dim not in SUPPORTED_POLICY_FRAME_DIMS:
        return None
    return 0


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
        joints (torch.Tensor): Shape (..., 22), (..., 20) without the head,
            or (..., 12) for legs only.
    """
    if joints.shape[1] not in (K1_JOINT_DIM, HEADLESS_JOINT_DIM, LEG_JOINT_DIM):
        raise ValueError(
            f"Unsupported joint tensor dim: {joints.shape[1]}. Expected 12, 20 or 22."
        )
    offset = K1_JOINT_DIM - joints.shape[1]
    joints_flipped = torch.zeros_like(joints)

    # Head joints (absent in body-only and legs-only policies).
    if offset == 0:
        joints_flipped[:, :2] = joints[:, :2]
    # Shoulders and Elbows
    if offset <= 2:
        joints_flipped[:, 2 - offset : 6 - offset] = joints[:, 6 - offset : 10 - offset]
        joints_flipped[:, 6 - offset : 10 - offset] = joints[:, 2 - offset : 6 - offset]
    # Hips, Knees, Ankles
    joints_flipped[:, 10 - offset : 16 - offset] = joints[:, 16 - offset : 22 - offset]
    joints_flipped[:, 16 - offset : 22 - offset] = joints[:, 10 - offset : 16 - offset]

    indices = [index - offset for index in inverted_indices if index >= offset]
    joints_flipped[:, indices] *= -1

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
