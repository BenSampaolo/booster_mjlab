"""Random external arm motion, with optional handover to the walking policy."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from .actions import BodyJointPositionAction, BodyJointPositionActionCfg
from .arm_motion_library import ARM_SPEED_RANGE, ArmMotionLibrary
from .rewards import standing_pose_reward, upper_body_posture_penalty

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.scene_entity_config import SceneEntityCfg

ARM_JOINTS = (r".*_Shoulder_.*", r".*_Elbow_.*")
LEG_JOINTS = (r".*_Hip_.*", r".*_Knee_.*", r".*_Ankle_.*")
ARM_FINAL_SPEED_RANGE = (2.0, 4.0)
ARM_ACCELERATION_LIMIT = 20.0
ARM_CURRICULUM_STEPS = 240_000  # 10,000 iterations at 24 policy steps/iteration.
ARM_REVERSAL_INTERVAL = (0.3, 1.0)
ARM_MAX_REVERSALS = 2
_WAIT, _MOVE, _HOLD, _RETURN = range(4)


def _step_path(
    position: torch.Tensor,
    velocity: torch.Tensor,
    length: torch.Tensor,
    backward: torch.Tensor,
    speed: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance float64 path state, measured in the largest joint displacement."""
    destination = torch.where(backward, 0.0, length)
    distance = (destination - position).abs()
    dv = ARM_ACCELERATION_LIMIT * dt
    # Exact discrete stopping distance: k*v*dt - dv*dt*k*(k-1)/2.
    # The continuous sqrt(2*a*d) bound can overshoot with policy-rate updates.
    k = torch.ceil((torch.sqrt(1.0 + 8.0 * distance / (dv * dt)) - 1.0) / 2.0)
    k = k.clamp_min(1.0)
    stopping_speed = distance / (dt * k) + dv * (k - 1.0) / 2.0
    desired = (destination - position).sign() * torch.minimum(speed, stopping_speed)
    next_velocity = desired.clamp(min=velocity - dv, max=velocity + dv)
    next_position = (position + next_velocity * dt).clamp_min(0.0).minimum(length)
    return next_position, (next_position - position) / dt


@dataclass(kw_only=True)
class ArmControlActionCfg(BodyJointPositionActionCfg):
    intermittent: bool = False
    curriculum_steps: int = ARM_CURRICULUM_STEPS
    # None preserves repeated takeovers; a probability selects one per episode.
    single_takeover_probability: float | None = None

    def build(self, env: "ManagerBasedRlEnv") -> "ArmControlAction":
        return ArmControlAction(self, env)


class ArmControlAction(BodyJointPositionAction):
    cfg: ArmControlActionCfg

    def __init__(self, cfg: ArmControlActionCfg, env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        ids, self.arm_names = self._entity.find_joints(ARM_JOINTS)
        self.arm_ids = torch.tensor(ids, device=self.device)
        self.arm_action_ids = [
            i for i, name in enumerate(self.target_names) if name in self.arm_names
        ]
        robot = self._entity
        hands, _ = robot.find_sites(("left_hand", "right_hand"), preserve_order=True)
        self.library = ArmMotionLibrary(
            env.sim.mj_model,
            robot.indexing.joint_ids[self.arm_ids].cpu().numpy(),
            robot.indexing.joint_ids[self._head_ids].cpu().numpy(),
            robot.indexing.site_ids[hands].cpu().numpy(),
            env.sim.mj_model.key("init_state").qpos,
            robot.data.soft_joint_pos_limits[0, self.arm_ids].cpu().numpy(),
        )
        self._poses = torch.tensor(
            self.library.goals, device=self.device, dtype=robot.data.joint_pos.dtype
        )
        self._neutral = torch.tensor(
            self.library.neutral, device=self.device, dtype=self._poses.dtype
        )
        shape = (self.num_envs, len(ids))
        self._arm_target = torch.zeros(shape, device=self.device)
        self._start = torch.zeros_like(self._arm_target)
        self._end = torch.zeros_like(self._arm_target)
        self._goal = torch.zeros_like(self._arm_target)
        self._phase = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._elapsed = torch.zeros(self.num_envs, device=self.device)
        self._duration = torch.ones_like(self._elapsed)
        # Float32 integration can erode the braking budget during reversals.
        # Keep scalar path state in double precision; joint targets stay float32.
        self._length = torch.zeros_like(self._elapsed, dtype=torch.float64)
        self._position = torch.zeros_like(self._length)
        self._velocity = torch.zeros_like(self._length)
        self._speed = torch.ones_like(self._elapsed)
        self._outward = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._backward = torch.zeros_like(self._outward)
        self._reversals_left = torch.zeros_like(self._phase)
        self._turn_time_left = torch.zeros_like(self._elapsed)
        self.arm_override = torch.full_like(self._outward, not cfg.intermittent)
        self.arm_rate_valid = torch.zeros_like(self.arm_override)
        self._has_action = torch.zeros_like(self.arm_override)

    @property
    def motion_progress(self) -> float:
        return min(max(self._env.common_step_counter / self.cfg.curriculum_steps, 0.0), 1.0)

    @property
    def speed_range(self) -> tuple[float, float]:
        p = self.motion_progress
        low, high = ARM_SPEED_RANGE
        final_low, final_high = ARM_FINAL_SPEED_RANGE
        return low + p * (final_low - low), high + p * (final_high - high)

    def _sample_steps(self, low: float, high: float) -> torch.Tensor:
        # Integer-valued phase clocks avoid accumulated floating-point time drift.
        return torch.ceil(
            torch.empty_like(self._duration).uniform_(low, high) / self._env.step_dt
        )

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        if not getattr(self._env, "_play_randomization_enabled", True):
            override = not self.cfg.intermittent
            self.arm_rate_valid.copy_(
                self._has_action & ~self.arm_override & (not override)
            )
            self.arm_override.fill_(override)
            self._arm_target.copy_(
                self._neutral + self._entity.data.encoder_bias[:, self.arm_ids]
                if override
                else self._processed_actions[:, self.arm_action_ids]
            )
            self._has_action.fill_(True)
            return
        dt = self._env.step_dt
        elapsed = self._elapsed + 1
        due = elapsed >= self._duration
        moving = (self._phase == _MOVE) | (self._phase == _RETURN)
        stopped_at_end = (self._position == self._length) & (self._velocity == 0)
        via_done = moving & ~self._outward & stopped_at_end
        # Finish both requested reversals before leaving the outward segment;
        # after at most two turns it must complete, so handback cannot starve.
        route_done = (
            moving & self._outward & stopped_at_end & (self._reversals_left == 0)
        )
        start_move = due & (self._phase == _WAIT)
        start_hold = route_done & (self._phase == _MOVE)
        finish_hold = due & (self._phase == _HOLD)
        finish_return = route_done & (self._phase == _RETURN)
        returning = finish_hold & self.cfg.intermittent
        begin_route = start_move | returning
        begin_segment = begin_route | via_done
        bias = self._entity.data.encoder_bias[:, self.arm_ids]
        neutral = self._neutral + bias

        choice = torch.randint(len(self._poses), (self.num_envs,), device=self.device)
        goals = self._poses[choice] + bias
        self._goal.copy_(torch.where(start_move[:, None], goals, self._goal))
        if self.cfg.intermittent:
            # Freeze the policy endpoint to make return duration finite. Bridges
            # into/out of the library are intentionally not collision-checked.
            limits = self._entity.data.soft_joint_pos_limits[:, self.arm_ids]
            policy_goal = (
                self._processed_actions[:, self.arm_action_ids] - bias
            ).clamp(min=limits[..., 0], max=limits[..., 1]) + bias
            self._goal.copy_(torch.where(returning[:, None], policy_goal, self._goal))
        self._start.copy_(
            torch.where(
                begin_route[:, None],
                self._arm_target,
                torch.where(via_done[:, None], neutral, self._start),
            )
        )
        self._end.copy_(
            torch.where(
                begin_route[:, None],
                neutral,
                torch.where(via_done[:, None], self._goal, self._end),
            )
        )
        self._length.copy_(
            torch.where(
                begin_segment, (self._end - self._start).abs().amax(1), self._length
            )
        )
        self._position.masked_fill_(begin_segment, 0.0)
        self._velocity.masked_fill_(begin_segment, 0.0)
        speed = torch.empty_like(self._speed).uniform_(*self.speed_range)
        self._speed.copy_(torch.where(begin_route, speed, self._speed))
        self._outward.copy_(torch.where(begin_route, False, self._outward | via_done))
        self._backward &= ~begin_segment

        self._duration.copy_(
            torch.where(
                start_hold,
                self._sample_steps(0.5, 2.0),
                torch.where(
                    finish_hold | finish_return,
                    self._sample_steps(3.0, 8.0),
                    self._duration,
                ),
            )
        )
        if self.cfg.intermittent and self.cfg.single_takeover_probability is not None:
            self._duration.masked_fill_(finish_return, torch.inf)
        self._phase.copy_(
            torch.where(
                start_move,
                _MOVE,
                torch.where(
                    start_hold,
                    _HOLD,
                    torch.where(
                        finish_hold,
                        _RETURN if self.cfg.intermittent else _WAIT,
                        torch.where(finish_return, _WAIT, self._phase),
                    ),
                ),
            )
        )
        self._elapsed.copy_(
            torch.where(
                start_move | start_hold | finish_hold | finish_return, 0.0, elapsed
            )
        )
        selected = (
            (torch.rand_like(self._speed) < self.motion_progress)
            & via_done
            & (self._phase == _MOVE)
        )
        self._reversals_left.copy_(
            torch.where(
                begin_segment, selected.long() * ARM_MAX_REVERSALS, self._reversals_left
            )
        )
        self._turn_time_left.copy_(
            torch.where(
                begin_segment,
                self._sample_steps(*ARM_REVERSAL_INTERVAL),
                self._turn_time_left - 1.0,
            )
        )
        turn = (
            (self._phase == _MOVE)
            & self._outward
            & (self._reversals_left > 0)
            & (self._turn_time_left <= 0)
        )
        self._backward ^= turn
        self._reversals_left -= turn.long()
        self._turn_time_left.copy_(
            torch.where(
                turn, self._sample_steps(*ARM_REVERSAL_INTERVAL), self._turn_time_left
            )
        )

        moving = (self._phase == _MOVE) | (self._phase == _RETURN)
        position, velocity = _step_path(
            self._position,
            self._velocity,
            self._length,
            self._backward,
            self._speed,
            dt,
        )
        self._position.copy_(torch.where(moving, position, self._position))
        self._velocity.copy_(torch.where(moving, velocity, 0.0))
        fraction = (
            (
                self._position
                / self._length.clamp_min(torch.finfo(self._length.dtype).tiny)
            )
            .to(self._arm_target.dtype)
            .clamp(0.0, 1.0)
        )
        target = torch.where(
            moving[:, None],
            torch.lerp(self._start, self._end, fraction[:, None]),
            torch.where(start_hold[:, None], self._goal, self._arm_target),
        )
        if self.cfg.intermittent:
            target = torch.where(
                (self._phase == _WAIT)[:, None],
                self._processed_actions[:, self.arm_action_ids],
                target,
            )
        override = (self._phase != _WAIT) | (not self.cfg.intermittent)
        # Never compare a newly restored policy arm action with an ignored one.
        self.arm_rate_valid.copy_(self._has_action & ~override & ~self.arm_override)
        self.arm_override.copy_(override)
        self._arm_target.copy_(target)
        self._has_action.fill_(True)

    def apply_actions(self) -> None:
        super().apply_actions()
        self._entity.set_joint_position_target(
            self._arm_target - self._entity.data.encoder_bias[:, self.arm_ids],
            joint_ids=self.arm_ids,
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        data = self._entity.data
        current = (data.joint_pos + data.encoder_bias)[ids][:, self.arm_ids]
        self._arm_target[ids] = current
        self._start[ids] = current
        self._end[ids] = current
        self._goal[ids] = current
        self._phase[ids] = _WAIT
        self._elapsed[ids] = 0.0
        self._duration[ids] = self._sample_steps(3.0, 8.0)[ids]
        if self.cfg.intermittent and self.cfg.single_takeover_probability is not None:
            selected = torch.rand_like(self._duration[ids]) < self.cfg.single_takeover_probability
            self._duration[ids] = torch.where(selected, self._duration[ids], torch.inf)
        self._length[ids] = 0.0
        self._position[ids] = 0.0
        self._velocity[ids] = 0.0
        self._speed[ids] = ARM_SPEED_RANGE[0]
        self._outward[ids] = False
        self._backward[ids] = False
        self._reversals_left[ids] = 0
        self._turn_time_left[ids] = 0.0
        self.arm_override[ids] = not self.cfg.intermittent
        self.arm_rate_valid[ids] = False
        self._has_action[ids] = False
        self._entity.set_joint_position_target(
            current - data.encoder_bias[ids][:, self.arm_ids], self.arm_ids, ids
        )


def arm_override(env: "ManagerBasedRlEnv") -> torch.Tensor:
    return env.action_manager.get_term("joint_pos").arm_override[:, None].float()


def arm_aware_action_rate(env: "ManagerBasedRlEnv") -> torch.Tensor:
    term = env.action_manager.get_term("joint_pos")
    count = term.action_dim
    delta = (
        env.action_manager.action[:, :count] - env.action_manager.prev_action[:, :count]
    ).square()
    delta[:, term.arm_action_ids] *= term.arm_rate_valid[:, None]
    return delta.sum(dim=1)


def arm_aware_standing_pose(
    env: "ManagerBasedRlEnv",
    asset_cfg: "SceneEntityCfg",
    leg_asset_cfg: "SceneEntityCfg",
    command_name: str,
    command_threshold: float = 0.05,
) -> torch.Tensor:
    body = standing_pose_reward(env, command_name, command_threshold, asset_cfg)
    legs = standing_pose_reward(env, command_name, command_threshold, leg_asset_cfg)
    return torch.where(
        env.action_manager.get_term("joint_pos").arm_override, legs, body
    )


class ArmAwarePosturePenalty(upper_body_posture_penalty):
    def __call__(self, env: "ManagerBasedRlEnv", **kwargs) -> torch.Tensor:
        cost = super().__call__(env, **kwargs)
        return cost * ~env.action_manager.get_term("joint_pos").arm_override
