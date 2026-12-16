"""Episode-fixed kick commands and one-attempt outcome tracking."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import euler_xyz_from_quat, wrap_to_pi

from booster_mjlab.environment.ball.sphere import BALL_RADIUS

if TYPE_CHECKING:
    import viser
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.viewer.debug_visualizer import DebugVisualizer

KICK_CURRICULUM_STEPS = 240_000
KICK_STAGE_STEPS = (0, 60_000, 120_000, 240_000)
_CONTACT_THRESHOLD = 1.0
_MEASUREMENT_SAMPLES = 5
_MEASUREMENT_TIME = 0.1
_MAX_INITIAL_CONTACT_TIME = 0.2
_STRIKE_PHASE_HALF_WIDTH = 0.1

_DISTANCE_RANGES = ((0.35, 0.75), (0.35, 2.0), (0.35, 4.0), (0.35, 5.0))
_BALL_BEARING_HALFWIDTHS = (10.0, 45.0, 90.0, 180.0)
_SHOT_OFFSET_HALFWIDTHS = (15.0, 45.0, 90.0, 180.0)
_SPEED_RANGES = ((0.5, 1.5), (0.5, 3.0), (0.5, 4.0), (0.5, 5.0))


def kick_progress(env: ManagerBasedRlEnv) -> float:
    """Return continuous absolute curriculum progress in ``[0, 1]``."""
    return min(max(env.common_step_counter / KICK_CURRICULUM_STEPS, 0.0), 1.0)


def stage_ranges(
    env: ManagerBasedRlEnv,
) -> tuple[tuple[float, float], float, float, tuple[float, float]]:
    """Return continuously interpolated sampling ranges at the current milestone."""
    step = max(env.common_step_counter, 0)
    if step >= KICK_STAGE_STEPS[-1]:
        stage = len(KICK_STAGE_STEPS) - 1
        fraction = 0.0
    else:
        stage = next(
            index for index, end in enumerate(KICK_STAGE_STEPS[1:]) if step < end
        )
        start, end = KICK_STAGE_STEPS[stage : stage + 2]
        fraction = (step - start) / (end - start)

    next_stage = min(stage + 1, len(KICK_STAGE_STEPS) - 1)

    def interpolate(low: float, high: float) -> float:
        return low + fraction * (high - low)

    def interpolate_range(
        low: tuple[float, float], high: tuple[float, float]
    ) -> tuple[float, float]:
        return interpolate(low[0], high[0]), interpolate(low[1], high[1])

    return (
        interpolate_range(_DISTANCE_RANGES[stage], _DISTANCE_RANGES[next_stage]),
        math.radians(
            interpolate(
                _BALL_BEARING_HALFWIDTHS[stage],
                _BALL_BEARING_HALFWIDTHS[next_stage],
            )
        ),
        math.radians(
            interpolate(
                _SHOT_OFFSET_HALFWIDTHS[stage],
                _SHOT_OFFSET_HALFWIDTHS[next_stage],
            )
        ),
        interpolate_range(_SPEED_RANGES[stage], _SPEED_RANGES[next_stage]),
    )


def _sensor_contacts(sensor: Any, *, history: bool) -> tuple[torch.Tensor, list[str]]:
    """Return thresholded contacts as [env, primary, (history)] bool."""
    force = sensor.data.force_history if history else sensor.data.force
    if force is None:
        if history and sensor.data.force is not None:
            force = sensor.data.force.unsqueeze(2)
        else:
            raise RuntimeError(f"Contact sensor '{sensor.cfg.name}' has no force data")
    if history:
        force = force.reshape(force.shape[0], -1, force.shape[-2], 3)
        contact = force.square().sum(dim=-1) > _CONTACT_THRESHOLD**2
    else:
        force = force.reshape(force.shape[0], -1, 3)
        contact = force.square().sum(dim=-1) > _CONTACT_THRESHOLD**2

    names = list(getattr(sensor, "primary_names", ()))
    primary_count = len(names)
    if primary_count and contact.shape[1] % primary_count == 0:
        slots = contact.shape[1] // primary_count
        shape = (contact.shape[0], primary_count, slots, *contact.shape[2:])
        contact = contact.reshape(shape).any(dim=2)
    else:
        names = [str(index) for index in range(contact.shape[1])]
    return contact, names


def _foot_contacts(sensor: Any, *, history: bool) -> torch.Tensor:
    contact, names = _sensor_contacts(sensor, history=history)
    trailing = contact.shape[2:]
    pair = torch.zeros(
        (contact.shape[0], 2, *trailing), dtype=torch.bool, device=contact.device
    )
    lower_names = [name.lower() for name in names]
    side_indices = (
        [index for index, name in enumerate(lower_names) if "left" in name],
        [index for index, name in enumerate(lower_names) if "right" in name],
    )
    for side, indices in enumerate(side_indices):
        if indices:
            pair[:, side] = contact[:, indices].any(dim=1)
        elif contact.shape[1] > side:
            pair[:, side] = contact[:, side]
    return pair


def _any_contacts(sensor: Any, *, history: bool) -> torch.Tensor:
    contact, _ = _sensor_contacts(sensor, history=history)
    return contact.any(dim=1)


def contact_state(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Return current [left foot, right foot, nonfoot] ball contact flags."""
    feet = _foot_contacts(env.scene["foot_ball_contact"], history=False)
    leg = _any_contacts(env.scene["leg_ball_contact"], history=False)
    forbidden = _any_contacts(env.scene["forbidden_ball_contact"], history=False)
    return torch.stack((feet[:, 0], feet[:, 1], leg | forbidden), dim=-1).float()


def forbidden_contact(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Catch a forbidden robot-ball contact in any physics substep this policy step."""
    return _any_contacts(env.scene["forbidden_ball_contact"], history=True).any(dim=-1)


def get_kick(env: ManagerBasedRlEnv) -> KickCommand:
    """Return the kick command after consuming the current policy step once."""
    command = env.command_manager.get_term("kick")
    command.update_tracking()
    # Tracking may run in the first termination term, before other failures resolve.
    manager = getattr(env, "termination_manager", None)
    if manager is not None:
        command.outcome_pulse &= ~manager.terminated
    return command


class KickCommand(CommandTerm):
    """World-fixed kick request with a single-strike measurement tracker."""

    cfg: KickCommandCfg

    def __init__(self, cfg: KickCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.ball = env.scene["ball"]

        self._command = torch.zeros((self.num_envs, 3), device=self.device)
        self.direction_w = torch.zeros((self.num_envs, 2), device=self.device)
        self.requested_speed = torch.zeros(self.num_envs, device=self.device)
        self.has_ball_contact = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.has_foot_contact = torch.zeros_like(self.has_ball_contact)
        self.invalid_attempt = torch.zeros_like(self.has_ball_contact)
        self.time_since_hit = torch.full((self.num_envs,), -1.0, device=self.device)
        self.time_since_contact = torch.full_like(self.time_since_hit, -1.0)
        self.measurement_elapsed = torch.full_like(self.time_since_hit, -1.0)
        self.mean_velocity_w = torch.zeros((self.num_envs, 2), device=self.device)
        self.outcome_quality = torch.zeros(self.num_envs, device=self.device)
        self.outcome_pulse = torch.zeros_like(self.has_ball_contact)
        self.stance_distance = torch.zeros(self.num_envs, device=self.device)
        self.heading_error = torch.zeros_like(self.stance_distance)
        self.approach_rate = torch.zeros_like(self.stance_distance)
        self.measurement_complete = torch.zeros_like(self.has_ball_contact)

        self._hit_step = torch.full(
            (self.num_envs,), -1, dtype=torch.long, device=self.device
        )
        self._hit_contact_substep = torch.full_like(self._hit_step, -1)
        self._last_foot_contact_substep = torch.full_like(self._hit_step, -1)
        self._first_contact_step = torch.full_like(self._hit_step, -1)
        self._separation_step = torch.full_like(self._hit_step, -1)
        self._last_update_step = torch.full_like(self._hit_step, -1)
        self._sample_count = torch.zeros_like(self._hit_step)
        self._velocity_sum = torch.zeros(
            (self.num_envs, 2), dtype=torch.float64, device=self.device
        )
        self._ground_score_sum = torch.zeros(
            self.num_envs, dtype=torch.float64, device=self.device
        )
        self._height_score_sum = torch.zeros_like(self._ground_score_sum)
        self._raw_outcome_quality = torch.zeros_like(self.outcome_quality)
        self._strike_timing_score = torch.zeros_like(self.outcome_quality)
        self._outcome_resolved = torch.zeros_like(self.has_ball_contact)
        self._previous_phi = torch.zeros_like(self.stance_distance)
        self._approach_initialized = torch.zeros_like(self.has_ball_contact)
        self._last_update_tick: tuple[int, int] | None = None
        self._gui_overrides: dict[int, tuple[float, float]] = {}

    @property
    def command(self) -> torch.Tensor:
        self._update_command(None)
        return self._command

    def _robot_pose(self) -> torch.Tensor:
        return self._env.sim.data.qpos[:, self.robot.indexing.free_joint_q_adr]

    def _ball_pose(self) -> torch.Tensor:
        return self._env.sim.data.qpos[:, self.ball.indexing.free_joint_q_adr]

    def _ball_velocity(self) -> torch.Tensor:
        return self._env.sim.data.qvel[:, self.ball.indexing.free_joint_v_adr]

    @staticmethod
    def _heading(pose: torch.Tensor) -> torch.Tensor:
        return euler_xyz_from_quat(pose[:, 3:7])[2]

    def _resample(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        self.time_left[env_ids] = math.inf
        self._resample_command(env_ids)
        self.command_counter[env_ids] += 1

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        count = len(env_ids)
        distance_range, bearing_halfwidth, offset_halfwidth, speed_range = stage_ranges(
            self._env
        )
        robot_pose = self._robot_pose()[env_ids]
        robot_heading = self._heading(robot_pose)
        distance = torch.empty(count, device=self.device).uniform_(*distance_range)
        bearing = torch.empty(count, device=self.device).uniform_(
            -bearing_halfwidth, bearing_halfwidth
        )
        randomize = getattr(self._env, "_play_randomization_enabled", True)
        if not randomize:
            distance.fill_(sum(distance_range) / 2)
            bearing.zero_()
        ball_angle = robot_heading + bearing
        shot_offset = torch.empty(count, device=self.device).uniform_(
            -offset_halfwidth, offset_halfwidth
        )
        if not randomize:
            shot_offset.zero_()
        shot_angle = ball_angle + shot_offset
        speed = torch.empty(count, device=self.device).uniform_(*speed_range)
        if not randomize:
            speed.fill_(sum(speed_range) / 2)

        overrides = self._gui_overrides
        if overrides:
            for index in env_ids.tolist():
                if index not in overrides:
                    continue
                speed_value, angle_value = overrides[index]
                speed[index == env_ids] = speed_value
                shot_angle[index == env_ids] = angle_value

        self.direction_w[env_ids] = torch.stack(
            (shot_angle.cos(), shot_angle.sin()), dim=-1
        )
        self.requested_speed[env_ids] = speed

        ball_state = torch.zeros((count, 13), device=self.device)
        ball_state[:, 0] = robot_pose[:, 0] + distance * ball_angle.cos()
        ball_state[:, 1] = robot_pose[:, 1] + distance * ball_angle.sin()
        ball_state[:, 2] = self._env.scene.env_origins[env_ids, 2] + BALL_RADIUS + 0.001
        ball_state[:, 3] = 1.0
        self.ball.write_root_state_to_sim(ball_state, env_ids=env_ids)

        self.has_ball_contact[env_ids] = False
        self.has_foot_contact[env_ids] = False
        self.invalid_attempt[env_ids] = False
        self.time_since_hit[env_ids] = -1.0
        self.time_since_contact[env_ids] = -1.0
        self.measurement_elapsed[env_ids] = -1.0
        self.mean_velocity_w[env_ids] = 0.0
        self.outcome_quality[env_ids] = 0.0
        self.outcome_pulse[env_ids] = False
        self.measurement_complete[env_ids] = False
        self._hit_step[env_ids] = -1
        self._first_contact_step[env_ids] = -1
        self._hit_contact_substep[env_ids] = -1
        self._last_foot_contact_substep[env_ids] = -1
        self._separation_step[env_ids] = -1
        self._sample_count[env_ids] = 0
        self._velocity_sum[env_ids] = 0.0
        self._ground_score_sum[env_ids] = 0.0
        self._height_score_sum[env_ids] = 0.0
        self._raw_outcome_quality[env_ids] = 0.0
        self._strike_timing_score[env_ids] = 0.0
        self._outcome_resolved[env_ids] = False
        self._approach_initialized[env_ids] = False
        # _reset_idx clears episode_length_buf after command.reset().
        self._last_update_step[env_ids] = 0
        self._cache_approach(env_ids, advance=False)
        self._update_command(env_ids)

    def _update_metrics(self) -> None:
        pass

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        heading = self._heading(self._robot_pose()[ids])
        direction = self.direction_w[ids]
        c, s = heading.cos(), heading.sin()
        self._command[ids, 0] = c * direction[:, 0] + s * direction[:, 1]
        self._command[ids, 1] = -s * direction[:, 0] + c * direction[:, 1]
        # The behavior controller must issue the same recovery request at deployment.
        # Keep requested_speed latched separately for launch-quality scoring.
        recover = (self._separation_step[ids] >= 0) | self.invalid_attempt[ids]
        self._command[ids, 2] = torch.where(recover, 0.0, self.requested_speed[ids])

    def _cache_approach(self, env_ids: torch.Tensor, *, advance: bool) -> None:
        robot_pose = self._robot_pose()[env_ids]
        ball_xy = self._ball_pose()[env_ids, :2]
        direction = self.direction_w[env_ids]
        perpendicular = torch.stack((-direction[:, 1], direction[:, 0]), dim=-1)
        stance_center = ball_xy - 0.35 * direction
        stances = torch.stack(
            (
                stance_center + 0.06 * perpendicular,
                stance_center - 0.06 * perpendicular,
            ),
            dim=1,
        )
        distance = torch.linalg.vector_norm(
            robot_pose[:, None, :2] - stances, dim=-1
        ).amin(dim=1)
        requested_heading = torch.atan2(direction[:, 1], direction[:, 0])
        heading_error = wrap_to_pi(requested_heading - self._heading(robot_pose)).abs()
        phi = -(distance + 0.25 * heading_error)

        self.stance_distance[env_ids] = distance
        self.heading_error[env_ids] = heading_error
        if advance:
            initialized = self._approach_initialized[env_ids]
            active = ~self.has_ball_contact[env_ids] & (
                self.requested_speed[env_ids] > 0
            )
            rate = ((phi - self._previous_phi[env_ids]) / self._env.step_dt).clamp(
                -1.0, 1.0
            )
            self.approach_rate[env_ids] = torch.where(initialized & active, rate, 0.0)
            self._approach_initialized[env_ids] = True
        else:
            self.approach_rate[env_ids] = 0.0
        self._previous_phi[env_ids] = phi

    def _contact_histories(
        self, env_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feet = _foot_contacts(self._env.scene["foot_ball_contact"], history=True)[
            env_ids
        ]
        leg = _any_contacts(self._env.scene["leg_ball_contact"], history=True)[env_ids]
        forbidden = _any_contacts(
            self._env.scene["forbidden_ball_contact"], history=True
        )[env_ids]
        # ContactSensor stores newest first; event logic consumes oldest first.
        return (
            feet.flip(dims=(-1,)),
            leg.flip(dims=(-1,)),
            forbidden.flip(dims=(-1,)),
        )

    def _update_measurement(self, env_ids: torch.Tensor, step: torch.Tensor) -> None:
        separation_step = self._separation_step[env_ids]
        separated = separation_step >= 0
        elapsed = (step - separation_step).clamp(min=0).float() * self._env.step_dt
        self.measurement_elapsed[env_ids] = torch.where(
            separated, elapsed.clamp(max=_MEASUREMENT_TIME), -1.0
        )
        sample = (
            separated
            & (step > separation_step)
            & (self._sample_count[env_ids] < _MEASUREMENT_SAMPLES)
        )
        velocity = self._ball_velocity()[env_ids]
        ball_height = (
            self._ball_pose()[env_ids, 2] - self._env.scene.env_origins[env_ids, 2]
        )
        robot_height = (
            self._robot_pose()[env_ids, 2] - self._env.scene.env_origins[env_ids, 2]
        )
        ground_score = torch.exp(
            -(
                ((ball_height - BALL_RADIUS).clamp_min(0.0) / 0.1).square()
                + velocity[:, 2].square()
            )
        )
        height_score = ((robot_height - 0.4) / 0.1).clamp(0.0, 1.0)
        self._velocity_sum[env_ids] += torch.where(
            sample[:, None], velocity[:, :2].double(), 0.0
        )
        self._ground_score_sum[env_ids] += torch.where(
            sample, ground_score.double(), 0.0
        )
        self._height_score_sum[env_ids] += torch.where(
            sample, height_score.double(), 0.0
        )
        self._sample_count[env_ids] += sample.long()
        count = self._sample_count[env_ids].double()
        mean_velocity = (
            self._velocity_sum[env_ids] / count.clamp_min(1.0)[:, None]
        ).float()
        self.mean_velocity_w[env_ids] = torch.where(
            (count > 0)[:, None], mean_velocity, self.mean_velocity_w[env_ids]
        )

        completed = self._sample_count[env_ids] >= _MEASUREMENT_SAMPLES
        newly_completed = completed & ~self.measurement_complete[env_ids]
        self.measurement_complete[env_ids] |= completed
        self._score_measurement(env_ids, newly_completed)

    def _score_measurement(self, env_ids: torch.Tensor, update: torch.Tensor) -> None:
        outgoing = self.mean_velocity_w[env_ids]
        speed = torch.linalg.vector_norm(outgoing, dim=-1)
        cosine = (outgoing * self.direction_w[env_ids]).sum(dim=-1) / speed.clamp_min(
            1.0e-8
        )
        angle = torch.acos(cosine.clamp(-1.0, 1.0))
        progress = kick_progress(self._env)
        sigma_theta = math.radians(30.0 - 20.0 * progress)
        direction_score = torch.exp(-(angle / sigma_theta).square())
        direction_score *= speed >= 0.05

        target = self.requested_speed[env_ids]
        low = target - torch.maximum(target * 0.1, target.new_full(target.shape, 0.1))
        high = target + torch.maximum(target * 0.2, target.new_full(target.shape, 0.1))
        speed_error = torch.where(
            speed < low,
            low - speed,
            torch.where(speed > high, speed - high, torch.zeros_like(speed)),
        )
        sigma_speed = torch.maximum(
            (0.5 - 0.3 * progress) * target,
            target.new_full(target.shape, 0.1),
        )
        speed_score = torch.exp(-(speed_error / sigma_speed).square())
        count = self._sample_count[env_ids].double().clamp_min(1.0)
        ground_score = (self._ground_score_sum[env_ids] / count).float()
        height_score = (self._height_score_sum[env_ids] / count).float()
        quality = (direction_score * speed_score * ground_score * height_score).clamp(
            0.0, 1.0
        )
        self._raw_outcome_quality[env_ids] = torch.where(
            update, quality, self._raw_outcome_quality[env_ids]
        )

    def update_tracking(self) -> None:
        """Consume contact, geometry, measurement, and payout state once per step."""
        tick = (self._env._sim_step_counter, self._env.common_step_counter)
        if tick == self._last_update_tick:
            return
        steps = self._env.episode_length_buf
        env_ids = (self._last_update_step != steps).nonzero().flatten()
        if len(env_ids) == 0:
            self._last_update_tick = tick
            return

        step = steps[env_ids]
        self.outcome_pulse[env_ids] = False
        feet, leg, forbidden = self._contact_histories(env_ids)
        foot_by_substep = feet.any(dim=1)
        foot_any = foot_by_substep.any(dim=1)
        leg_any = leg.any(dim=1)
        forbidden_any = forbidden.any(dim=1)
        any_contact = foot_any | leg_any | forbidden_any
        first_touch = any_contact & ~self.has_ball_contact[env_ids]
        contact_step = torch.where(first_touch, step, self._first_contact_step[env_ids])
        self._first_contact_step[env_ids] = contact_step
        self.time_since_contact[env_ids] = torch.where(
            contact_step >= 0, (step - contact_step).float() * self._env.step_dt, -1.0
        )
        self.has_ball_contact[env_ids] |= any_contact
        self.has_foot_contact[env_ids] |= foot_any

        pending = ~self._outcome_resolved[env_ids]
        self.invalid_attempt[env_ids] |= pending & (leg_any | forbidden_any)
        already_separated = self._separation_step[env_ids] >= 0
        self.invalid_attempt[env_ids] |= pending & already_separated & foot_any

        first_hit = (self._hit_step[env_ids] < 0) & foot_any
        hit_step = torch.where(first_hit, step, self._hit_step[env_ids])
        self._hit_step[env_ids] = hit_step
        hit = hit_step >= 0
        hit_age = (step - hit_step).clamp(min=0).float() * self._env.step_dt
        self.time_since_hit[env_ids] = torch.where(hit, hit_age, -1.0)

        history_length = foot_by_substep.shape[1]
        substep_indices = torch.arange(history_length, device=self.device)
        first_contact = foot_by_substep.float().argmax(dim=1)
        # Use the current policy-step phase, but only the earliest touching feet.
        # Averaging simultaneous first contacts preserves left/right symmetry.
        first_feet = feet.gather(
            2, first_contact[:, None, None].expand(-1, 2, 1)
        ).squeeze(-1)
        phase = self._env.action_manager.get_term("gait_frequency").phase[env_ids]
        phase_distance = (
            (phase - phase.new_tensor((0.25, 0.75)) + 0.5).remainder(1.0) - 0.5
        ).abs()
        phase_score = torch.where(
            phase_distance < _STRIKE_PHASE_HALF_WIDTH,
            torch.cos(
                math.pi * phase_distance / (2.0 * _STRIKE_PHASE_HALF_WIDTH)
            ).square(),
            0.0,
        )
        timing_score = (phase_score * first_feet).sum(dim=1) / first_feet.sum(
            dim=1
        ).clamp_min(1)
        self._strike_timing_score[env_ids] = torch.where(
            first_hit, timing_score, self._strike_timing_score[env_ids]
        )
        last_contact = (foot_by_substep.long() * substep_indices).amax(dim=1)
        policy_start_substep = (step - 1) * history_length
        first_contact = policy_start_substep + first_contact
        last_contact = policy_start_substep + last_contact
        self._hit_contact_substep[env_ids] = torch.where(
            first_hit, first_contact, self._hit_contact_substep[env_ids]
        )

        awaiting_separation = hit & (self._separation_step[env_ids] < 0)
        update_last_contact = awaiting_separation & foot_any
        self._last_foot_contact_substep[env_ids] = torch.where(
            update_last_contact,
            last_contact,
            self._last_foot_contact_substep[env_ids],
        )
        contact_duration = (
            self._last_foot_contact_substep[env_ids]
            - self._hit_contact_substep[env_ids]
            + 1
        ).clamp(min=0).float() * (self._env.step_dt / history_length)
        self.invalid_attempt[env_ids] |= (
            pending
            & awaiting_separation
            & (contact_duration > _MAX_INITIAL_CONTACT_TIME)
        )
        full_clear_step = awaiting_separation & ~foot_any
        self._separation_step[env_ids] = torch.where(
            full_clear_step, step, self._separation_step[env_ids]
        )

        self._cache_approach(env_ids, advance=True)
        self._update_measurement(env_ids, step)
        self.outcome_quality[env_ids] = torch.where(
            self.invalid_attempt[env_ids],
            0.0,
            self._raw_outcome_quality[env_ids]
            * (1.0 + 0.25 * self._strike_timing_score[env_ids]),
        )

        terminated = torch.zeros_like(hit)
        termination_manager = getattr(self._env, "termination_manager", None)
        if termination_manager is not None:
            terminated = termination_manager.terminated[env_ids]
        ready = (
            hit
            & (self.requested_speed[env_ids] > 0)
            & self.measurement_complete[env_ids]
            & ~self._outcome_resolved[env_ids]
        )
        self.outcome_pulse[env_ids] = (
            ready & ~self.invalid_attempt[env_ids] & ~terminated
        )
        self._outcome_resolved[env_ids] |= ready
        self._last_update_step[env_ids] = step
        self._last_update_tick = tick

    def create_gui(
        self,
        name: str,
        server: viser.ViserServer,
        get_env_idx: Callable[[], int],
        on_change: Callable[[], None] | None = None,
        request_action: Callable[[str, Any], None] | None = None,
    ) -> None:
        del name, get_env_idx, on_change
        with server.gui.add_folder("Kick command"):
            speed = server.gui.add_slider(
                "Speed (m/s)", min=0.0, max=5.0, step=0.1, initial_value=2.0
            )
            direction = server.gui.add_slider(
                "World direction (degrees)",
                min=-180,
                max=180,
                step=5,
                initial_value=0,
            )
            apply = server.gui.add_button(
                "Apply & reset all", disabled=request_action is None
            )

            @apply.on_click
            def _(_event) -> None:
                if request_action is None:
                    return
                selection = (speed.value, math.radians(direction.value))
                self._gui_overrides = dict.fromkeys(range(self.num_envs), selection)
                request_action("CUSTOM", {"type": "gui_reset", "all_envs": True})

    def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
        env_ids = list(visualizer.get_env_indices(self.num_envs))
        if not env_ids:
            return
        positions = self.ball.data.root_link_pos_w[env_ids].detach().cpu().numpy()
        directions = self.direction_w[env_ids].detach().cpu().numpy()
        for env_id, start, direction in zip(
            env_ids, positions, directions, strict=True
        ):
            end = start.copy()
            end[:2] += 0.75 * direction
            visualizer.add_arrow(
                start,
                end,
                color=(1.0, 0.5, 0.0, 0.9),
                label=f"kick_command_{env_id}",
            )


@dataclass(kw_only=True)
class KickCommandCfg(CommandTermCfg):
    resampling_time_range: tuple[float, float] = field(
        default=(math.inf, math.inf), init=False
    )

    def build(self, env: ManagerBasedRlEnv) -> KickCommand:
        return KickCommand(self, env)
