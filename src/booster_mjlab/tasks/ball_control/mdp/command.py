"""Episode-fixed ball commands and first-impact outcome measurements."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
    import viser
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.viewer.debug_visualizer import DebugVisualizer


class BallControlCommand(CommandTerm):
    """World-fixed targets exposed in robot yaw axes, plus a contact tracker.

    Call :meth:`update` from rewards/observations after physics. Contact events
    use every physics substep, but impact/separation times are policy-step times.
    The separation step has measurement time zero; subsequent world-XY velocity
    samples are integrated over two seconds, clipping the final sample if needed.
    """

    cfg: BallControlCommandCfg

    def __init__(self, cfg: BallControlCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.ball = env.scene["ball"]
        self._command = torch.zeros((self.num_envs, 3), device=self.device)
        self.target_velocity_w = torch.zeros((self.num_envs, 2), device=self.device)
        self.allow_overspeed = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.is_kick = torch.zeros_like(self.allow_overspeed)
        self.has_ball_contact = torch.zeros_like(self.allow_overspeed)
        self.impact_count = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.time_since_impact = torch.full((self.num_envs,), -1.0, device=self.device)
        self.measurement_time = torch.full_like(self.time_since_impact, -1.0)
        self.incoming_velocity_w = torch.zeros_like(self.target_velocity_w)
        self.outgoing_velocity_w = torch.zeros_like(self.target_velocity_w)
        self.measurement_complete = torch.zeros_like(self.allow_overspeed)
        self.completed_now = torch.zeros_like(self.allow_overspeed)
        self._last_contact = torch.zeros(
            (self.num_envs, 2), dtype=torch.bool, device=self.device
        )
        self._previous_velocity_w = torch.zeros_like(self.target_velocity_w)
        self._impact_step = torch.full_like(self.impact_count, -1)
        self._separation_step = torch.full_like(self.impact_count, -1)
        self._last_update_step = torch.full_like(self.impact_count, -1)
        self._velocity_integral = torch.zeros(
            (self.num_envs, 2), dtype=torch.float64, device=self.device
        )
        self._window_steps = math.ceil(2.0 / env.step_dt)
        self._last_update_tick: tuple[int, int] | None = None
        self._gui_overrides: dict[int, tuple[str, float, float]] = {}

    @property
    def command(self) -> torch.Tensor:
        self._update_command(None)
        return self._command

    def create_gui(
        self,
        name: str,
        server: viser.ViserServer,
        get_env_idx: Callable[[], int],
        on_change: Callable[[], None] | None = None,
        request_action: Callable[[str, Any], None] | None = None,
    ) -> None:
        with server.gui.add_folder("Ball command"):
            mode = server.gui.add_dropdown(
                "Mode",
                options=("Random", "Receive", "Clear", "Pass", "Shoot"),
                initial_value="Random",
            )
            speed = server.gui.add_slider(
                "Kick speed (m/s)",
                min=0.2,
                max=5.0,
                step=0.1,
                initial_value=1.0,
                disabled=True,
            )
            direction = server.gui.add_slider(
                "World direction (degrees)",
                min=-180,
                max=180,
                step=5,
                initial_value=0,
                disabled=True,
            )
            apply = server.gui.add_button(
                "Apply & reset selected", disabled=request_action is None
            )

            @mode.on_update
            def _(_event) -> None:
                speed.disabled = direction.disabled = mode.value not in (
                    "Pass",
                    "Shoot",
                )

            @apply.on_click
            def _(_event) -> None:
                if request_action is None:
                    return
                idx = get_env_idx()
                # Publish one immutable selection; only reset on the simulation
                # thread may change commands or touch simulator tensors.
                self._gui_overrides = {
                    **self._gui_overrides,
                    idx: (mode.value, speed.value, math.radians(direction.value)),
                }
                request_action(
                    "CUSTOM", {"type": "gui_reset", "all_envs": False, "env_idx": idx}
                )

    def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
        ids = list(visualizer.get_env_indices(self.num_envs))
        if not ids:
            return
        positions = self.ball.data.root_link_pos_w[ids].detach().cpu().numpy()
        targets = self.target_velocity_w[ids].detach().cpu().numpy()
        overspeed = self.allow_overspeed[ids].cpu().tolist()
        for idx, start, velocity, shoot in zip(
            ids, positions, targets, overspeed, strict=True
        ):
            speed = math.hypot(*velocity)
            if speed == 0:
                continue
            end = start.copy()
            end[:2] += 0.75 * velocity / speed
            visualizer.add_arrow(
                start,
                end,
                color=(1.0, 0.5, 0.0, 0.9) if shoot else (0.1, 0.6, 1.0, 0.9),
                label=f"ball_command_{idx}",
            )

    def _ball_velocity_w(self) -> torch.Tensor:
        # Free-joint translation is world-frame. Unlike cvel-derived properties,
        # qvel is current immediately after reset writes and at reward time.
        return self._env.sim.data.qvel[:, self.ball.indexing.free_joint_v_adr[:2]]

    def _resample(self, env_ids: torch.Tensor) -> None:
        # CommandTerm's uniform_(inf, inf) is invalid in PyTorch.
        if len(env_ids) == 0:
            return
        self.time_left[env_ids] = math.inf
        self._resample_command(env_ids)
        self.command_counter[env_ids] += 1

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        count = len(env_ids)
        self.is_kick[env_ids] = torch.rand(count, device=self.device) < 0.5
        self.allow_overspeed[env_ids] = torch.rand(count, device=self.device) < 0.5
        progress = min(self._env.common_step_counter / 100_000, 1.0)
        angle = torch.empty(count, device=self.device).uniform_(
            -math.pi * progress, math.pi * progress
        )
        speed = torch.empty(count, device=self.device).uniform_(0.2, 5.0)
        speed *= self.is_kick[env_ids]
        self.target_velocity_w[env_ids] = speed[:, None] * torch.stack(
            (angle.cos(), angle.sin()), dim=-1
        )

        overrides = self._gui_overrides
        if overrides:
            for idx in env_ids.tolist():
                mode, speed, angle = overrides.get(idx, ("Random", 0.0, 0.0))
                if mode == "Random":
                    continue
                kick = mode in ("Pass", "Shoot")
                self.is_kick[idx] = kick
                self.allow_overspeed[idx] = mode in ("Clear", "Shoot")
                self.target_velocity_w[idx, 0] = (
                    speed * math.cos(angle) if kick else 0.0
                )
                self.target_velocity_w[idx, 1] = (
                    speed * math.sin(angle) if kick else 0.0
                )

        kick_ids = env_ids[self.is_kick[env_ids]]
        self.ball.write_root_link_velocity_to_sim(
            torch.zeros((len(kick_ids), 6), device=self.device), env_ids=kick_ids
        )
        self.impact_count[env_ids] = 0
        self.has_ball_contact[env_ids] = False
        self.time_since_impact[env_ids] = -1.0
        self.measurement_time[env_ids] = -1.0
        self.incoming_velocity_w[env_ids] = 0.0
        self.outgoing_velocity_w[env_ids] = 0.0
        self.measurement_complete[env_ids] = False
        self.completed_now[env_ids] = False
        self._last_contact[env_ids] = False
        self._previous_velocity_w[env_ids] = self._ball_velocity_w()[env_ids]
        self._impact_step[env_ids] = -1
        self._separation_step[env_ids] = -1
        self._velocity_integral[env_ids] = 0.0
        # _reset_idx clears episode_length_buf after command.reset(), so do not
        # stamp its still-terminal value. Reset observations must consume nothing.
        self._last_update_step[env_ids] = 0
        self._update_command(env_ids)

    def _update_metrics(self) -> None:
        pass

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        yaw = self.robot.data.heading_w[ids]
        velocity = self.target_velocity_w[ids]
        c, s = yaw.cos(), yaw.sin()
        self._command[ids, 0] = c * velocity[:, 0] + s * velocity[:, 1]
        self._command[ids, 1] = -s * velocity[:, 0] + c * velocity[:, 1]
        self._command[ids, 2] = self.allow_overspeed[ids].float()

    def update(self) -> None:
        """Consume this policy step once per environment, even across resets."""
        # Python counters avoid repeating CUDA-synchronizing nonzero() for every
        # reward/metric/observation read. Physics still advances when play freezes
        # the curriculum; common_step_counter distinguishes pre/post-step reads.
        tick = (self._env._sim_step_counter, self._env.common_step_counter)
        if tick == self._last_update_tick:
            return
        steps = self._env.episode_length_buf
        ids = (self._last_update_step != steps).nonzero().flatten()
        if len(ids) == 0:
            self._last_update_tick = tick
            return
        step = steps[ids]
        self.completed_now[ids] = False
        history = self._env.scene["foot_ball_contact"].data.force_history
        # mjlab stores newest first, shape (world, foot, substep, xyz).
        contact = history[ids].square().sum(dim=-1).gt(0).flip(dims=(2,))
        nonfoot = self._env.scene["nonfoot_ball_contact"].data.force_history
        assert nonfoot is not None
        # Approach stops on any touch; kick measurements remain foot-only.
        self.has_ball_contact[ids] |= contact.flatten(1).any(dim=1) | (
            nonfoot[ids] != 0
        ).flatten(1).any(dim=1)
        previous = torch.cat(
            (self._last_contact[ids, :, None], contact[:, :, :-1]), dim=2
        )
        impacts = (contact & ~previous).sum(dim=(1, 2))
        first_impact = (self.impact_count[ids] == 0) & (impacts > 0)
        impact_ids = ids[first_impact]
        self._impact_step[impact_ids] = step[first_impact]
        self.incoming_velocity_w[impact_ids] = self._previous_velocity_w[impact_ids]
        self.impact_count[ids] += impacts

        # Separation means neither foot touches the ball. Detect even an impact
        # and separation (or recontact) entirely inside one policy step.
        separated = (~contact.any(dim=1) & previous.any(dim=1)).any(dim=1)
        first_separation = (
            separated & (self._impact_step[ids] >= 0) & (self._separation_step[ids] < 0)
        )
        self._separation_step[ids[first_separation]] = step[first_separation]
        self._last_contact[ids] = contact[:, :, -1]

        impact_steps = self._impact_step[ids]
        self.time_since_impact[ids] = torch.where(
            impact_steps >= 0, (step - impact_steps) * self._env.step_dt, -1.0
        )
        velocity = self._ball_velocity_w()[ids]
        measuring = self._separation_step[ids] >= 0
        elapsed_steps = (step - self._separation_step[ids]).clamp(min=0)
        elapsed = (elapsed_steps.double() * self._env.step_dt).clamp(max=2.0)
        complete = measuring & (elapsed_steps >= self._window_steps)
        elapsed = torch.where(complete, 2.0, elapsed)
        previous_elapsed = (
            (self._last_update_step[ids] - self._separation_step[ids])
            .clamp(min=0)
            .double()
            * self._env.step_dt
        ).clamp(max=2.0)
        weight = torch.where(measuring, elapsed - previous_elapsed, 0.0)
        self._velocity_integral[ids] += velocity.double() * weight[:, None]
        self.outgoing_velocity_w[ids] = (
            self._velocity_integral[ids] / elapsed.clamp(min=1.0e-12)[:, None]
        ).float()
        self.measurement_time[ids] = torch.where(measuring, elapsed, -1.0).float()
        self.completed_now[ids] = complete & ~self.measurement_complete[ids]
        self.measurement_complete[ids] |= complete
        self._previous_velocity_w[ids] = velocity
        self._last_update_step[ids] = step
        self._last_update_tick = tick


@dataclass(kw_only=True)
class BallControlCommandCfg(CommandTermCfg):
    resampling_time_range: tuple[float, float] = field(
        default=(math.inf, math.inf), init=False
    )

    def build(self, env: ManagerBasedRlEnv) -> BallControlCommand:
        return BallControlCommand(self, env)
