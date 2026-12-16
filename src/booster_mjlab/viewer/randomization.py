"""Reversible, viewer-local switches for injected environment randomization."""

import torch

from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.managers.event_manager import RecomputeLevel
from mjlab.tasks.tracking.mdp.commands import MotionCommand


class _EventOverride:
    def __init__(self, original, *, reset_default=False):
        self.original = original
        self.reset_default = reset_default
        self.recompute = RecomputeLevel.none

    def __call__(self, env, env_ids=None, **params):
        if self.reset_default:
            reset_scene_to_default(env, env_ids)

    def reset(self, env_ids=None):
        # Stateful push terms must still clear their timers and persistent wrench.
        if hasattr(self.original, "reset"):
            self.original.reset(env_ids=env_ids)


class PlayRandomization:
    def __init__(self, env):
        self.env = env
        self.enabled = True
        env._play_randomization_enabled = True
        self._model_snapshot = {}
        self._encoder_snapshot = []
        self._settings = []
        self._delays = set()
        self._recompute = RecomputeLevel.none
        first_reset = True
        for mode, names in env.event_manager.active_terms.items():
            for name in names:
                cfg = env.event_manager.get_term_cfg(name)
                original = cfg.func
                self._recompute = max(
                    self._recompute,
                    getattr(original, "recompute", RecomputeLevel.none),
                )
                if mode == "startup":
                    continue
                replacement = _EventOverride(
                    original,
                    reset_default=mode == "reset" and first_reset,
                )
                self._settings.append((cfg, "func", original, replacement))
                if mode == "reset":
                    first_reset = False

        for entity in env.scene.entities.values():
            if entity.is_articulated:
                self._encoder_snapshot.append((entity.data.encoder_bias, None))
            for actuator in entity.actuators:
                if actuator._delay_buffer is not None:
                    self._delays.add(actuator._delay_buffer)

        observations = env.observation_manager
        for terms in observations._group_obs_term_cfgs.values():
            for cfg in terms:
                self._settings.append((cfg, "noise", cfg.noise, None))
                if "noisy" in cfg.params:
                    self._settings.append(
                        (cfg, "params", cfg.params, {**cfg.params, "noisy": False})
                    )
        for buffers in observations._group_obs_term_delay_buffer.values():
            self._delays.update(buffers.values())
        for buffer in self._delays:
            for attr in ("min_lag", "max_lag", "hold_prob"):
                self._settings.append((buffer, attr, getattr(buffer, attr), 0))

        for name in env.command_manager.active_terms:
            command = env.command_manager.get_term(name)
            if isinstance(command, MotionCommand):
                for attr, value in (
                    ("sampling_mode", "start"),
                    ("pose_range", {}),
                    ("velocity_range", {}),
                    ("joint_position_range", (0.0, 0.0)),
                ):
                    self._settings.append(
                        (command.cfg, attr, getattr(command.cfg, attr), value)
                    )

    def set_enabled(self, enabled: bool) -> None:
        """Call under the simulation lock, then reset all environments."""
        if enabled == self.enabled:
            return
        env = self.env
        if not enabled:
            self._model_snapshot = {
                field: getattr(env.sim.model, field).clone()
                for field in env.event_manager.domain_randomization_fields
            }
            self._encoder_snapshot = [
                (tensor, tensor.clone()) for tensor, _ in self._encoder_snapshot
            ]
        for field, randomized in self._model_snapshot.items():
            getattr(env.sim.model, field).copy_(
                randomized if enabled else env.sim.get_default_field(field)
            )
        for tensor, randomized in self._encoder_snapshot:
            if enabled:
                tensor.copy_(randomized)
            else:
                tensor.zero_()
        for obj, attr, randomized, nominal in self._settings:
            setattr(obj, attr, randomized if enabled else nominal)
        if not enabled:
            for buffer in self._delays:
                buffer.set_lags(torch.zeros_like(buffer.current_lags))
        if self._recompute != RecomputeLevel.none:
            env.sim.recompute_constants(self._recompute)
        self.enabled = env._play_randomization_enabled = enabled
