"""Warm-start kick from a current serial K1 velocity/ArmTakeover checkpoint.

Run with ``python -m booster_mjlab.scripts.convert_checkpoint --help``.
This transfers the actor, not the task's value function or training progress.
The declared source task must match the checkpoint's observation/action contract;
matching tensor sizes alone cannot establish historical checkpoint compatibility.
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from rsl_rl.models import MLPModel
from tensordict import TensorDict

import booster_mjlab.tasks  # noqa: F401
from booster_mjlab.rl.optim import build_optimizer

# Widths for the supported serial, head-excluded, 20-motor plus Beta-gait interface.
_WIDTHS = {
    "base_ang_vel": 3,
    "projected_gravity": 3,
    "joint_pos": 20,
    "joint_vel": 20,
    "actions": 21,
    "command": 3,
    "gait_phase": 2,
    "gait_frequency": 1,
    "arm_override": 1,
    "ball": 4,
    "base_lin_vel": 3,
    "foot_height": 2,
    "foot_air_time": 2,
    "foot_contact": 2,
    "foot_contact_forces": 6,
    "kick_tracker": 13,
}
_TARGET = "Mjlab-Kick-Flat-ArmTakeover-DA-Muon-Booster-K1"


def observation_layout(group) -> dict[str, slice]:
    if not group.concatenate_terms or not group.flatten_history_dim:
        raise ValueError(
            "Only concatenated, term-major observation histories are supported"
        )
    layout = {}
    offset = 0
    for name, term in group.terms.items():
        if name not in _WIDTHS:
            raise ValueError(f"Unsupported observation term: {name}")
        history = (
            group.history_length
            if group.history_length is not None
            else term.history_length
        ) or 1
        width = _WIDTHS[name] * history
        layout[name] = slice(offset, offset + width)
        offset += width
    return layout


def _observations(cfg) -> TensorDict:
    return TensorDict(
        {
            name: torch.zeros(
                1, list(observation_layout(cfg.observations[name]).values())[-1].stop
            )
            for name in ("actor", "critic")
        },
        batch_size=(1,),
    )


def make_model(cfg, observations: TensorDict, group: str) -> MLPModel:
    model_cfg = getattr(cfg, group)
    if (
        model_cfg.class_name != "MLPModel"
        or model_cfg.rnn_type is not None
        or model_cfg.cnn_cfg is not None
        or not model_cfg.obs_normalization
    ):
        raise ValueError("Only normalized feedforward MLP models are supported")
    if any(cfg.obs_groups.get(name) != (name,) for name in ("actor", "critic")):
        raise ValueError("Unsupported observation-group routing")
    distribution = model_cfg.distribution_cfg
    return MLPModel(
        observations,
        cfg.obs_groups,
        group,
        21 if group == "actor" else 1,
        hidden_dims=model_cfg.hidden_dims,
        activation=model_cfg.activation,
        obs_normalization=True,
        distribution_cfg=distribution.copy() if distribution is not None else None,
    )


def _validate_interfaces(source_task: str, target_task: str):
    if (
        not source_task.startswith("Mjlab-Velocity-")
        or not source_task.endswith("-Booster-K1")
        or "ExternalArms" in source_task
        or target_task != _TARGET
    ):
        raise ValueError(
            "Supported: current serial K1 velocity/ArmTakeover -> kick only"
        )
    source, target = load_env_cfg(source_task), load_env_cfg(target_task)
    for name in ("actor", "critic"):
        observation_layout(source.observations[name])
        observation_layout(target.observations[name])
    if list(source.actions) != ["joint_pos", "gait_frequency"]:
        raise ValueError("Unsupported source action layout")
    for field in (
        "entity_name",
        "actuator_names",
        "scale",
        "offset",
        "clip",
        "preserve_order",
        "use_default_offset",
        "transmission_type",
    ):
        if getattr(source.actions["joint_pos"], field) != getattr(
            target.actions["joint_pos"], field
        ):
            raise ValueError(f"Motor action contract differs: {field}")
    for field in ("frequency_range", "base_frequency", "initial_frequency"):
        if getattr(source.actions["gait_frequency"], field) != getattr(
            target.actions["gait_frequency"], field
        ):
            raise ValueError(f"Gait action contract differs: {field}")
    for name, term in source.observations["actor"].terms.items():
        if name == "command":
            continue
        other = target.observations["actor"].terms.get(name)
        if other is None or any(
            getattr(term, field) != getattr(other, field)
            for field in ("func", "params", "scale", "clip")
        ):
            raise ValueError(f"Shared actor observation contract differs: {name}")
    source_rl, target_rl = load_rl_cfg(source_task), load_rl_cfg(target_task)
    if asdict(source_rl.actor) != asdict(target_rl.actor):
        raise ValueError("Actor architecture/distribution configurations must match")
    return source, target, source_rl, target_rl


def transfer_actor(source: MLPModel, target: MLPModel, source_layout, target_layout):
    old, new = source.state_dict(), target.state_dict()
    if old.keys() != new.keys():
        raise ValueError("Actor state schemas differ")
    resized = {
        "mlp.0.weight",
        "obs_normalizer._mean",
        "obs_normalizer._var",
        "obs_normalizer._std",
    }
    for name in old.keys() - resized:
        if old[name].shape != new[name].shape:
            raise ValueError(f"Incompatible actor tensor: {name}")
        new[name] = old[name].clone()
    new["mlp.0.weight"].zero_()
    mapping = {}
    for name, src in source_layout.items():
        if name == "command":
            continue
        dst = target_layout[name]
        if src.stop - src.start != dst.stop - dst.start:
            raise ValueError(f"History widths differ: {name}")
        new["mlp.0.weight"][:, dst] = old["mlp.0.weight"][:, src]
        for key in ("_mean", "_var", "_std"):
            new[f"obs_normalizer.{key}"][:, dst] = old[f"obs_normalizer.{key}"][:, src]
        mapping[name] = {
            "source": [src.start, src.stop],
            "target": [dst.start, dst.stop],
        }
    # Removing normalized inputs is not equivalent to zero raw velocity. Fold the
    # zero-command contribution into the bias, including all history frames and eps.
    removed = source_layout["command"]
    normalized_zero = -old["obs_normalizer._mean"][0, removed] / (
        old["obs_normalizer._std"][0, removed] + source.obs_normalizer.eps
    )
    new["mlp.0.bias"] += old["mlp.0.weight"][:, removed] @ normalized_zero
    target.load_state_dict(new, strict=True)
    return mapping


def convert_checkpoint(
    source_task: str, target_task: str, checkpoint: Path, output: Path, seed: int = 0
) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    source_env, target_env, source_rl, target_rl = _validate_interfaces(
        source_task, target_task
    )
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
    torch.manual_seed(seed)
    source = make_model(source_rl, _observations(source_env), "actor")
    source.load_state_dict(loaded["actor_state_dict"], strict=True)
    if not all(torch.isfinite(value).all() for value in source.state_dict().values()):
        raise ValueError("Source actor contains nonfinite values")
    target_obs = _observations(target_env)
    actor = make_model(target_rl, target_obs, "actor")
    critic = make_model(target_rl, target_obs, "critic")
    mapping = transfer_actor(
        source,
        actor,
        observation_layout(source_env.observations["actor"]),
        observation_layout(target_env.observations["actor"]),
    )
    algorithm = target_rl.algorithm
    optimizer = build_optimizer(
        [
            {
                "params": [*actor.parameters(), *critic.parameters()],
                "name": "actor_critic",
                "lr_scale": 1.0,
            }
        ],
        optimizer=algorithm.optimizer,
        optimizer_kwargs=algorithm.optimizer_kwargs,
        lr=algorithm.learning_rate,
    )
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with Path(__file__).open("rb") as stream:
        converter_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    provenance = {
        "source_task": source_task,
        "target_task": target_task,
        "source_checkpoint": str(checkpoint.resolve()),
        "source_sha256": digest,
        "source_iteration": loaded["iter"],
        "seed": seed,
        "converter_sha256": converter_digest,
        "actor_cfg": asdict(target_rl.actor),
        "critic_cfg": asdict(target_rl.critic),
        "optimizer_cfg": {
            "name": algorithm.optimizer,
            "kwargs": algorithm.optimizer_kwargs,
            "learning_rate": algorithm.learning_rate,
        },
        "actor_mapping": mapping,
        "removed_velocity_command": [0.0, 0.0, 0.0],
        "new_features": sorted(
            set(target_env.observations["actor"].terms) - set(mapping)
        ),
        "normalization": "shared statistics/count retained; new features use default statistics",
        "source_normalizer_count": int(source.obs_normalizer.count),
        "fresh_state": ["critic", "optimizer", "iteration", "common_step_counter"],
    }
    result = {
        "actor_state_dict": actor.state_dict(),
        "critic_state_dict": critic.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iter": 0,
        "infos": {"env_state": {"common_step_counter": 0}, "warm_start": provenance},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        torch.save(result, stream)
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-task", required=True)
    parser.add_argument("--target-task", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    provenance = convert_checkpoint(**vars(args))
    print(f"Saved {args.output}; source SHA256 {provenance['source_sha256']}")
    print(
        "Fresh critic/optimizer and step zero; use this checkpoint only for initial warm start."
    )


if __name__ == "__main__":
    main()
