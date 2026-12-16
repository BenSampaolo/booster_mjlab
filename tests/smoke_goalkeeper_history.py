"""Two-world CUDA PPO/update/checkpoint/export check; artifacts use a temporary directory.

MUJOCO_GL=disable PYTHONPATH=src ../booster_mjlab/.venv/bin/python tests/smoke_goalkeeper_history.py
"""

import os
import tempfile
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "disable")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import onnx
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from onnx.reference import ReferenceEvaluator

import booster_mjlab.tasks.goalkeeper  # noqa: F401


TASK = "Mjlab-Goalkeeper-History-Flat-Booster-K1"


def main():
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = 2
    agent = load_rl_cfg(TASK)
    agent.num_steps_per_env = 8
    agent.algorithm.num_learning_epochs = 1
    agent.algorithm.num_mini_batches = 1
    agent.logger = "tensorboard"
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        wrapped = RslRlVecEnvWrapper(env)
        with tempfile.TemporaryDirectory(prefix="goalkeeper-history-") as directory:
            runner = load_runner_cls(TASK)(wrapped, asdict(agent), directory, "cuda:0")
            actor = runner.alg.get_policy()
            before = actor.mlp[0].frame_projection.weight.detach().clone()
            runner.learn(1)
            assert not torch.equal(before, actor.mlp[0].frame_projection.weight)
            obs = wrapped.get_observations()
            history = env.sparse_history
            dims = dict(
                zip(
                    history.manager.active_terms["current"],
                    history.term_dims,
                    strict=True,
                )
            )
            current_width = sum(dim[0] for dim in dims.values())
            history_width = sum(dims[name][0] for name in history.history_terms)
            assert obs["actor"].shape == (2, current_width)
            assert obs["history"].shape == (2, len(history.ages) * history_width)
            assert (
                obs["critic"].shape[-1]
                == env.observation_manager.group_obs_dim["critic"][0]
            )
            assert all(torch.isfinite(value).all() for value in obs.values())
            actor.eval()
            with torch.no_grad():
                expected = actor(obs).clone()
            steps = env.common_step_counter
            checkpoint = Path(directory) / "model_0.pt"
            runner.load(str(checkpoint))
            assert env.common_step_counter == steps
            with torch.no_grad():
                torch.testing.assert_close(actor(obs), expected)
            _, _, exported = runner._get_export_paths(str(checkpoint))
            assert exported.exists(), "Runner did not export ONNX"
            model = onnx.load(exported)
            onnx.checker.check_model(model)
            assert "sparse_history_layout" in {
                entry.key for entry in model.metadata_props
            }
            # mjlab exports a fixed batch of one for deployment.
            packed = torch.cat((obs["actor"][:1], obs["history"][:1]), -1).cpu().numpy()
            actual = ReferenceEvaluator(model).run(None, {"obs": packed})[0]
            torch.testing.assert_close(
                torch.from_numpy(actual), expected[:1].cpu(), atol=1e-5, rtol=1e-4
            )
            policy = runner.get_inference_policy(device="cuda:0")
            with torch.inference_mode():
                wrapped.step(policy(wrapped.get_observations()))
            play_cfg = load_env_cfg(TASK, play=True)
            play_cfg.scene.num_envs = 1
            play_env = ManagerBasedRlEnv(play_cfg, device="cuda:0")
            try:
                play_wrapped = RslRlVecEnvWrapper(play_env)
                player = load_runner_cls(TASK)(
                    play_wrapped, asdict(agent), device="cuda:0"
                )
                player.load(str(checkpoint))
                policy = player.get_inference_policy(device="cuda:0")
                with torch.inference_mode():
                    for _ in range(3):
                        play_wrapped.step(policy(play_wrapped.get_observations()))
            finally:
                play_env.close()
            print(
                "Sparse-history PPO, encoder update, resume, play and ONNX parity passed."
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
