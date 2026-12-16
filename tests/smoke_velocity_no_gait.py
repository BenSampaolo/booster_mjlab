"""Two-world motor-only PPO, symmetry, checkpoint and ONNX parity check."""

import tempfile
from dataclasses import asdict
from pathlib import Path

import onnx
from onnx.reference import ReferenceEvaluator
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
import booster_mjlab.tasks  # noqa: F401


TASK = "Mjlab-Velocity-Flat-ArmTakeover-Booster-K1"
DA_TASK = "Mjlab-Velocity-Flat-ArmTakeover-DA-Muon-Booster-K1"


def main():
    cfg = load_env_cfg(TASK)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        wrapped = RslRlVecEnvWrapper(env)
        for augmentation in (False, True):
            with torch.inference_mode():
                env.reset()
            agent = load_rl_cfg(TASK)
            if augmentation:
                agent.algorithm.symmetry_cfg = load_rl_cfg(
                    DA_TASK
                ).algorithm.symmetry_cfg
            agent.num_steps_per_env = 8
            agent.algorithm.num_learning_epochs = 1
            agent.algorithm.num_mini_batches = 1
            agent.logger = "tensorboard"
            with tempfile.TemporaryDirectory(prefix="walking-no-gait-") as directory:
                runner = load_runner_cls(TASK)(
                    wrapped, asdict(agent), directory, "cuda:0"
                )
                actor = runner.alg.get_policy()
                before = next(actor.mlp.parameters()).detach().clone()
                runner.learn(1)
                assert not torch.equal(before, next(actor.mlp.parameters()))
                obs = wrapped.get_observations()
                assert obs["actor"].shape == (2, 350)
                assert obs["critic"].shape == (2, 85)
                actor.eval()
                with torch.no_grad():
                    expected = actor(obs).clone()
                assert expected.shape == (2, 20)
                checkpoint = Path(directory) / "model_0.pt"
                runner.load(str(checkpoint))
                with torch.no_grad():
                    torch.testing.assert_close(actor(obs), expected)
                _, _, exported = runner._get_export_paths(str(checkpoint))
                model = onnx.load(exported)
                onnx.checker.check_model(model)
                assert not any(
                    entry.key.startswith("gait_frequency")
                    for entry in model.metadata_props
                )
                actual = ReferenceEvaluator(model).run(
                    None, {"obs": obs["actor"][:1].cpu().numpy()}
                )[0]
                torch.testing.assert_close(
                    torch.from_numpy(actual), expected[:1].cpu(), atol=1e-5, rtol=1e-4
                )
                policy = runner.get_inference_policy(device="cuda:0")
                with torch.inference_mode():
                    observations, rewards, _, _ = wrapped.step(
                        policy(wrapped.get_observations())
                    )
                    assert all(
                        torch.isfinite(value).all() for value in observations.values()
                    )
                    assert torch.isfinite(rewards).all()
                print(
                    f"PASS: motor-only PPO (augmentation={augmentation}), checkpoint, ONNX parity, inference"
                )
    finally:
        env.close()


if __name__ == "__main__":
    main()
