"""CPU checks: python -m unittest discover -s tests -p 'test_goalkeeper_history.py'."""

import io
import tempfile
from dataclasses import asdict
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from mjlab.managers.observation_manager import (
    ObservationGroupCfg,
    ObservationManager,
    ObservationTermCfg,
)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.noise import UniformNoiseCfg
from tensordict import TensorDict

import booster_mjlab.tasks.goalkeeper  # noqa: F401
from booster_mjlab.mdp.sparse_history import add_sparse_history
from booster_mjlab.rl.sparse_transformer import (
    SparseTransformerCfg,
    SparseTransformerModel,
)
from booster_mjlab.tasks.goalkeeper.history import GoalkeeperHistoryRunner
from booster_mjlab.tasks.goalkeeper.runner import GoalkeeperRunner


BASE = "Mjlab-Goalkeeper-Flat-Booster-K1"
HISTORY = "Mjlab-Goalkeeper-History-Flat-Booster-K1"


def physical(env):
    return env.value


def command(env):
    return env.command


def observation_fixture(noisy=False, width=2):
    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        _sim_step_counter=0,
        common_step_counter=0,
        value=torch.zeros(2, width),
        command=torch.ones(2, 1),
    )
    source = ObservationGroupCfg(
        terms={
            "physical": ObservationTermCfg(
                func=physical, noise=UniformNoiseCfg(n_min=-0.1, n_max=0.1)
            ),
            "kick": ObservationTermCfg(func=command),
        },
        history_length=3,
        enable_corruption=noisy,
    )
    cfg = SimpleNamespace(observations={"actor": source})
    add_sparse_history(
        cfg, ages=SparseTransformerCfg().history_ages, excluded_terms=("kick",)
    )
    manager = ObservationManager(cfg.observations, env)
    manager.reset(None)
    return env, manager


def model_fixture(width=3):
    cfg = asdict(SparseTransformerCfg(hidden_dims=(32, 16), obs_normalization=True))
    cfg.pop("class_name")
    for key in ("cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
        cfg.pop(key)
    cfg["distribution_cfg"] = {
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
    }
    obs = TensorDict(
        {
            "actor": torch.randn(4, width + 1),
            "history": torch.randn(4, 7 * width),
        },
        batch_size=[4],
    )
    model = SparseTransformerModel(
        obs, {"actor": ("actor", "history")}, "actor", 2, **cfg
    )
    return model, obs


class SparseObservationTests(TestCase):
    def test_exact_ages_and_single_append(self):
        env, manager = observation_fixture()
        for step in range(41):
            env.common_step_counter = step
            env.value.fill_(step)
            obs = manager.compute(update_history=True)
        frames = obs["history"].reshape(2, 7, 2)
        expected = 40 - torch.tensor(SparseTransformerCfg().history_ages)
        torch.testing.assert_close(frames[0, :, 0], expected.float())
        same = manager.compute(update_history=True)
        torch.testing.assert_close(same["history"], obs["history"], rtol=0, atol=0)
        self.assertEqual(env.sparse_history.buffer.current_length.tolist(), [33, 33])

    def test_noise_is_shared_and_commands_are_current_only(self):
        env, manager = observation_fixture(noisy=True)
        obs = manager.compute(update_history=True)
        frames = obs["history"].reshape(2, 7, 2)
        torch.testing.assert_close(frames[:, 0], obs["actor"][:, :2], rtol=0, atol=0)
        self.assertFalse(torch.equal(obs["actor"][:, :2], env.value))
        env.command.fill_(17)
        env.common_step_counter += 1
        obs = manager.compute(update_history=True)
        self.assertEqual(obs["actor"].shape, (2, 3))
        self.assertEqual(obs["history"].shape, (2, 14))
        self.assertTrue((obs["actor"][:, -1] == 17).all())

    def test_partial_reset_preserves_survivors_and_clears_old_episode(self):
        env, manager = observation_fixture(noisy=True)
        for step in range(4):
            env.common_step_counter = step
            env.value.fill_(step)
            obs = manager.compute(update_history=True)
        retained = obs
        before = {key: value.clone() for key, value in obs.items()}
        ids = torch.tensor([0])
        manager.reset(ids)
        env.value[0] = 100
        obs = manager.compute(update_history=True, env_ids=ids)
        for key in obs:
            torch.testing.assert_close(obs[key][1], before[key][1], rtol=0, atol=0)
        frames = obs["history"].reshape(2, 7, 2)
        torch.testing.assert_close(
            frames[0], obs["actor"][0, :2].expand(7, 2), rtol=0, atol=0
        )
        # Auto-reset: reset callback, then a new control step for the whole batch.
        manager.reset(ids)
        env.common_step_counter += 1
        env.value[0] = 200
        obs = manager.compute(update_history=True)
        frames = obs["history"].reshape(2, 7, 2)
        torch.testing.assert_close(
            frames[0], obs["actor"][0, :2].expand(7, 2), rtol=0, atol=0
        )
        torch.testing.assert_close(frames[1, 1], before["actor"][1, :2], rtol=0, atol=0)
        # Old output tensors must not alias mutable ring storage.
        for key in retained:
            torch.testing.assert_close(retained[key], before[key], rtol=0, atol=0)

    def test_dimensions_follow_source_terms(self):
        for width in (2, 5):
            _, manager = observation_fixture(width=width)
            obs = manager.compute(update_history=True)
            self.assertEqual(obs["actor"].shape[-1], width + 1)
            self.assertEqual(obs["history"].shape[-1], 7 * width)


class TransformerTests(TestCase):
    def test_gradients_reach_encoder_and_older_frames(self):
        model, obs = model_fixture()
        obs["history"].requires_grad_()
        model(obs).square().sum().backward()
        self.assertGreater(
            model.mlp[0].frame_projection.weight.grad.abs().sum().item(), 0
        )
        self.assertGreater(
            model.mlp[0].age_projection.weight.grad.abs().sum().item(), 0
        )
        self.assertTrue(
            (obs["history"].grad.reshape(4, 7, 3).abs().sum((0, 2)) > 0).all()
        )
        self.assertEqual(model.mlp[1][0].in_features, 4 + 32)
        torch.testing.assert_close(
            model.mlp[0].age_seconds.flatten(),
            torch.tensor([0, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64]),
        )

    def test_ppo_distribution_normalization_and_checkpoint(self):
        model, obs = model_fixture()
        model.update_normalization(obs)
        actions = model(obs, stochastic_output=True)
        loss = -model.get_output_log_prob(actions.detach()).mean()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        self.assertTrue(torch.isfinite(loss))
        with io.BytesIO() as file:
            torch.save(model.state_dict(), file)
            file.seek(0)
            restored, _ = model_fixture()
            restored.load_state_dict(torch.load(file, weights_only=True))
        model.eval()
        restored.eval()
        torch.testing.assert_close(model(obs), restored(obs), rtol=0, atol=0)
        model.train()
        torch.testing.assert_close(model(obs), restored(obs))

    def test_jit_and_onnx_wrapper_include_encoder(self):
        model, obs = model_fixture(width=5)
        model.update_normalization(obs)
        model.eval()
        packed = torch.cat((obs["actor"], obs["history"]), -1)
        scripted = torch.jit.script(model.as_jit())
        with torch.no_grad():
            torch.testing.assert_close(scripted(packed), model(obs))
            torch.testing.assert_close(model.as_onnx(False)(packed), model(obs))


class ConfigurationTests(TestCase):
    def test_incompatible_checkpoint_is_rejected_before_mutating_runner(self):
        runner = GoalkeeperHistoryRunner.__new__(GoalkeeperHistoryRunner)
        runner.history_layout = {"ages": [0, 1, 2, 4], "encoder": {"num_heads": 4}}
        for incompatible in (
            {"ages": [0, 1, 2, 8], "encoder": {"num_heads": 4}},
            {"ages": [0, 1, 2, 4], "encoder": {"num_heads": 8}},
        ):
            with tempfile.NamedTemporaryFile(suffix=".pt") as checkpoint:
                torch.save({"infos": {"history_layout": incompatible}}, checkpoint.name)
                with patch.object(GoalkeeperRunner, "load") as parent_load:
                    with self.assertRaisesRegex(ValueError, "history layout"):
                        runner.load(checkpoint.name)
                    parent_load.assert_not_called()

    def test_variant_only_changes_observations_and_actor(self):
        base, history = load_env_cfg(BASE), load_env_cfg(HISTORY)
        for name in ("rewards", "terminations", "events", "commands", "sim", "actions"):
            self.assertEqual(getattr(base, name), getattr(history, name))
        self.assertEqual(base.observations["critic"], history.observations["critic"])
        self.assertEqual(
            base.observations["actor"], history.observations["actor"].source
        )
        self.assertEqual(base.observations["actor"].history_length, 3)
        base_rl, history_rl = load_rl_cfg(BASE), load_rl_cfg(HISTORY)
        self.assertEqual(base_rl.critic, history_rl.critic)
        self.assertEqual(base_rl.algorithm, history_rl.algorithm)
        self.assertEqual(history_rl.obs_groups["actor"], ("actor", "history"))
        self.assertNotEqual(base_rl.experiment_name, history_rl.experiment_name)
        # Building/editing the variant must not mutate baseline registration.
        history.observations["actor"].source.terms.pop("kick")
        self.assertIn("kick", load_env_cfg(BASE).observations["actor"].terms)
        play = load_env_cfg(HISTORY, play=True)
        self.assertFalse(play.observations["actor"].source.enable_corruption)
