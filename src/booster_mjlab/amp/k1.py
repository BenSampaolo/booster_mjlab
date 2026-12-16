from mjlab.rl import RslRlModelCfg

from booster_mjlab.amp.runners import (
    AmpOnPolicyRunnerCfg,
    AmpDiscriminatorCfg,
    AmpRslRlMuonPpoAlgorithmCfg,
    AmpRslRlPpoAlgorithmCfg,
)


def k1_amp_runner_cfg(experiment_name: str, use_muon: bool = False) -> AmpOnPolicyRunnerCfg:
    """Create AMP runner configuration for Booster K1.

    With ``use_muon`` the actor/critic matrices are optimized with Muon; the
    discriminator stays on Adam.
    """
    algorithm_cls = AmpRslRlMuonPpoAlgorithmCfg if use_muon else AmpRslRlPpoAlgorithmCfg
    return AmpOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "rsl_rl.modules.distribution:GaussianDistribution",
                "init_std": 1.0,
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        discriminator=AmpDiscriminatorCfg(
            hidden_layer_sizes=(256, 128),
            reward_scale=1.0,
            reward_clamp_epsilon=1.0e-4,
            loss_type="bce",
            loss_fn_kwargs={},
        ),
        algorithm=algorithm_cls(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.01,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name=experiment_name + ("_muon" if use_muon else ""),
        save_interval=50,
        num_steps_per_env=24,
        max_iterations=30_000,
        speed_factor=1.0,
        dataset_augmentations=[
            {"name": "mirror"},
            {"name": "speed", "percent": 10.0},
            {"name": "speed", "percent": -10.0},
            {"name": "speed", "percent": 20.0},
            {"name": "speed", "percent": -20.0},
        ],
        style_reward_weight=0.3,
    )
