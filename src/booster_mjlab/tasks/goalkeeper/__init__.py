from mjlab.tasks.registry import register_mjlab_task

from mjlab.rl import RslRlModelCfg

from booster_mjlab.rl.config import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from .env_cfg import goalkeeper_env_cfg
from .runner import GoalkeeperRunner
from .history import GoalkeeperHistoryRunner, history_env_cfg, history_rl_cfg

rl_cfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(256, 128, 64),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "rsl_rl.modules.distribution:GaussianDistribution",
            "init_std": 1.0,
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(256, 128, 64), activation="elu", obs_normalization=True
    ),
    algorithm=RslRlPpoAlgorithmCfg(entropy_coef=0.01),
    experiment_name="k1_goalkeeper",
    save_interval=200,
    num_steps_per_env=24,
    max_iterations=30_000,
)

register_mjlab_task(
    task_id="Mjlab-Goalkeeper-Flat-Booster-K1",
    env_cfg=goalkeeper_env_cfg(),
    play_env_cfg=goalkeeper_env_cfg(play=True),
    rl_cfg=rl_cfg,
    runner_cls=GoalkeeperRunner,
)

register_mjlab_task(
    task_id="Mjlab-Goalkeeper-History-Flat-Booster-K1",
    env_cfg=history_env_cfg(),
    play_env_cfg=history_env_cfg(play=True),
    rl_cfg=history_rl_cfg(rl_cfg),
    runner_cls=GoalkeeperHistoryRunner,
)
