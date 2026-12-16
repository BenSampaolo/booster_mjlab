"""RL configuration for parallel-ankle Booster K1 standup tasks."""

from booster_mjlab.rl.config import (
    RslRlOnPolicyRunnerCfg,
    RslRlSymmetryCfg,
)
from booster_mjlab.tasks.standup.config.k1.rl_cfg import (
    booster_k1_ppo_runner_cfg,
)

_AUGMENTATION_FUNC = (
    "booster_mjlab.tasks.standup.mdp.observations:augment_symmetries_parallel"
)


def _use_parallel_symmetry(
    cfg: RslRlOnPolicyRunnerCfg, *, use_data_augmentation: bool
) -> None:
    cfg.algorithm.symmetry_cfg = RslRlSymmetryCfg(
        use_data_augmentation=use_data_augmentation,
        use_mirror_loss=False,
        data_augmentation_func=_AUGMENTATION_FUNC,
    )


def booster_k1_parallel_ppo_runner_cfg(
    use_muon: bool = False,
) -> RslRlOnPolicyRunnerCfg:
    """Create the base parallel-ankle PPO runner configuration."""
    cfg = booster_k1_ppo_runner_cfg(use_muon=use_muon)
    _use_parallel_symmetry(cfg, use_data_augmentation=False)
    cfg.experiment_name = cfg.experiment_name.replace(
        "k1_standup", "k1_parallel_standup"
    )
    return cfg


def booster_k1_parallel_symmetric_ppo_runner_cfg(
    use_muon: bool = False,
) -> RslRlOnPolicyRunnerCfg:
    """Create the parallel-ankle PPO config with symmetry augmentation."""
    cfg = booster_k1_parallel_ppo_runner_cfg(use_muon=use_muon)
    _use_parallel_symmetry(cfg, use_data_augmentation=True)
    cfg.experiment_name = cfg.experiment_name.replace(
        "k1_parallel_standup", "k1_parallel_standup_symmetric"
    )
    return cfg
