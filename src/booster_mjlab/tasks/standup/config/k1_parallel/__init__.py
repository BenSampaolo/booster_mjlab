"""Standup tasks for the parallel-linkage Booster K1."""

from booster_mjlab.rl.runner import BoosterOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import (
    booster_k1_parallel_flat_env_cfg,
    booster_k1_parallel_rough_env_cfg,
)
from .rl_cfg import (
    booster_k1_parallel_ppo_runner_cfg,
    booster_k1_parallel_symmetric_ppo_runner_cfg,
)


# Task name -> (env cfg factory, runner cfg factory). Every entry is registered
# twice: once with Adam and once with Muon (``-Muon`` inserted before ``-Booster``).
_PPO_TASKS = {
    "Rough": (booster_k1_parallel_rough_env_cfg, booster_k1_parallel_ppo_runner_cfg),
    "Flat": (booster_k1_parallel_flat_env_cfg, booster_k1_parallel_ppo_runner_cfg),
    "Rough-DA": (
        booster_k1_parallel_rough_env_cfg,
        booster_k1_parallel_symmetric_ppo_runner_cfg,
    ),
    "Flat-DA": (
        booster_k1_parallel_flat_env_cfg,
        booster_k1_parallel_symmetric_ppo_runner_cfg,
    ),
}

for use_muon in (False, True):
    optimizer = "-Muon" if use_muon else ""
    for name, (env_cfg_fn, rl_cfg_fn) in _PPO_TASKS.items():
        register_mjlab_task(
            task_id=f"Mjlab-Standup-{name}{optimizer}-Booster-K1-Parallel",
            env_cfg=env_cfg_fn(),
            play_env_cfg=env_cfg_fn(play=True),
            rl_cfg=rl_cfg_fn(use_muon=use_muon),
            runner_cls=BoosterOnPolicyRunner,
        )
