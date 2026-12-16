from mjlab.tasks.registry import register_mjlab_task

from booster_mjlab.tasks.standup.rl.runner import StandupAmpOnPolicyRunner
from .amp_cfg import (
    booster_k1_flat_amp_env_cfg,
    booster_k1_rough_amp_env_cfg,
    booster_k1_standup_amp_runner_cfg,
)

from .env_cfgs import (
    booster_k1_flat_env_cfg,
    booster_k1_rough_env_cfg,
)
from .rl_cfg import (
    booster_k1_ppo_runner_cfg,
    booster_k1_symmetric_ppo_runner_cfg,
)

from booster_mjlab.rl.runner import BoosterOnPolicyRunner


# Task name -> (env cfg factory, runner cfg factory). Every entry is registered
# twice: once with Adam and once with Muon (``-Muon`` inserted before ``-Booster``).
_PPO_TASKS = {
    "Rough": (booster_k1_rough_env_cfg, booster_k1_ppo_runner_cfg),
    "Flat": (booster_k1_flat_env_cfg, booster_k1_ppo_runner_cfg),
    "Rough-DA": (booster_k1_rough_env_cfg, booster_k1_symmetric_ppo_runner_cfg),
    "Flat-DA": (booster_k1_flat_env_cfg, booster_k1_symmetric_ppo_runner_cfg),
}

for use_muon in (False, True):
    optimizer = "-Muon" if use_muon else ""
    for name, (env_cfg_fn, rl_cfg_fn) in _PPO_TASKS.items():
        register_mjlab_task(
            task_id=f"Mjlab-Standup-{name}{optimizer}-Booster-K1",
            env_cfg=env_cfg_fn(),
            play_env_cfg=env_cfg_fn(play=True),
            rl_cfg=rl_cfg_fn(use_muon=use_muon),
            runner_cls=BoosterOnPolicyRunner,
        )

register_mjlab_task(
    task_id="Mjlab-Standup-Flat-Amp-Booster-K1",
    env_cfg=booster_k1_flat_amp_env_cfg(),
    play_env_cfg=booster_k1_flat_amp_env_cfg(play=True),
    rl_cfg=booster_k1_standup_amp_runner_cfg(),
    runner_cls=StandupAmpOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Standup-Rough-Amp-Booster-K1",
    env_cfg=booster_k1_rough_amp_env_cfg(),
    play_env_cfg=booster_k1_rough_amp_env_cfg(play=True),
    rl_cfg=booster_k1_standup_amp_runner_cfg(),
    runner_cls=StandupAmpOnPolicyRunner,
)
