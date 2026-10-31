from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import booster_k1_flat_env_cfg
from .rl_cfg import (
    booster_k1_amp_ppo_runner_cfg,
    booster_k1_amp_ppo_symmetric_runner_cfg,
    booster_k1_ppo_runner_cfg,
    booster_k1_symmetric_ppo_runner_cfg,
)

from booster_mjlab.rl.runner import BoosterOnPolicyRunner
from booster_mjlab.tasks.ball_interception.rl.runner import (
    BallInterceptionAmpOnPolicyRunner,
)
from booster_mjlab.tasks.ball_interception.config import with_amp_obs_group


# Task name -> (env cfg factory, runner cfg factory). Every entry is registered
# twice: once with Adam and once with Muon (``-Muon`` inserted before ``-Booster``).
_PPO_TASKS = {
    "Flat": (booster_k1_flat_env_cfg, booster_k1_ppo_runner_cfg),
    "Flat-DA": (booster_k1_flat_env_cfg, booster_k1_symmetric_ppo_runner_cfg),
}
_AMP_TASKS = {
    "Flat-Amp": (booster_k1_flat_env_cfg, booster_k1_amp_ppo_runner_cfg),
    "Flat-Amp-DA": (booster_k1_flat_env_cfg, booster_k1_amp_ppo_symmetric_runner_cfg),
}

for use_muon in (False, True):
    optimizer = "-Muon" if use_muon else ""
    for name, (env_cfg_fn, rl_cfg_fn) in _PPO_TASKS.items():
        register_mjlab_task(
            task_id=f"Mjlab-BallInterception-{name}{optimizer}-Booster-K1",
            env_cfg=env_cfg_fn(),
            play_env_cfg=env_cfg_fn(play=True),
            rl_cfg=rl_cfg_fn(use_muon=use_muon),
            runner_cls=BoosterOnPolicyRunner,
        )
    for name, (env_cfg_fn, rl_cfg_fn) in _AMP_TASKS.items():
        rl_cfg = rl_cfg_fn(use_muon=use_muon)
        register_mjlab_task(
            task_id=f"Mjlab-BallInterception-{name}{optimizer}-Booster-K1",
            env_cfg=with_amp_obs_group(env_cfg_fn(), include_base_lin_vel=True),
            play_env_cfg=with_amp_obs_group(
                env_cfg_fn(play=True), include_base_lin_vel=True
            ),
            rl_cfg=rl_cfg,
            runner_cls=BallInterceptionAmpOnPolicyRunner,
        )
