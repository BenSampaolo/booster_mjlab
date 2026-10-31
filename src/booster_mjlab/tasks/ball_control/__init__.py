from mjlab.tasks.registry import register_mjlab_task

from booster_mjlab.rl.runner import BoosterOnPolicyRunner
from booster_mjlab.tasks.ball_interception.config.k1.rl_cfg import (
    booster_k1_ppo_runner_cfg,
)

from .env_cfg import ball_control_env_cfg

rl_cfg = booster_k1_ppo_runner_cfg()
rl_cfg.experiment_name = "k1_ball_control"
rl_cfg.algorithm.symmetry_cfg.data_augmentation_func = (
    "booster_mjlab.tasks.ball_control.mdp.observations:augment_symmetries"
)

register_mjlab_task(
    task_id="Mjlab-BallControl-Flat-Booster-K1",
    env_cfg=ball_control_env_cfg(),
    play_env_cfg=ball_control_env_cfg(play=True),
    rl_cfg=rl_cfg,
    runner_cls=BoosterOnPolicyRunner,
)
