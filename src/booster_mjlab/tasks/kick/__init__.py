from mjlab.tasks.registry import register_mjlab_task

from booster_mjlab.tasks.velocity.config.k1.rl_cfg import (
    booster_k1_symmetric_ppo_runner_cfg,
)

from .env_cfg import kick_env_cfg
from .runner import KickOnPolicyRunner

rl_cfg = booster_k1_symmetric_ppo_runner_cfg(optimizer="muon")
rl_cfg.actor.hidden_dims = (512, 256, 128)
rl_cfg.actor.distribution_cfg = {
    "class_name": "booster_mjlab.tasks.velocity.rl.distribution:MotorGaitDistribution",
    "init_std": 1.0,
}
rl_cfg.critic.hidden_dims = (512, 256, 128)
rl_cfg.experiment_name = "k1_kick_arm_takeover_symmetric_muon"
rl_cfg.algorithm.entropy_coef = 0.001
rl_cfg.algorithm.gamma = 0.99
rl_cfg.algorithm.symmetry_cfg.data_augmentation_func = (
    "booster_mjlab.tasks.kick.mdp.observations:augment_symmetries"
)

register_mjlab_task(
    task_id="Mjlab-Kick-Flat-ArmTakeover-DA-Muon-Booster-K1",
    env_cfg=kick_env_cfg(),
    play_env_cfg=kick_env_cfg(play=True),
    rl_cfg=rl_cfg,
    runner_cls=KickOnPolicyRunner,
)
