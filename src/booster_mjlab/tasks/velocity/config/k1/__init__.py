from mjlab.tasks.registry import register_mjlab_task

from booster_mjlab.locomotion.config.k1.arm_cfg import booster_k1_arm_control_env_cfg
from booster_mjlab.locomotion.config.k1.env_cfgs import (
    booster_k1_flat_env_cfg,
    booster_k1_rough_env_cfg,
)
from booster_mjlab.locomotion.config.k1.rl_cfg import (
    booster_k1_amp_ppo_runner_cfg,
    booster_k1_amp_ppo_symmetric_runner_cfg,
    booster_k1_ppo_runner_cfg,
    booster_k1_symmetric_ppo_runner_cfg,
)

from booster_mjlab.rl.runner import BoosterOnPolicyRunner
from booster_mjlab.tasks.velocity.rl.runner import VelocityAmpOnPolicyRunner
from booster_mjlab.tasks.velocity.config import with_amp_obs_group


def _with_amp_reset_cfg(env_cfg, runner_cfg):
    return with_amp_obs_group(
        env_cfg,
        dataset_root=runner_cfg.dataset_root,
        speed_factor=runner_cfg.speed_factor,
        dataset_weights=runner_cfg.dataset_weights,
        augmentations=runner_cfg.dataset_augmentations,
        include_base_lin_vel=True,
    )


# Task name -> (env cfg factory, runner cfg factory). Every entry is registered
# twice: once with Adam and once with Muon (``-Muon`` inserted before ``-Booster``).
_PPO_TASKS = {
    "Rough": (booster_k1_rough_env_cfg, booster_k1_ppo_runner_cfg),
    "Flat": (booster_k1_flat_env_cfg, booster_k1_ppo_runner_cfg),
    "Rough-DA": (booster_k1_rough_env_cfg, booster_k1_symmetric_ppo_runner_cfg),
    "Flat-DA": (booster_k1_flat_env_cfg, booster_k1_symmetric_ppo_runner_cfg),
}
_AMP_TASKS = {
    "Rough-Amp": (booster_k1_rough_env_cfg, booster_k1_amp_ppo_runner_cfg),
    "Flat-Amp": (booster_k1_flat_env_cfg, booster_k1_amp_ppo_runner_cfg),
    "Flat-Amp-DA": (booster_k1_flat_env_cfg, booster_k1_amp_ppo_symmetric_runner_cfg),
}

for optimizer, task_suffix in (("adam", ""), ("muon", "-Muon")):
    for name, (env_cfg_fn, rl_cfg_fn) in _PPO_TASKS.items():
        register_mjlab_task(
            task_id=f"Mjlab-Velocity-{name}{task_suffix}-Booster-K1",
            env_cfg=env_cfg_fn(),
            play_env_cfg=env_cfg_fn(play=True),
            rl_cfg=rl_cfg_fn(optimizer=optimizer),
            runner_cls=BoosterOnPolicyRunner,
        )
    for name, (env_cfg_fn, rl_cfg_fn) in _AMP_TASKS.items():
        rl_cfg = rl_cfg_fn(optimizer=optimizer)
        register_mjlab_task(
            task_id=f"Mjlab-Velocity-{name}{task_suffix}-Booster-K1",
            env_cfg=_with_amp_reset_cfg(env_cfg_fn(), rl_cfg),
            play_env_cfg=_with_amp_reset_cfg(env_cfg_fn(play=True), rl_cfg),
            rl_cfg=rl_cfg,
            runner_cls=VelocityAmpOnPolicyRunner,
        )

arm_takeover_rl_cfg = booster_k1_ppo_runner_cfg()
arm_takeover_rl_cfg.experiment_name = "k1_velocity_arm_takeover"
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-ArmTakeover-Booster-K1",
    env_cfg=booster_k1_arm_control_env_cfg(intermittent=True),
    play_env_cfg=booster_k1_arm_control_env_cfg(intermittent=True, play=True),
    rl_cfg=arm_takeover_rl_cfg,
    runner_cls=BoosterOnPolicyRunner,
)

for arm_mode, intermittent, experiment in (
    ("ExternalArms", False, "external_arms"),
    ("ArmTakeover", True, "arm_takeover"),
):
    rl_cfg = booster_k1_symmetric_ppo_runner_cfg(optimizer="muon")
    rl_cfg.experiment_name = f"k1_velocity_{experiment}_symmetric_muon"
    register_mjlab_task(
        task_id=f"Mjlab-Velocity-Flat-{arm_mode}-DA-Muon-Booster-K1",
        env_cfg=booster_k1_arm_control_env_cfg(intermittent=intermittent),
        play_env_cfg=booster_k1_arm_control_env_cfg(
            intermittent=intermittent, play=True
        ),
        rl_cfg=rl_cfg,
        runner_cls=BoosterOnPolicyRunner,
    )
