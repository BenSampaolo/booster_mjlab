from dataclasses import fields

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp

from booster_mjlab.amp.runners import (
    AmpDiscriminatorCfg,
    AmpOnPolicyRunnerCfg,
    AmpRslRlPpoAlgorithmCfg,
)
from .rl_cfg import booster_k1_ppo_runner_cfg

from .env_cfgs import booster_k1_flat_env_cfg, booster_k1_rough_env_cfg


def _with_amp_observations(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    # Unlike locomotion AMP, include arms/head and preserve random-fall resets.
    # Term order must match the expert loader: joint position, velocity, gravity.
    cfg.observations["amp"] = ObservationGroupCfg(
        terms={
            "joint_pos": ObservationTermCfg(
                func=mdp.joint_pos_rel,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
            ),
            "joint_vel": ObservationTermCfg(
                func=mdp.joint_vel_rel,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
            ),
            "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    return cfg


def booster_k1_flat_amp_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _with_amp_observations(booster_k1_flat_env_cfg(play=play))


def booster_k1_rough_amp_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return _with_amp_observations(booster_k1_rough_env_cfg(play=play))


def booster_k1_standup_amp_runner_cfg() -> AmpOnPolicyRunnerCfg:
    base = booster_k1_ppo_runner_cfg()
    algorithm = {
        f.name: getattr(base.algorithm, f.name) for f in fields(base.algorithm)
    }
    algorithm.update(
        class_name="booster_mjlab.tasks.standup.rl.runner:StandupAmpPPO",
        symmetry_cfg=None,
    )
    cfg = AmpOnPolicyRunnerCfg(
        actor=base.actor,
        critic=base.critic,
        algorithm=AmpRslRlPpoAlgorithmCfg(**algorithm),
        discriminator=AmpDiscriminatorCfg(
            hidden_layer_sizes=(256, 128),
            reward_scale=1.0,
            loss_type="bce",
            loss_fn_kwargs={},
        ),
        num_steps_per_env=base.num_steps_per_env,
        max_iterations=base.max_iterations,
        save_interval=base.save_interval,
    )
    cfg.experiment_name = "k1_standup_amp"
    cfg.dataset_root = "../GMR/local_standup/fallAndGetUp3_subject1_k1_3066f.pkl"
    cfg.dataset_augmentations = None
    cfg.style_reward_weight = 0.3
    cfg.algorithm.entropy_coef = 0.001
    return cfg
