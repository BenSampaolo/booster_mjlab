"""Small CUDA physics check; no trainer, network access, or checkpoints."""

import os

os.environ.setdefault("MUJOCO_GL", "disable")

import torch
from mjlab.envs import ManagerBasedRlEnv

from booster_mjlab.tasks.velocity.config.k1.env_cfgs import (
    booster_k1_flat_env_cfg,
    booster_k1_rough_env_cfg,
)
from booster_mjlab.tasks.velocity.config.k1_parallel.env_cfgs import (
    booster_k1_parallel_flat_env_cfg,
)


def main(
    builders=(
        booster_k1_flat_env_cfg,
        booster_k1_rough_env_cfg,
        booster_k1_parallel_flat_env_cfg,
    ),
):
    for builder in builders:
        cfg = builder()
        cfg.scene.num_envs = 2
        env = ManagerBasedRlEnv(cfg, device="cuda:0")
        try:
            for step in (0, 30_000, 60_000):
                env.common_step_counter = step
                env.reset()
                scan = env.scene["base_height_scan"].data
                assert scan.heights.shape == (2, 1)
                torch.testing.assert_close(
                    scan.heights[:, 0],
                    env.scene["robot"].data.root_link_pos_w[:, 2]
                    - scan.hit_pos_w[:, 0, 2],
                )
                if "terrain_levels" in cfg.curriculum:
                    assert (
                        env.scene.terrain.terrain_levels == int(step / 60000 * 9)
                    ).all()
                expected_weight = (
                    -0.001
                    if step == 0
                    else (-0.007 if step == 30000 else -0.01)
                )
                assert (
                    abs(
                        env.reward_manager.get_term_cfg("soft_landing").weight
                        - expected_weight
                    )
                    < 1e-10
                )
                load = env.reward_manager.get_term_cfg("torque_load").func
                assert load.load.count_nonzero() == 0
                actions = torch.zeros(
                    (2, env.action_manager.total_action_dim), device=env.device
                )
                for _ in range(25):
                    observations, rewards, _, _, _ = env.step(actions)
                    assert all(
                        torch.isfinite(value).all() for value in observations.values()
                    )
                    assert torch.isfinite(rewards).all()
                    height_term = env.reward_manager.get_term_cfg(
                        "low_ground_supported_height"
                    )
                    height_cost = height_term.func(env, **height_term.params)
                    assert ((height_cost >= 0) & (height_cost <= 1)).all()
                    command = env.command_manager.get_command("twist")
                    acceleration = (
                        torch.linalg.vector_norm(command[:, :2], dim=-1)
                        * command[:, 2].abs()
                    )
                    assert (acceleration <= 3.00001).all()
                    assert torch.isfinite(load.load).all()
                    assert torch.isfinite(env.sim.data.qpos).all()
            print(
                f"PASS: {builder.__name__}, CG-6, resets, schedules, finite physics/rewards"
            )
        finally:
            env.close()


if __name__ == "__main__":
    main()
