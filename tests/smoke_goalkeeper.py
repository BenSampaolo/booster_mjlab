"""Run in the existing training environment: python tests/smoke_goalkeeper.py.

Constructs eight CUDA environments; no trainer, network access, or checkpoint writes.
"""

import os
import time

import torch


def main():
    # MuJoCo reads this on import; the smoke test never creates a renderer.
    os.environ.setdefault("MUJOCO_GL", "disable")
    from mujoco import mjtGeom
    from mjlab.envs import ManagerBasedRlEnv

    from booster_mjlab.tasks.goalkeeper.env_cfg import goalkeeper_env_cfg
    from booster_mjlab.tasks.goalkeeper import mdp

    cfg = goalkeeper_env_cfg()
    goal = cfg.scene.entities["goal"].spec_fn()
    frame = [g for g in goal.geoms if g.contype or g.conaffinity]
    assert len(frame) == 3
    assert all(g.type == mjtGeom.mjGEOM_BOX and g.pos[1] == 0 for g in frame)
    robot = cfg.scene.entities["robot"].spec_fn()
    assert robot.geom("head_2_collision").type == mjtGeom.mjGEOM_BOX
    cfg.scene.num_envs = 8
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        env.reset()
        s = mdp.state(env)
        s.flat[:] = True
        assert (mdp.ball_observation(env, noisy=True)[:, [2, 5]] == 0).all()
        s.flat[:] = False
        assert torch.isfinite(mdp.ball_observation(env)).all()
        s.touched[:] = s.paid[:] = s.conceded[:] = True
        env.reset()
        assert not (s.touched | s.paid | s.conceded).any()
        actions = torch.zeros(
            (env.num_envs, env.action_manager.total_action_dim), device=env.device
        )
        for _ in range(10):
            env.step(actions)
        torch.cuda.synchronize()
        start = time.perf_counter()
        reward_sum = 0.0
        for _ in range(100):
            obs, rewards, _, _, _ = env.step(actions)
            assert all(torch.isfinite(value).all() for value in obs.values())
            assert torch.isfinite(rewards).all()
            reward_sum += rewards.mean().item()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        print(
            f"Smoke passed; {100 * env.num_envs / elapsed:.0f} env steps/s (includes validation synchronization)."
        )
        print(
            f"Idle mean reward/step: {reward_sum / 100:.4f}; diagnostic only, not a trained-policy result."
        )
        env.common_step_counter = 240_000
        env.reset()
        speed = env.scene["ball"].data.root_link_lin_vel_w.norm(dim=-1)
        assert (speed <= 7.001).all()
        for _ in range(100):
            env.step(actions)
        command = env.command_manager.get_term("kick")
        command.set_command([0], (0, 4), 2)
        assert command.active[0]
        env.step(actions)
        command.cancel([0])
        assert not command.active[0]
        assert command.command[0].abs().sum() == 0
        print("Full-curriculum and explicit command/cancel smoke passed.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
