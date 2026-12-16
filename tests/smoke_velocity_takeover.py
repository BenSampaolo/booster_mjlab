"""CUDA controller lifecycle check using the real ArmTakeover environment."""

import torch
from mjlab.envs import ManagerBasedRlEnv
from booster_mjlab.tasks.velocity.config.k1.arm_cfg import (
    booster_k1_arm_control_env_cfg,
)
from booster_mjlab.tasks.velocity.mdp.arm_control import _RETURN


def main():
    cfg = booster_k1_arm_control_env_cfg(intermittent=True)
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        env.reset()
        term = env.action_manager.get_term("joint_pos")
        ids = torch.arange(2, device=env.device)
        term.cfg.single_takeover_probability = 1.0
        term.reset(ids[:1])
        term.cfg.single_takeover_probability = 0.0
        term.reset(ids[1:])
        term.cfg.single_takeover_probability = 0.2
        assert torch.isfinite(term._duration[0]) and torch.isinf(term._duration[1])
        actions = torch.zeros((2, term.action_dim), device=env.device)
        term._elapsed[0] = term._duration[0]
        term.process_actions(actions)
        assert term.arm_override.tolist() == [True, False]

        # Place the controller exactly at its existing handback boundary.
        term._phase[0] = _RETURN
        term._outward[0] = True
        term._position[0] = term._length[0]
        term._velocity[0] = 0
        term._reversals_left[0] = 0
        term.process_actions(actions)
        assert not term.arm_override.any()
        assert torch.isinf(term._duration).all()
        term._elapsed.fill_(1e6)
        for _ in range(3):
            term.process_actions(actions)
            assert not term.arm_override.any()
        term.cfg.single_takeover_probability = 1.0
        term.reset(ids[1:])
        assert torch.isinf(term._duration[0]) and torch.isfinite(term._duration[1])
        print(
            "PASS: selected/unselected episodes, takeover, handback, no repeat, partial reset"
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
