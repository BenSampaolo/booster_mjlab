"""Velocity-only entropy annealing for the PPO and AMP training loops."""

from booster_mjlab.amp.algorithms.amp_ppo import AmpPPO
from booster_mjlab.rl.ppo import BoosterPPO


class _VelocityEntropySchedule:
    @classmethod
    def construct_algorithm(cls, obs, env, cfg, device):
        algorithm = super().construct_algorithm(obs, env, cfg, device)
        algorithm._entropy_env = env.unwrapped
        algorithm._entropy_steps_per_iteration = cfg["num_steps_per_env"]
        algorithm._initial_entropy_coef = algorithm.entropy_coef
        return algorithm

    def update(self):
        # Match the environment curricula's absolute clock, including restored progress.
        iteration = (
            self._entropy_env.common_step_counter / self._entropy_steps_per_iteration
        )
        progress = min(max((iteration - 15_000) / 5_000, 0.0), 1.0)
        self.entropy_coef = (
            self._initial_entropy_coef * (1.0 - progress) + 0.001 * progress
        )
        return super().update()


class VelocityPPO(_VelocityEntropySchedule, BoosterPPO):
    pass


class VelocityAmpPPO(_VelocityEntropySchedule, AmpPPO):
    pass
