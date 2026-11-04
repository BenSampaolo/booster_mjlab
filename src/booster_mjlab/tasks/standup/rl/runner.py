from rsl_rl.algorithms import PPO

from booster_mjlab.amp.algorithms.amp_ppo import AmpPPO
from booster_mjlab.amp.runners.amp_on_policy_runner import AmpOnPolicyRunner


class StandupAmpPPO(AmpPPO):
    def load(self, loaded_dict, load_cfg, strict):
        # Play requests only the actor; the old discriminator has a removed minibatch-STD input.
        if load_cfg == {"actor": True}:
            return PPO.load(self, loaded_dict, load_cfg, strict)
        return super().load(loaded_dict, load_cfg, strict)


class StandupAmpOnPolicyRunner(AmpOnPolicyRunner):
    def _amp_collect_step(self, obs, amp_obs):
        # Capture before step(): activation and auto-reset change the next command.
        self._standup_enabled = (
            self.env.unwrapped.command_manager.get_command("standup")[:, 0]
            .to(self.device)
            .clone()
        )
        return super()._amp_collect_step(obs, amp_obs)

    def _compute_style_weight(self):
        return super()._compute_style_weight() * self._standup_enabled
