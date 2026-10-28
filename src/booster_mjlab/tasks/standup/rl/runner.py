from booster_mjlab.amp.runners.amp_on_policy_runner import AmpOnPolicyRunner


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
