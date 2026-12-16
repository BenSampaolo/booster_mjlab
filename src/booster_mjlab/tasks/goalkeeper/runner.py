"""Persist actual curriculum steps rather than inferring them from checkpoint names."""

from booster_mjlab.rl.runner import BoosterOnPolicyRunner


class GoalkeeperRunner(BoosterOnPolicyRunner):
    def save(self, path, infos=None):
        infos = dict(infos or {})
        infos["goalkeeper_steps"] = self.env.unwrapped.common_step_counter
        super().save(path, infos)

    def load(self, path, *args, **kwargs):
        infos = super().load(path, *args, **kwargs)
        self.env.unwrapped.common_step_counter = int(
            (infos or {}).get("goalkeeper_steps", self.current_learning_iteration * 24)
        )
        return infos
