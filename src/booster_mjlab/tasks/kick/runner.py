"""Kick deployment metadata without changing existing task exporters."""

from pathlib import Path

from booster_mjlab.rl.exporter_utils import (
    attach_base_metadata,
    attach_exclusion_metadata,
    attach_metadata_to_onnx,
)
from booster_mjlab.rl.runner import BoosterOnPolicyRunner


def kick_metadata() -> dict[str, list | str | float]:
    return {
        "task_contract": "kick_unit_direction_launch_speed_v1",
        "kick_zero_speed": "recover_or_stand_direction_ignored",
        "kick_recovery_trigger": "confirmed_separation_or_invalid_attempt",
        "kick_scoring_speed": "original_positive_request_latched_before_recovery",
        "kick_recovery_deployment": "behavior_controller_must_issue_zero_speed",
        "kick_command_fields": ["direction_x", "direction_y", "speed"],
        "kick_command_frame": "Ground_heading_aligned",
        "kick_command_units": ["unit_vector", "unit_vector", "m/s"],
        "kick_direction_episode_frame": "world_fixed",
        "kick_ball_fields": ["x", "y", "vx", "vy"],
        "kick_ball_velocity": "physical_world_velocity_rotated_only",
        "kick_ground_origin": "midpoint_of_both_modeled_soles",
        "kick_sole_offset": [0.0, 0.0, -0.038],
        "kick_actor_term_order": [
            "base_ang_vel",
            "projected_gravity",
            "joint_pos",
            "joint_vel",
            "actions",
            "command",
            "gait_phase",
            "gait_frequency",
            "arm_override",
            "ball",
        ],
        "kick_actor_term_widths": [3, 3, 20, 20, 21, 3, 2, 1, 1, 4],
        "kick_actor_history": "10_frames_term_major_oldest_to_newest",
        "kick_actor_contact_oracle": "none",
        "kick_gait_clock": "active_for_positive_speed_phase_reset_at_zero",
        "kick_gait_phase_inactive_encoding": [0.0, 0.0],
    }


class KickOnPolicyRunner(BoosterOnPolicyRunner):
    def export_policy_to_onnx(
        self, path: str, filename: str = "policy.onnx", verbose: bool = False
    ) -> None:
        super().export_policy_to_onnx(path, filename, verbose)
        onnx_path = str(Path(path) / filename)
        attach_base_metadata(self.env.unwrapped, onnx_path)
        attach_exclusion_metadata(self.env.unwrapped, onnx_path)
        attach_metadata_to_onnx(onnx_path, kick_metadata())
