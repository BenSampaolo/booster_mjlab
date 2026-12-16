"""Shared, kinematically checked arm routes through the default pose."""

import copy
import itertools
import math

import mujoco
import numpy as np

ARM_CLEARANCE = 0.02
ARM_SPEED_RANGE = (0.5, 2.0)
_PATH_RESOLUTION = 0.02  # Maximum joint-angle increment between clearance samples.


class ArmMotionLibrary:
    """Check collision geometry without stepping or modifying the training worlds.

    Routes are checked at the default leg pose and nine head orientations. Actual
    moving-body clearance is not guaranteed by these nominal, sampled paths.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        joint_ids: np.ndarray,
        head_ids: np.ndarray,
        hand_site_ids: np.ndarray,
        neutral_qpos: np.ndarray,
        limits: np.ndarray,
    ) -> None:
        self.model = copy.copy(model)
        self.data = mujoco.MjData(self.model)
        self.qpos_ids = model.jnt_qposadr[joint_ids].copy()
        self.head_qpos_ids = model.jnt_qposadr[head_ids].copy()
        self.hand_site_ids = hand_site_ids.copy()
        self.head_geoms = np.flatnonzero(
            np.isin(model.geom_bodyid, model.jnt_bodyid[head_ids])
            & ((model.geom_contype | model.geom_conaffinity) != 0)
        )
        self.neutral_qpos = neutral_qpos.copy()
        self.neutral = neutral_qpos[self.qpos_ids].copy()
        self.limits = limits.copy()
        arm_bodies = set(model.jnt_bodyid[joint_ids].tolist())
        self.arm_geoms = np.zeros(model.ngeom, dtype=bool)
        for geom, body in enumerate(model.geom_bodyid):
            while body:
                if body in arm_bodies:
                    self.arm_geoms[geom] = True
                    break
                body = model.body_parentid[body]
        self.model.geom_margin[self.arm_geoms] = ARM_CLEARANCE
        self.model.geom_gap[self.arm_geoms] = 0.0
        self.head_poses = np.radians(
            list(itertools.product((-30, 0, 30), (-10, 0, 10)))
        )

        if not self.path_is_clear(
            neutral_qpos, self.neutral, self.neutral, sweep_head=True
        ):
            raise ValueError("Default arm pose does not satisfy the 2 cm clearance")
        rng = np.random.default_rng(42)
        goals = []
        for _ in range(4096):
            # Equal coverage of neither/left/right/both hands above the head.
            goal = self._sample_goal(rng, len(goals) // 64)
            if goal is not None and self.path_is_clear(
                neutral_qpos, self.neutral, goal, sweep_head=True
            ):
                goals.append(goal)
                if len(goals) == 256:
                    break
        if len(goals) != 256:
            raise ValueError("Could not find 256 clear arm routes within soft limits")
        self.goals = np.asarray(goals)

    def _sample_goal(
        self, rng: np.random.Generator, category: int
    ) -> np.ndarray | None:
        desired = np.array((category & 1, category & 2), dtype=bool)
        goal = rng.uniform(self.limits[:, 0], self.limits[:, 1])
        self.data.qpos[:] = self.neutral_qpos
        for _ in range(256):
            self.data.qpos[self.qpos_ids] = goal
            mujoco.mj_kinematics(self.model, self.data)
            head_top = np.max(
                self.data.geom_xpos[self.head_geoms, 2]
                + self.model.geom_rbound[self.head_geoms]
            )
            above = self.data.site_xpos[self.hand_site_ids, 2] > head_top
            if np.array_equal(above, desired):
                return goal
            # K1 arm order is four left joints, then four right joints. Resample
            # only the unsatisfied side instead of rejecting rare two-arm poses.
            retry = np.repeat(above != desired, 4)
            goal[retry] = rng.uniform(self.limits[retry, 0], self.limits[retry, 1])
        return None

    def _pose_is_clear(self) -> bool:
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        return not any(
            contact.dist < ARM_CLEARANCE
            and (self.arm_geoms[contact.geom1] or self.arm_geoms[contact.geom2])
            for contact in self.data.contact
        )

    def path_is_clear(
        self,
        qpos: np.ndarray,
        start: np.ndarray,
        goal: np.ndarray,
        *,
        sweep_head: bool = False,
    ) -> bool:
        if not np.isfinite(qpos).all() or not np.isfinite([start, goal]).all():
            return False
        if np.any(np.minimum(start, goal) < self.limits[:, 0]) or np.any(
            np.maximum(start, goal) > self.limits[:, 1]
        ):
            return False
        self.data.qpos[:] = qpos
        count = max(1, math.ceil(np.max(np.abs(goal - start)) / _PATH_RESOLUTION))
        # Reject bad endpoints before checking the more expensive interior.
        fractions = itertools.chain((0.0, 1.0), (i / count for i in range(1, count)))
        for fraction in fractions:
            self.data.qpos[self.qpos_ids] = start + fraction * (goal - start)
            if sweep_head:
                for head in self.head_poses:
                    self.data.qpos[self.head_qpos_ids] = head
                    if not self._pose_is_clear():
                        return False
            elif not self._pose_is_clear():
                return False
        return True
