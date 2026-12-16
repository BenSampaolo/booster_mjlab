"""Batched goalkeeper state, sampling, observations, and reward terms."""

import math

import torch
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz, yaw_quat

from booster_mjlab.environment.ball.sphere import BALL_RADIUS

from .curriculum import progress
from .geometry import (
    HALF_WIDTH,
    clearance_event,
    crossed_goal,
    outside_area,
    termination_probability,
)


class ShotState:
    def __init__(self, env):
        n, device = env.num_envs, env.device
        self.kick_episode = torch.zeros(n, dtype=torch.bool, device=device)
        self.touched = torch.zeros(n, dtype=torch.bool, device=device)
        self.eligible = torch.zeros_like(self.touched)
        self.paid = torch.zeros_like(self.touched)
        self.conceded = torch.zeros_like(self.touched)
        self.flat = torch.zeros_like(self.touched)
        self.contact_bonus = torch.zeros(n, device=device)
        self.clearance_bonus = torch.zeros_like(self.contact_bonus)
        self.age = torch.full_like(self.contact_bonus, 1e6)
        self.previous_speed = torch.zeros_like(self.contact_bonus)
        self.previous_position = torch.zeros((n, 3), device=device)
        self.load = torch.zeros_like(env.scene["robot"].data.joint_pos)
        self.tick = None

    def update(self, env):
        tick = (env._sim_step_counter, env.common_step_counter)
        if tick == self.tick:
            return
        self.tick = tick
        ball = env.scene["ball"].data
        position = ball.root_link_pos_w - env.scene.env_origins
        speed = ball.root_link_lin_vel_w[:, 1]
        history = env.scene["ball_robot_contact"].data.force_history
        contact = history.norm(dim=-1).flatten(1).amax(dim=1) > 0.1
        active = env.episode_length_buf > 0
        contact &= active
        self.conceded |= (
            crossed_goal(self.previous_position, position, BALL_RADIUS) & active
        )
        command = env.command_manager.get_term("kick")
        commanded = command.active.clone()
        foot_history = env.scene["ball_foot_contact"].data.force_history
        nonfoot_history = env.scene["ball_nonfoot_contact"].data.force_history
        foot_contact = foot_history.norm(dim=-1).flatten(1).amax(dim=1) > 0.1
        nonfoot_contact = nonfoot_history.norm(dim=-1).flatten(1).amax(dim=1) > 0.1
        command.record_contact(
            foot_contact & active, self.conceded, nonfoot_contact=nonfoot_contact & active
        )
        self.contact_bonus = (contact & ~self.touched & ~self.conceded & ~commanded).float()
        self.touched |= contact
        self.age += env.step_dt
        qualifying = contact & (self.previous_speed <= 0.01)
        self.age[qualifying] = 0.0
        self.eligible, cleared = clearance_event(
            qualifying, self.previous_speed, speed, self.eligible, self.paid, self.age
        )
        cleared &= active & ~self.conceded
        self.clearance_bonus = (cleared & ~commanded).float()
        self.paid |= cleared
        self.previous_speed.copy_(speed)
        self.previous_position.copy_(position)
        # Sustained squared torque is a load proxy, not a calibrated thermal model.
        torque = joint_torque(env)
        self.load.lerp_(torque.square(), 1.0 - math.exp(-env.step_dt / 2.0))


def state(env):
    # Observation dimensions are probed before the first environment reset.
    if not hasattr(env, "goalkeeper_state"):
        env.goalkeeper_state = ShotState(env)
    return env.goalkeeper_state


def reset_shot(env, env_ids):
    ids = resolve_env_ids(env, env_ids)
    s = state(env)
    n, p = len(ids), progress(env, "reset")
    spawn = progress(env, "spawn")
    air = progress(env, "airborne")

    def uniform(low, high):
        return torch.empty(n, device=env.device).uniform_(low, high)

    robot = env.scene["robot"]
    root = robot.data.default_root_state[ids].clone()
    root[:, :3] += env.scene.env_origins[ids]
    root[:, 0] += uniform(-0.15 - 0.35 * p, 0.15 + 0.35 * p)
    root[:, 1] += uniform(0.25, 0.65)
    yaw = uniform(-0.1 - 0.3 * p, 0.1 + 0.3 * p) + math.pi / 2
    root[:, 3:7] = quat_from_euler_xyz(
        torch.zeros_like(yaw), torch.zeros_like(yaw), yaw
    )
    root[:, 7:] = 0
    robot.write_root_state_to_sim(root, env_ids=ids)

    ball = torch.zeros((n, 13), device=env.device)
    ball[:, 3] = 1
    ball[:, 0] = uniform(-0.4 - 3.6 * spawn, 0.4 + 3.6 * spawn)
    ball[:, 1] = uniform(1.0, 2.0 + 2.0 * spawn)
    airborne = uniform(0, 1) < 0.35 * air
    ball[:, 2] = BALL_RADIUS + 0.002 + airborne * uniform(0.0, 1.2 * air)
    # Most shots target the mouth; misses and arbitrary directions persist at all levels.
    target = uniform(-HALF_WIDTH, HALF_WIDTH)
    miss = uniform(0, 1) < 0.1
    target = torch.where(miss, uniform(-3.0, 3.0), target)
    velocity = torch.stack(
        (target - ball[:, 0], -ball[:, 1], torch.zeros(n, device=env.device)), -1
    )
    velocity /= velocity.norm(dim=-1, keepdim=True)
    outgoing = uniform(0, 1) < 0.05
    angle = uniform(-math.pi, math.pi)
    velocity[outgoing, 0] = angle[outgoing].cos()
    velocity[outgoing, 1] = angle[outgoing].sin()
    velocity[:, 2] = airborne * uniform(-0.25, 0.6)
    velocity /= velocity.norm(dim=-1, keepdim=True)
    velocity *= uniform(0.3, 2.0 + 5.0 * progress(env, "incoming"))[:, None]
    # One third commanded, preserving the reachable/false-command ratio of 55:10.
    scenario = uniform(0, 1)
    s.kick_episode[ids] = scenario < 1 / 3
    nearby = scenario < (1 / 3) * (55 / 65)
    # Include nearby uncommanded balls; the command, not proximity, requests a kick.
    nearby |= scenario > 0.9
    ball[nearby, 0] = root[nearby, 0] - env.scene.env_origins[ids[nearby], 0] + uniform(-0.35, 0.35)[nearby]
    ball[nearby, 1] = root[nearby, 1] - env.scene.env_origins[ids[nearby], 1] + uniform(0.25, 0.55)[nearby]
    ball[nearby, 2] = BALL_RADIUS + 0.002
    velocity[nearby] = 0
    rolling = nearby & (uniform(0, 1) < 0.3)
    velocity[:, :2] = torch.where(rolling[:, None], torch.empty((n, 2), device=env.device).uniform_(-0.3, 0.3), velocity[:, :2])
    ball[:, 7:10] = velocity
    ball[:, 10] = -velocity[:, 1] / BALL_RADIUS
    ball[:, 11] = velocity[:, 0] / BALL_RADIUS
    s.previous_position[ids] = ball[:, :3]
    s.previous_speed[ids] = velocity[:, 1]
    ball[:, :3] += env.scene.env_origins[ids]
    env.scene["ball"].write_root_state_to_sim(ball, env_ids=ids)
    for value in (s.touched, s.eligible, s.paid, s.conceded):
        value[ids] = False
    s.flat[ids] = uniform(0, 1) < 0.5
    s.contact_bonus[ids] = s.clearance_bonus[ids] = 0
    s.age[ids] = 1e6
    s.load[ids] = 0


def opponent_kick(env, env_ids):
    """Sparse interval event: no opponent simulation or per-step collision search."""
    ids = resolve_env_ids(env, env_ids)
    s = state(env)
    p = progress(env, "opponent")
    ball = env.scene["ball"]
    position = ball.data.root_link_pos_w[ids] - env.scene.env_origins[ids]
    chance = torch.where(position[:, 2] < 0.5, 0.3 * p, 0.05 * p)
    chosen = (
        (torch.rand(len(ids), device=env.device) < chance)
        & (position[:, 1] > 1.0)
        & ~s.conceded[ids]
        & ~env.command_manager.get_term("kick").active[ids]
    )
    ids = ids[chosen]
    position = position[chosen]
    velocity = torch.zeros((len(ids), 6), device=env.device)
    target = torch.empty(len(ids), device=env.device).uniform_(-2.5, 2.5)
    velocity[:, 0] = target - position[:, 0]
    velocity[:, 1] = -position[:, 1]
    velocity[:, 2] = torch.empty(len(ids), device=env.device).uniform_(-0.3, 0.8)
    velocity[:, :3] /= velocity[:, :3].norm(dim=-1, keepdim=True).clamp_min(1e-6)
    velocity[:, :3] *= torch.empty((len(ids), 1), device=env.device).uniform_(
        0.3, 2.0 + 5.0 * p
    )
    ball.write_root_link_velocity_to_sim(velocity, env_ids=ids)
    s.eligible[ids] = False
    s.age[ids] = 1e6
    s.previous_speed[ids] = velocity[:, 1]


def ball_observation(env, noisy=False):
    robot, ball = env.scene["robot"].data, env.scene["ball"].data
    heading = yaw_quat(robot.root_link_quat_w)
    position = quat_apply_inverse(heading, ball.root_link_pos_w - robot.root_link_pos_w)
    velocity = quat_apply_inverse(heading, ball.root_link_lin_vel_w)
    result = torch.cat((position, velocity), -1)
    if noisy:
        result += (torch.rand_like(result) * 2 - 1) * result.new_tensor(
            [0.03] * 3 + [0.15] * 3
        )
    # Mask after noise so missing components remain exactly zero.
    result[:, 2] = torch.where(state(env).flat, 0.0, result[:, 2])
    result[:, 5] = torch.where(state(env).flat, 0.0, result[:, 5])
    return result


def goal_pose(env):
    robot = env.scene["robot"].data
    position = robot.root_link_pos_w - env.scene.env_origins
    q = robot.root_link_quat_w
    yaw = torch.atan2(
        2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
        1 - 2 * (q[:, 2].square() + q[:, 3].square()),
    )
    error = yaw - math.pi / 2
    error = torch.atan2(error.sin(), error.cos())
    return torch.stack((position[:, 0], position[:, 1], error), -1)


def outside(env):
    pos = env.scene["robot"].data.root_link_pos_w - env.scene.env_origins
    return outside_area(pos[:, 0], pos[:, 1])


def failure(env):
    s = state(env)
    s.update(env)
    # Both hazards are per second, independent of control frequency.
    conceded = s.conceded & (
        torch.rand(env.num_envs, device=env.device)
        < termination_probability(env.step_dt, 0.25)
    )
    gravity = env.scene["robot"].data.projected_gravity_b
    fall_progress = progress(env, "fall")
    tilt_limit = math.radians(30 + 40 * fall_progress)
    fallen = gravity[:, 2] > -math.cos(tilt_limit)
    mean_fall_time = 0.1 + 3.9 * fall_progress
    falling = fallen & (
        torch.rand(env.num_envs, device=env.device)
        < termination_probability(env.step_dt, mean_fall_time)
    )
    return conceded | falling


def tracked(env, field, event=False):
    s = state(env)
    s.update(env)
    value = getattr(s, field).float()
    # Manager rewards are dt-scaled; bonuses must be invariant to control rate.
    return value / env.step_dt if event else value


def alive(env):
    return torch.ones(env.num_envs, device=env.device)


def goal_contact(env):
    force = env.scene["robot_goal_contact"].data.force_history
    return force.norm(dim=-1).amax(dim=-1).sum(dim=1)


def upright(env):
    gravity = env.scene["robot"].data.projected_gravity_b
    tilt = gravity[:, :2].square().sum(dim=-1)
    return torch.exp(-tilt / 0.25) * (-gravity[:, 2]).clamp(0, 1)


def foot_slip(env, asset_cfg):
    contact = env.scene["feet_ground_contact"].data.found > 0
    velocity = env.scene[asset_cfg.name].data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
    return (velocity.square().sum(dim=-1) * contact).sum(dim=-1)


def posture(env):
    robot = env.scene["robot"].data
    error = (robot.joint_pos - robot.default_joint_pos).square()
    action = env.action_manager.get_term("joint_pos")
    error[:, action.arm_ids] *= ~action.arm_override[:, None]
    distance = (env.scene["ball"].data.root_link_pos_w - robot.root_link_pos_w).norm(
        dim=-1
    )
    return error.sum(-1) * (0.2 + 0.8 * (distance / 3.0).clamp(max=1))


def motion(env):
    action = env.action_manager.get_term("joint_pos")
    delta = (env.action_manager.action - env.action_manager.prev_action).square()
    delta[:, action.arm_action_ids] *= 3.0 * action.arm_rate_valid[:, None]
    return delta.sum(-1)


def joint_torque(env):
    return env.sim.data.qfrc_actuator[:, env.scene["robot"].indexing.joint_v_adr]


def energy(env):
    return (joint_torque(env) * env.scene["robot"].data.joint_vel).abs().sum(-1)


def tiredness(env):
    state(env).update(env)
    return state(env).load.sum(-1)
