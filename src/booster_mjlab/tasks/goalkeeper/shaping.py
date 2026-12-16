"""Goalkeeper positioning and command-gated approach/strike shaping."""

import math

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

from .curriculum import progress


def scheduled_penalty(env, penalty):
    return penalty(env) * (1.0 + 2.0 * progress(env, "penalties"))


def positioning(env):
    origin = env.scene.env_origins[:, :2]
    ball = env.scene["ball"].data.root_link_pos_w[:, :2] - origin
    robot = env.scene["robot"].data.root_link_pos_w[:, :2] - origin
    target = ball * (0.8 / (1.2**2 + ball.square().sum(-1, keepdim=True)).sqrt())
    radius = 2.0 - 1.5 * progress(env, "positioning")
    squared_error = (robot - target).square().sum(-1)
    # exp(log(.99) * (distance/radius)^6): exactly 99% at the radius,
    # flat inside it, but substantially steeper than a Gaussian outside it.
    reward = torch.exp(math.log(0.99) * (squared_error / radius**2).pow(3))
    active = env.command_manager.get_term("kick").active
    return torch.where(active, 0.0, reward)


def _command(env):
    from .mdp import state

    state(env).update(env)
    return env.command_manager.get_term("kick")


def _direction(env, command):
    delta = (command.target + env.scene.env_origins[:, :2]
             - env.scene["ball"].data.root_link_pos_w[:, :2])
    return delta / delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)


class Approach:
    """Signed stance-potential progress, never a reward for merely remaining nearby."""

    def __init__(self, cfg, env):
        del cfg
        self.previous = torch.zeros(env.num_envs, device=env.device)
        self.request = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
        self.eligible = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.request[ids] = -1
        self.eligible[ids] = False

    def __call__(self, env):
        command = _command(env)
        robot = env.scene["robot"].data
        ball = env.scene["ball"].data.root_link_pos_w[:, :2]
        direction = _direction(env, command)
        perpendicular = torch.stack((-direction[:, 1], direction[:, 0]), -1)
        center = ball - 0.35 * direction
        stances = torch.stack((center + 0.06 * perpendicular, center - 0.06 * perpendicular), 1)
        distance = (robot.root_link_pos_w[:, None, :2] - stances).norm(dim=-1).amin(dim=1)
        vector = torch.cat((direction, torch.zeros_like(direction[:, :1])), -1)
        local = quat_apply_inverse(yaw_quat(robot.root_link_quat_w), vector)
        heading_error = torch.atan2(local[:, 1], local[:, 0]).abs()
        potential = -(distance + 0.25 * heading_error)
        # Do not train pursuit of arbitrarily distant false requests.
        eligible = (command.active & (command.age < 0)
                    & ((ball - robot.root_link_pos_w[:, :2]).norm(dim=-1) <= 1.5))
        valid = eligible & self.eligible & (self.request == command.request_id)
        rate = ((potential - self.previous) / env.step_dt).clamp(-1, 1)
        result = torch.where(valid, rate, 0.0)
        self.previous.copy_(potential)
        self.request.copy_(command.request_id)
        self.eligible.copy_(eligible)
        return result


class DirectedStrike:
    """Capture pre-contact foot swing; pay once with the existing measured outcome.

    Unlike the kick task, this does not change which contacts qualify as outcomes.
    """

    def __init__(self, cfg, env):
        del cfg
        self.previous = torch.zeros(env.num_envs, device=env.device)
        self.strike = torch.zeros_like(self.previous)
        self.request = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.previous[ids] = self.strike[ids] = 0
        self.request[ids] = -1

    def __call__(self, env, asset_cfg):
        command = _command(env)
        same = self.request == command.request_id
        self.strike *= same
        first_contact = command.active & (command.samples == 1) & (command.age >= 0)
        self.strike.copy_(torch.where(first_contact, self.previous * same, self.strike))
        robot = env.scene[asset_cfg.name].data
        position = robot.site_pos_w[:, asset_cfg.site_ids]
        velocity = robot.site_lin_vel_w[:, asset_cfg.site_ids, :2]
        direction = _direction(env, command)[:, None, :]
        offset = position - robot.root_link_pos_w[:, None, :]
        carried = robot.root_link_lin_vel_w[:, None, :] + torch.cross(
            robot.root_link_ang_vel_w[:, None, :].expand_as(offset), offset, dim=-1)
        relative = velocity - carried[:, :, :2]
        speed = ((relative * direction).sum(-1) / command.speed[:, None]).clamp(0, 1)
        unit_velocity = velocity / velocity.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        alignment = (unit_velocity * direction).sum(-1).clamp(0, 1)
        to_ball = env.scene["ball"].data.root_link_pos_w[:, None, :2] - position[:, :, :2]
        distance = to_ball.norm(dim=-1)
        toward_ball = (unit_velocity * to_ball / distance[:, :, None].clamp_min(1e-6)).sum(-1).clamp(0, 1)
        score = speed * alignment.square() * toward_ball.square() * (distance <= 0.3)
        precontact = command.active & (command.age < 0)
        self.previous.copy_(score.amax(dim=1) * precontact)
        self.request.copy_(command.request_id)
        # bonus is a one-step outcome pulse, cleared by cancel/reset. Weight by
        # outcome quality so a poorly aimed body touch cannot earn a full swing bonus.
        return self.strike * command.bonus / env.step_dt
