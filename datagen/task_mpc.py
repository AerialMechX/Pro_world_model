from __future__ import annotations
from dataclasses import asdict, dataclass, fields
from pathlib import Path
import math
import numpy as np
import torch
import yaml
from mpc import (P, V, Q, W, J, JD, F, STATE_SIZE, MPC, qmul, rotate, end_effector, constraint_excess, envelope_violations)

@dataclass
class TaskWeights:

    ee_position: float = 100.
    ee_orientation: float = 0.  # position-only task by default; not arbitrary 6D pose feasibility
    ee_velocity: float = 3.
    base_position: float = 2.
    base_orientation: float = .2
    base_velocity: float = 2.
    base_rate: float = .03
    joint_posture: float = .1
    joint_velocity: float = .02
    control: float = .02
    slew: float = .02
    terminal: float = 1.
    barrier: float = 100.
    support: float = .1
    support_sigma: float = 4.

@dataclass
class Task:
    base: torch.Tensor             # B x H x 18 preferred state, weak regularizer
    ee_position: torch.Tensor      # B x H x 3 independent world-frame task target
    ee_quaternion: torch.Tensor    # B x H x 4, wxyz
    ee_velocity: torch.Tensor      # B x H x 3, world frame
    activation: torch.Tensor       # B x H task weights (navigation/task scheduling)

def read_weights(path):
    values = yaml.safe_load(Path(path).read_text()) or {}
    if set(values) - {f.name for f in fields(TaskWeights)}:
        raise ValueError("unknown paper task-cost setting")
    result = TaskWeights(**values)
    if any(not math.isfinite(v) or v < 0 for v in asdict(result).values()) or result.support_sigma <= 0:
        raise ValueError("task weights must be finite/nonnegative, support sigma positive")
    return result

def conjugate(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)

def rotation_error(actual, desired):
    'Log(R_actual^T R_desired), principal SO(3) tangent vector (Eq. 28).'
    error = qmul(conjugate(actual), desired)
    error = error / error.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    error = torch.where(error[..., :1] < 0, -error, error)
    vector, scalar = error[..., 1:], error[..., :1]
    length = vector.norm(dim=-1, keepdim=True)
    scale = 2 * torch.atan2(length, scalar) / length.clamp_min(1e-7)
    scale = torch.where(length < 1e-5, 2 / scalar.clamp_min(1e-7), scale)
    return vector * scale

def pose_error(position, quaternion, desired_position, desired_quaternion):
    """SE(3) logarithm Log(M_actual^-1 M_desired), Eq. (30), [rho, phi]."""
    phi = rotation_error(quaternion, desired_quaternion)
    translation = rotate(quaternion, desired_position-position, inverse=True)
    theta2 = phi.square().sum(-1, keepdim=True)
    theta = theta2.clamp_min(1e-12).sqrt()
    coefficient = (1 - .5*theta/torch.tan(.5*theta).clamp_min(1e-8)) / theta2.clamp_min(1e-8)
    coefficient = torch.where(theta2 < 1e-4, 1/12 + theta2/720, coefficient)
    cross = torch.cross(phi, translation, dim=-1)
    rho = translation - .5*cross + coefficient*torch.cross(phi, cross, dim=-1)
    return torch.cat((rho, phi), -1)

def ee_orientation(states):
    angle = states[..., J].sum(-1) / 2
    joint_q = torch.stack((torch.cos(angle), torch.zeros_like(angle),
                           torch.sin(angle), torch.zeros_like(angle)), -1)
    return qmul(states[..., Q], joint_q)

def ee_velocity(states, sheet):
    """World-frame Jacobian velocity: v + R(omega x r + J_arm qdot)."""
    from mpc import arm_position, pitch
    q1, q2 = states[..., J].unbind(-1)
    d1, d2 = states[..., JD].unbind(-1)

    def turned(vector, angle):
        x, _, z = (float(v) for v in vector)
        return pitch((x, 0., z), angle + math.pi / 2)
    derivative = (turned(sheet['arm']['elbow_position'], q1) * d1[..., None]
                  + turned(sheet['arm']['end_effector_position'], q1 + q2) * (d1 + d2)[..., None])
    local = torch.cross(states[..., W], arm_position(states[..., J], sheet), dim=-1) + derivative
    return states[..., V] + rotate(states[..., Q], local)

class PaperCost:
    'Eqs. (2), (27)-(31); quadratic limit barriers inspired by Eq. (34).'
    def __init__(self, config, sheet, weights=None):
        self.c, self.sheet, self.w = config, sheet, weights or TaskWeights()

    def __call__(self, states, actions, previous, task):
        c, w = self.c, self.w
        ee = end_effector(states, self.sheet)
        pose = pose_error(ee, ee_orientation(states), task.ee_position, task.ee_quaternion)

        displacement = pose[..., :3] if w.ee_orientation else task.ee_position-ee
        sq = lambda x: x.square().sum(-1)
        operational = (w.ee_position*sq(displacement) + w.ee_orientation*sq(pose[..., 3:])
                       + w.ee_velocity*sq(ee_velocity(states, self.sheet)-task.ee_velocity))
        state_cost = (w.base_position*sq(states[..., P]-task.base[..., P])
                      + w.base_orientation*sq(rotation_error(states[..., Q], task.base[..., Q]))
                      + w.base_velocity*sq(states[..., V]-task.base[..., V])
                      + w.base_rate*sq(states[..., W]-task.base[..., W])
                      + w.joint_posture*sq(states[..., J]-task.base[..., J])
                      + w.joint_velocity*sq(states[..., JD]-task.base[..., JD]))
        equilibrium = torch.cat((torch.zeros_like(actions[..., :3]),
                                  actions.new_full((*actions.shape[:2], 1), c.mass*9.81),
                                  task.base[..., J].expand(*actions.shape[:2], 2)), -1)
        scale = actions.new_tensor([1., 1., .5, 10., .5, .5])
        effort = sq((actions-equilibrium)/scale)
        delta = torch.diff(torch.cat((previous[:, None], actions), 1), dim=1)/scale
        up = 1-2*(states[..., 7].square()+states[..., 8].square())
        lower, upper = states.new_tensor(c.joint_lower), states.new_tensor(c.joint_upper)
        violations = torch.cat((
            torch.relu(math.cos(math.radians(c.max_tilt_deg))-up)[..., None],
            torch.relu(c.min_ee_height-ee[..., 2])[..., None],
            torch.relu((states[..., P]-task.base[..., P]).norm(dim=-1)-c.max_position_error)[..., None],
            torch.relu(lower-states[..., J]), torch.relu(states[..., J]-upper),
            torch.relu(states[..., JD].abs()-c.joint_velocity_limit),
            envelope_violations(states, c)), -1)
        task_cost = task.activation*operational + state_cost
        running = task_cost + w.control*effort + w.slew*sq(delta) + w.barrier*sq(violations)
        total = c.dt*running.sum(-1) + w.terminal*(task_cost[:, -1] + w.barrier*sq(violations[:, -1]))
        feasible = (violations <= 1e-6).all(dim=(-1, -2)) & torch.isfinite(states).all(dim=(-1, -2))
        return total, feasible

class PaperMPC(MPC):
    'Existing CEM search with the same independent frame task as the policy.'
    def __init__(self, config, sheet, world=None, correction=None, device='cpu', weights=None, dynamics=None):
        super().__init__(config, sheet, world, correction, device, dynamics)
        self.paper_cost = PaperCost(config, sheet, weights)
        self.task = None

    def cost(self, states, actions, reference, previous):
        if self.task is None:
            raise ValueError('use plan_task with an independent end-effector goal')
        cost, feasible = self.paper_cost(states, actions, previous, self.task)
        if self.c.constraint_grace_steps:

            self.excess = constraint_excess(states, self.c, self.sheet, self.task.base[..., P], self.lower[4:6],
                                            self.upper[4:6])
            feasible = (self.excess <= 0) & torch.isfinite(states).all(dim=(-1, -2))
        else:
            self.excess = torch.where(feasible, torch.zeros_like(cost), torch.ones_like(cost))
        self.raw_cost = cost
        return cost.masked_fill(~feasible, float('inf')), feasible

    def predict_cost(self, state, candidates, previous, reference, latent):

        predictions = self.dynamics.rollout(state, candidates, previous, latent)
        return self.score(predictions, candidates, reference, previous)

    def plan_task(self, state, observations, past_actions, task):
        h = self.c.horizon
        for name, shape in (('base', (1, h, STATE_SIZE)), ('ee_position', (1, h, 3)),
                            ('ee_quaternion', (1, h, 4)), ('ee_velocity', (1, h, 3)),
                            ('activation', (1, h))):
            tensor = getattr(task, name)
            if tensor.shape != shape or not torch.isfinite(tensor).all() or tensor.device != self.lower.device:
                raise ValueError(f'invalid task {name} dimensions, device or values')
        if (task.activation < 0).any():
            raise ValueError('task activation must be nonnegative')
        for quaternion in (task.base[..., Q], task.ee_quaternion):
            if (quaternion.norm(dim=-1)-1).abs().max() > 1e-3:
                raise ValueError('task quaternion must be normalized')
        self.task = task
        from mpc import yaw
        base = task.base[0]
        reference = torch.cat((base[:, P], base[:, V], torch.zeros_like(base[:, V]),
                               yaw(base[:, Q])[:, None], base[:, 12:13], base[:, J]), -1)
        return super().plan(state, observations, past_actions, reference)

