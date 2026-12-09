"""Kernels mirroring :mod:`phy_simulator.models.servo` (``ServoModel`` and ``ServoBus``)."""

from __future__ import annotations

import numpy as np

from .._jit import jit
from .. import layout as L
from .blas import tanh2
from .math3d import clip, clip_bounds, maximum, py_min, sign

@jit
def clamp_goal_joint(p, pi, j, goal):
    """Mirrors ``ServoModel.clamp_goal`` for joint ``j``."""
    if pi[L.PI_SV_POSITION_MODE + j] != 0:
        return clip_bounds(goal, p[L.P_LOWER + j], p[L.P_UPPER + j])
    limit = p[L.P_SV_CURRENT_LIMIT + j]
    return clip_bounds(goal, -limit, limit)

@jit
def _engagement(p, j, penetration):
    fraction = clip(penetration / p[L.P_SV_STOP_TRANSITION + j], 0.0, 1.0)
    return fraction * fraction * (3.0 - 2.0 * fraction)

@jit
def friction_smoothing(p, nat, qd0, qd1):
    """``np.tanh(qd / smoothing)`` for both joints, from NumPy's float64 loop."""
    return tanh2(nat, qd0 / p[L.P_SV_SMOOTHING], qd1 / p[L.P_SV_SMOOTHING + 1])

@jit
def output_joint(p, pi, j, q, qd, goal, reference, integral, smoothed):
    """Mirrors ``ServoModel.output`` for joint ``j``; ``smoothed`` is its ``tanh(qd / smoothing)``.

    Returns ``(joint_torque, motor_torque, friction_torque, end_stop_torque, current, pwm)``.
    """
    stall = p[L.P_SV_STALL + j]
    slope = p[L.P_SV_SLOPE + j]
    torque_constant = p[L.P_SV_KT + j]
    current_limit = p[L.P_SV_CURRENT_LIMIT + j]
    demand = p[L.P_SV_KP + j] * (reference - q) - p[L.P_SV_KD + j] * qd + p[L.P_SV_KI + j] * integral
    pwm_position = clip(demand / stall, -1.0, 1.0)
    torque_position = stall * pwm_position - slope * qd
    requested_current = clip_bounds(goal, -current_limit, current_limit)
    torque_current = clip_bounds(torque_constant * requested_current, -stall - slope * qd, stall - slope * qd)
    motor = torque_position if pi[L.PI_SV_POSITION_MODE + j] != 0 else torque_current
    torque_limit = torque_constant * current_limit
    motor = clip_bounds(motor, -torque_limit, torque_limit)
    pwm = (motor + slope * qd) / stall
    friction = -p[L.P_SV_VISCOUS + j] * qd - p[L.P_SV_COULOMB + j] * smoothed
    penetration_low = maximum(p[L.P_LOWER + j] - q, 0.0)
    penetration_high = maximum(q - p[L.P_UPPER + j], 0.0)
    stiffness = p[L.P_SV_STOP_K + j]
    damping = p[L.P_SV_STOP_D + j]
    stop = (maximum(0.0, stiffness * penetration_low - damping * qd * _engagement(p, j, penetration_low))
            - maximum(0.0, stiffness * penetration_high + damping * qd * _engagement(p, j, penetration_high)))
    return motor + friction + stop, motor, friction, stop, motor / torque_constant, pwm

@jit
def output_into(p, pi, nat, s, res):
    """``ServoModel.output`` of the state's servos, written into a dynamics result."""
    smoothed = friction_smoothing(p, nat, s[L.S_QD], s[L.S_QD + 1])
    for j in range(2):
        torque, motor, friction, stop, current, pwm = output_joint(
            p, pi, j, s[L.S_Q + j], s[L.S_QD + j], s[L.S_SERVO_GOAL + j],
            s[L.S_SERVO_REF + j], s[L.S_SERVO_INT + j], smoothed[j])
        res[L.R_SERVO_TORQUE + j] = torque
        res[L.R_SERVO_MOTOR + j] = motor
        res[L.R_SERVO_FRICTION + j] = friction
        res[L.R_SERVO_STOP + j] = stop
        res[L.R_SERVO_CURRENT + j] = current
        res[L.R_SERVO_PWM + j] = pwm

@jit
def advance_reference_joint(p, pi, j, reference, velocity, goal, dt):
    """Mirrors ``ServoModel.advance_reference`` for joint ``j``; returns ``(reference, velocity)``."""
    if pi[L.PI_SV_POSITION_MODE + j] == 0:
        return goal, 0.0
    limit_v = p[L.P_SV_PROFILE_V + j]
    limit_a = p[L.P_SV_PROFILE_A + j]
    if limit_v <= 0.0 and limit_a <= 0.0:
        return goal, 0.0
    error = goal - reference
    wanted = abs(error) / dt
    if limit_v > 0.0:
        wanted = py_min(wanted, limit_v)
    if limit_a > 0.0:
        wanted = py_min(wanted, np.sqrt(2.0 * limit_a * abs(error)))
    wanted *= sign(error)
    change = wanted - velocity
    if limit_a > 0.0:
        change = clip(change, -limit_a * dt, limit_a * dt)
    velocity += change
    step = velocity * dt
    if abs(step) >= abs(error):
        return goal, 0.0
    return reference + step, velocity

@jit
def advance_integral_joint(p, pi, j, integral, reference, q, dt):
    """Mirrors ``ServoModel.advance_integral`` for joint ``j``."""
    updated = integral + (reference - q) * dt
    if pi[L.PI_SV_POSITION_MODE + j] == 0:
        return 0.0
    bound = p[L.P_SV_INTEGRAL_BOUND + j]
    return clip_bounds(updated, -bound, bound)

@jit
def bus_reset(aux, iaux, goal0, goal1, time):
    """Mirrors ``ServoBus.reset``."""
    aux[L.A_BUS_NEXT] = time
    aux[L.A_BUS_NEXT + 1] = time
    iaux[L.IA_BUS_HEAD] = 0
    iaux[L.IA_BUS_HEAD + 1] = 0
    iaux[L.IA_BUS_LENGTH] = 0
    iaux[L.IA_BUS_LENGTH + 1] = 0
    aux[L.A_BUS_LATCHED] = goal0
    aux[L.A_BUS_LATCHED + 1] = goal1

@jit
def bus_update(p, aux, iaux, bus_time, bus_value, requested0, requested1, time):
    """Mirrors ``ServoBus.update``; ``bus_time``/``bus_value`` are (2, capacity) ring buffers.

    Returns ``(status, goal0, goal1)``.
    """
    tolerance = 1.0e-9
    capacity = bus_time.shape[1]
    for joint in range(2):
        requested = requested0 if joint == 0 else requested1
        if time + tolerance >= aux[L.A_BUS_NEXT + joint]:
            length = iaux[L.IA_BUS_LENGTH + joint]
            if length >= capacity:
                return L.ERR_QUEUE_OVERFLOW, 0.0, 0.0
            slot = (iaux[L.IA_BUS_HEAD + joint] + length) % capacity
            bus_time[joint, slot] = time + p[L.P_SV_LATENCY + joint]
            bus_value[joint, slot] = requested
            iaux[L.IA_BUS_LENGTH + joint] = length + 1
            while aux[L.A_BUS_NEXT + joint] <= time + tolerance:
                aux[L.A_BUS_NEXT + joint] += p[L.P_SV_BUS_PERIOD + joint]
        while iaux[L.IA_BUS_LENGTH + joint] > 0:
            head = iaux[L.IA_BUS_HEAD + joint]
            if not bus_time[joint, head] <= time + tolerance:
                break
            aux[L.A_BUS_LATCHED + joint] = bus_value[joint, head]
            iaux[L.IA_BUS_HEAD + joint] = (head + 1) % capacity
            iaux[L.IA_BUS_LENGTH + joint] -= 1
    return L.OK, aux[L.A_BUS_LATCHED], aux[L.A_BUS_LATCHED + 1]
