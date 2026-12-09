"""Kernels mirroring :mod:`phy_simulator.models.gripper` (``GripperActuator`` and ``GraspModel``)."""

from __future__ import annotations

import numpy as np

from .._jit import jit
from .. import layout as L
from .blas import arccos1, arcsin1, dot3, gemv, gemv_t, norm3, sandwich
from .contacts import payload_support_lever, payload_surface_wrench, support_point
from .math3d import (
    add3,
    clip,
    column,
    cross3,
    get3,
    get4,
    get9,
    normalize_quaternion,
    py_max,
    quaternion_conjugate,
    quaternion_multiply,
    quaternion_to_matrix_fast,
    scale3,
    sub3,
)

@jit
def actuator_target(p, command, current_target):
    """Mirrors ``GripperActuator.target``."""
    if command > p[L.P_GR_CLOSE_THRESHOLD]:
        return p[L.P_GR_MIN_OPENING]
    if command < p[L.P_GR_OPEN_THRESHOLD]:
        return p[L.P_GR_MAX_OPENING]
    return current_target

@jit
def actuator_step(p, opening, velocity, target, dt):
    """Mirrors ``GripperActuator.step``; returns ``(opening, velocity, acceleration)``."""
    frequency = p[L.P_GR_FREQUENCY]
    acceleration = (p[L.P_GR_FREQUENCY_SQUARED] * (target - opening)
                    - 2.0 * p[L.P_GR_DAMPING] * frequency * velocity)
    velocity += acceleration * dt
    opening += velocity * dt
    lower = p[L.P_GR_MIN_OPENING]
    upper = p[L.P_GR_MAX_OPENING]
    if opening <= lower:
        opening, velocity = lower, py_max(0.0, velocity)
    elif opening >= upper:
        opening, velocity = upper, (velocity if velocity < 0.0 else 0.0)
    return opening, velocity, acceleration

@jit
def object_width(p, pi, s, effector_quaternion):
    """Mirrors ``GraspModel.object_width``."""
    rotation = quaternion_to_matrix_fast(get4(s, L.S_PL_QUAT))
    jaw = column(quaternion_to_matrix_fast(effector_quaternion), 1)
    direction = gemv_t(rotation, jaw)
    return 2 * dot3(direction, support_point(p, pi, direction))

@jit
def gates(p, pi, nat, s, ee_position, ee_quaternion, ee_velocity):
    """Mirrors ``GraspModel.gates``; returns ``(status, satisfied, distance, relative_speed, orientation_error)``."""
    rotation = quaternion_to_matrix_fast(get4(s, L.S_PL_QUAT))
    grasp_offset = gemv(rotation, get3(p, L.P_PL_GRASP_POS))
    grasp_position = add3(get3(s, L.S_PL_POS), grasp_offset)
    distance = norm3(sub3(grasp_position, ee_position))
    relative_speed = norm3(sub3(add3(get3(s, L.S_PL_VEL), cross3(get3(s, L.S_PL_OMEGA), grasp_offset)),
                                ee_velocity))
    status, conjugate = quaternion_conjugate(ee_quaternion)
    if status != L.OK:
        return status, False, distance, relative_speed, 0.0
    status, relative = quaternion_multiply(conjugate, get4(s, L.S_PL_QUAT))
    if status != L.OK:
        return status, False, distance, relative_speed, 0.0
    orientation_error = 2.0 * arccos1(nat, clip(abs(relative[0]), 0.0, 1.0))
    if pi[L.PI_PL_CYLINDER] != 0:
        jaw_axis = column(quaternion_to_matrix_fast(ee_quaternion), 1)
        orientation_error = arcsin1(nat, clip(abs(dot3(jaw_axis, column(rotation, 2))), 0.0, 1.0))
    width = object_width(p, pi, s, ee_quaternion)
    satisfied = (s[L.S_PL_PRESENT] != 0.0
                 and not s[L.S_PL_ATTACHED] != 0.0
                 and width <= p[L.P_GR_MAX_OPENING]
                 and s[L.S_GRIP_OPEN] <= py_max(width + 0.002, p[L.P_GR_CAPTURE_OPENING])
                 and distance <= p[L.P_GR_CAPTURE_DISTANCE]
                 and relative_speed <= p[L.P_GR_CAPTURE_SPEED]
                 and orientation_error <= p[L.P_GR_CAPTURE_ORIENTATION])
    return L.OK, satisfied, distance, relative_speed, orientation_error

@jit
def capture_transform(s, ee_position, ee_quaternion):
    """Mirrors ``GraspModel.capture_transform``; returns ``(status, offset, quaternion)``."""
    zero = (0.0, 0.0, 0.0)
    status, normalized = normalize_quaternion(ee_quaternion)
    if status != L.OK:
        return status, zero, ee_quaternion
    rotation = quaternion_to_matrix_fast(normalized)
    offset = gemv_t(rotation, sub3(get3(s, L.S_PL_POS), ee_position))
    status, conjugate = quaternion_conjugate(ee_quaternion)
    if status != L.OK:
        return status, zero, ee_quaternion
    status, relative = quaternion_multiply(conjugate, get4(s, L.S_PL_QUAT))
    if status != L.OK:
        return status, zero, ee_quaternion
    status, relative = normalize_quaternion(relative)
    return status, offset, relative

@jit
def payload_pose(offset, grasp_quaternion, ee_position, ee_quaternion):
    """Mirrors ``GraspModel.payload_pose``; returns ``(status, position, orientation)``."""
    status, quaternion = normalize_quaternion(ee_quaternion)
    if status != L.OK:
        return status, ee_position, ee_quaternion
    position = add3(ee_position, gemv(quaternion_to_matrix_fast(quaternion), offset))
    status, product = quaternion_multiply(quaternion, grasp_quaternion)
    if status != L.OK:
        return status, position, ee_quaternion
    status, orientation = normalize_quaternion(product)
    return status, position, orientation

@jit
def holding_wrench(p, pi, s, linear_acceleration, angular_acceleration):
    """Mirrors ``GraspModel.holding_wrench``; returns ``(status, force, torque)`` norms."""
    magnitude = p[L.P_GRAVITY]
    gravity = (0.0, 0.0, -magnitude)
    payload_velocity = get3(s, L.S_PL_VEL)
    relative_air = sub3(sub3(payload_velocity, get3(p, L.P_WIND)), get3(s, L.S_GUST))
    force = add3(scale3(p[L.P_PL_MASS], sub3(linear_acceleration, gravity)),
                 scale3(p[L.P_PL_LINEAR_DRAG], relative_air))
    rotation = quaternion_to_matrix_fast(get4(s, L.S_PL_QUAT))
    inertia = sandwich(rotation, get9(p, L.P_PL_INERTIA))
    omega = get3(s, L.S_PL_OMEGA)
    torque = add3(add3(gemv(inertia, angular_acceleration), cross3(omega, gemv(inertia, omega))),
                  scale3(p[L.P_PL_ANGULAR_DRAG], omega))
    status, conjugate = quaternion_conjugate(get4(s, L.S_GRASP_QUAT))
    if status != L.OK:
        return status, 0.0, 0.0
    status, effector_quaternion = quaternion_multiply(get4(s, L.S_PL_QUAT), conjugate)
    if status != L.OK:
        return status, 0.0, 0.0
    status, normalized = normalize_quaternion(effector_quaternion)
    if status != L.OK:
        return status, 0.0, 0.0
    lever = gemv(quaternion_to_matrix_fast(normalized), get3(s, L.S_GRASP_OFF))
    external_force, external_torque = payload_surface_wrench(
        p, pi, get3(s, L.S_PL_POS), payload_velocity, omega, payload_support_lever(p, pi, rotation))
    force = sub3(force, external_force)
    torque = sub3(torque, external_torque)
    torque = add3(torque, cross3(lever, force))
    return L.OK, norm3(force), norm3(torque)

@jit
def slips(p, pi, holding_force, holding_torque):
    """Mirrors ``GraspModel.slips``."""
    if pi[L.PI_GR_SLIP_ENABLED] == 0:
        return False
    return holding_force > p[L.P_GR_MAX_FORCE] or holding_torque > p[L.P_GR_MAX_TORQUE]
