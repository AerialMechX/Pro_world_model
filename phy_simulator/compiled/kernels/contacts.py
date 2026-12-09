"""Kernels mirroring :mod:`phy_simulator.models.contacts` and the ground/payload geometry
it uses (``GroundParameters.surface_height``, ``PayloadParameters.support_point``)."""

from __future__ import annotations

import math

import numpy as np

from .._jit import jit
from .. import layout as L
from .blas import gemm, gemv, gemv_t, norm2, norm3, sandwich, solve_vector
from .math3d import (
    add3,
    cross3,
    get3,
    get4,
    get9,
    isfinite3,
    py_max,
    py_min,
    quaternion_to_matrix_fast,
    scale3,
    sign,
    skew_fast,
    sub3,
)

_NEGATIVE_UP = (-0.0, -0.0, -1.0)

@jit
def surface_height(p, pi, position):
    """Mirrors ``GroundParameters.surface_height``."""
    if pi[L.PI_TABLE_ENABLED] != 0:
        if (abs(position[0] - p[L.P_TABLE_CENTER]) <= p[L.P_TABLE_HALF_SIZE]
                and abs(position[1] - p[L.P_TABLE_CENTER + 1]) <= p[L.P_TABLE_HALF_SIZE + 1]):
            return py_max(p[L.P_GROUND_HEIGHT], p[L.P_TABLE_HEIGHT])
    return p[L.P_GROUND_HEIGHT]

@jit
def support_point(p, pi, direction):
    """Mirrors ``PayloadParameters.support_point``."""
    half_x = p[L.P_PL_DIMS] / 2
    half_y = p[L.P_PL_DIMS + 1] / 2
    half_z = p[L.P_PL_DIMS + 2] / 2
    if pi[L.PI_PL_CYLINDER] == 0:
        d0 = 0.0 if abs(direction[0]) < 1e-10 else direction[0]
        d1 = 0.0 if abs(direction[1]) < 1e-10 else direction[1]
        d2 = 0.0 if abs(direction[2]) < 1e-10 else direction[2]
        return (sign(d0) * half_x, sign(d1) * half_y, sign(d2) * half_z)
    norm = norm2(direction[0], direction[1])
    if norm < 1e-10:
        x, y = 0.0, 0.0
    else:
        x = direction[0] * p[L.P_PL_DIMS] / (2 * norm)
        y = direction[1] * p[L.P_PL_DIMS] / (2 * norm)
    return (x, y, sign(direction[2]) * p[L.P_PL_HALF_HEIGHT])

@jit
def surface_penetration(p, pi, point, radius):
    """Mirrors ``contacts.surface_penetration``."""
    return surface_height(p, pi, point) + radius - point[2]

@jit
def compliant_surface_force(p, pi, point, velocity, radius):
    """Mirrors ``contacts.compliant_surface_force``."""
    penetration = surface_penetration(p, pi, point, radius)
    if pi[L.PI_GROUND_ENABLED] == 0 or penetration <= 0.0:
        return (0.0, 0.0, 0.0)
    normal = py_max(0.0, p[L.P_NORMAL_STIFFNESS] * penetration - p[L.P_NORMAL_DAMPING] * velocity[2])
    tx, ty = velocity[0], velocity[1]
    scale = p[L.P_FRICTION] * normal / (norm3((tx, ty, 0.0)) + p[L.P_FRICTION_SMOOTHING])
    return (0.0 * normal - scale * tx, 0.0 * normal - scale * ty, 1.0 * normal - scale * 0.0)

@jit
def payload_support_lever(p, pi, rotation):
    """Mirrors ``contacts.payload_support_lever``."""
    return gemv(rotation, support_point(p, pi, gemv_t(rotation, _NEGATIVE_UP)))

@jit
def payload_surface_wrench(p, pi, position, linear, angular, lever):
    """Mirrors ``contacts.payload_surface_wrench`` with the lever given."""
    force = compliant_surface_force(p, pi, add3(position, lever), add3(linear, cross3(angular, lever)), 0.0)
    return force, cross3(lever, force)

@jit
def vehicle_generalized_force(p, pi, position, rotation, velocity, omega, out):
    """Mirrors ``VehicleGroundContact.generalized_force``; adds into ``out[:8]`` from zero.

    Returns ``(active, penetration, normal_force)``.
    """
    for i in range(8):
        out[i] = 0.0
    if not (pi[L.PI_GROUND_ENABLED] != 0 and pi[L.PI_VEHICLE_CONTACT] != 0):
        return False, 0.0, 0.0
    deepest = 0.0
    total_normal = 0.0
    stiffness = p[L.P_NORMAL_STIFFNESS]
    damping = p[L.P_NORMAL_DAMPING]
    friction = p[L.P_FRICTION]
    smoothing = p[L.P_FRICTION_SMOOTHING]
    for index in range(pi[L.PI_N_LANDING]):
        point = get3(p, L.P_LANDING + 3 * index)
        offset_world = gemv(rotation, point)
        height = (position[2] + offset_world[2]) - surface_height(p, pi, add3(position, offset_world))
        if height >= 0.0:
            continue
        penetration = -height
        contact_velocity = add3(velocity, gemv(rotation, cross3(omega, point)))
        normal_force = stiffness * penetration - damping * contact_velocity[2]
        if normal_force <= 0.0:
            continue
        deepest = py_max(deepest, penetration)
        total_normal += normal_force
        force_world = (0.0 * normal_force, 0.0 * normal_force, 1.0 * normal_force)
        vz = contact_velocity[2]
        tangential = (contact_velocity[0] - 0.0 * vz, contact_velocity[1] - 0.0 * vz, vz - 1.0 * vz)
        speed = norm3(tangential)
        if friction > 0.0 and speed > 0.0:
            scale = friction * normal_force / (speed + smoothing)
            force_world = sub3(force_world, scale3(scale, tangential))
        out[0] += force_world[0]
        out[1] += force_world[1]
        out[2] += force_world[2]
        moment = cross3(point, gemv_t(rotation, force_world))
        out[3] += moment[0]
        out[4] += moment[1]
        out[5] += moment[2]
    return deepest > 0.0, deepest, total_normal

@jit
def gripper_height(p, pi, position):
    """Mirrors ``EndEffectorGroundContact._height``."""
    return position[2] - surface_height(p, pi, position) - p[L.P_GR_CONTACT_RADIUS]

@jit
def gripper_touching(p, pi, position):
    """Mirrors ``EndEffectorGroundContact.touching``."""
    return (pi[L.PI_GROUND_ENABLED] != 0 and pi[L.PI_GRIPPER_CONTACT] != 0
            and gripper_height(p, pi, position) < 0.0)

@jit
def gripper_contact_force(p, pi, position, velocity):
    'Mirrors ``EndEffectorGroundContact.generalized_force`` up to the Jacobian transpose.'
    zero = (0.0, 0.0, 0.0)
    if not (pi[L.PI_GROUND_ENABLED] != 0 and pi[L.PI_GRIPPER_CONTACT] != 0):
        return False, 0.0, 0.0, zero
    height = gripper_height(p, pi, position)
    if height >= 0.0:
        return False, 0.0, 0.0, zero
    penetration = -height
    normal_force = p[L.P_NORMAL_STIFFNESS] * penetration - p[L.P_NORMAL_DAMPING] * velocity[2]
    if normal_force <= 0.0:
        return False, penetration, 0.0, zero
    force_world = (0.0 * normal_force, 0.0 * normal_force, 1.0 * normal_force)
    vz = velocity[2]
    tangential = (velocity[0] - 0.0 * vz, velocity[1] - 0.0 * vz, vz - 1.0 * vz)
    speed = norm3(tangential)
    friction = p[L.P_FRICTION]
    if friction > 0.0 and speed > 0.0:
        scale = friction * normal_force / (speed + p[L.P_FRICTION_SMOOTHING])
        force_world = sub3(force_world, scale3(scale, tangential))
    return True, penetration, normal_force, force_world

@jit
def payload_resolve(p, pi, nat, s, contacts):
    'Mirrors ``PayloadGroundContact.resolve`` on the free payload in state ``s``, in place.'
    position = get3(s, L.S_PL_POS)
    linear = get3(s, L.S_PL_VEL)
    angular = get3(s, L.S_PL_OMEGA)
    if pi[L.PI_GROUND_ENABLED] == 0:
        s[L.S_PL_GROUND] = 0.0
        return L.OK
    rotation = quaternion_to_matrix_fast(get4(s, L.S_PL_QUAT))
    support = support_point(p, pi, gemv_t(rotation, _NEGATIVE_UP))
    lever = gemv(rotation, support)
    floor = surface_height(p, pi, add3(position, lever))
    if position[2] + lever[2] > floor + 1e-9:
        s[L.S_PL_GROUND] = 0.0
        return L.OK
    position = (position[0], position[1], position[2] + py_max(0.0, floor - position[2] - lever[2]))
    s[L.S_PL_POS + 2] = position[2]

    mass = p[L.P_PL_MASS]
    restitution = p[L.P_PL_RESTITUTION]
    threshold = p[L.P_PL_REST_SPEED]
    if (norm2(lever[0], lever[1]) < 1e-12 and norm3(angular) < 1e-12
            and norm2(linear[0], linear[1]) < 1e-12):
        outgoing = -restitution * py_min(0.0, linear[2])
        s[L.S_PL_VEL + 2] = 0.0 if outgoing < threshold else outgoing
        s[L.S_PL_GROUND] = 1.0
        return L.OK

    inverse_inertia = sandwich(rotation, get9(p, L.P_PL_INERTIA_INV))
    count = 0
    candidates = pi[L.PI_N_CANDIDATES]
    for index in range(candidates + 1):
        local = support if index == candidates else get3(p, L.P_PL_CANDIDATES + 3 * index)
        r = gemv(rotation, local)
        point = add3(position, r)
        if point[2] > surface_height(p, pi, point) + 1e-7:
            continue
        if not isfinite3(r):
            return L.ERR_VALUE_NONFINITE
        skew_r = skew_fast(r)
        product = gemm(gemm(skew_r, inverse_inertia), skew_r)
        incoming = (linear[2] + cross3(angular, r)[2])
        target = -restitution * py_min(0.0, incoming)
        if target < threshold:
            target = 0.0
        row = contacts[count]
        row[0], row[1], row[2] = r[0], r[1], r[2]
        for k in range(9):
            row[3 + k] = (1.0 / mass if (k == 0 or k == 4 or k == 8) else 0.0 / mass) - product[k]
        row[12] = target
        row[13], row[14], row[15] = 0.0, 0.0, 0.0
        count += 1

    friction = p[L.P_PL_GROUND_FRICTION]
    for _ in range(8):
        for index in range(count):
            row = contacts[index]
            r = (row[0], row[1], row[2])
            velocity = add3(linear, cross3(angular, r))
            old0, old1, old2 = row[13], row[14], row[15]
            row[15] = py_max(0.0, row[15] + (row[12] - velocity[2]) / row[3 + 8])
            delta = (0.0 * (row[15] - old2), 0.0 * (row[15] - old2), 1.0 * (row[15] - old2))
            linear = add3(linear, (delta[0] / mass, delta[1] / mass, delta[2] / mass))
            angular = add3(angular, gemv(inverse_inertia, cross3(r, delta)))
            velocity = add3(linear, cross3(angular, r))
            small = nat[14]
            small[0, 0], small[0, 1], small[1, 0], small[1, 1] = row[3], row[4], row[6], row[7]
            rhs = nat[15]
            rhs[0], rhs[1] = velocity[0], velocity[1]
            solved = nat[16]
            status = solve_vector(nat, small, 2, rhs, solved)
            if status != L.OK:
                return status
            tangent0 = row[13] - solved[0]
            tangent1 = row[14] - solved[1]
            cap = friction * row[15]
            factor = py_min(1.0, cap / py_max(norm2(tangent0, tangent1), 1e-15))
            tangent0 *= factor
            tangent1 *= factor
            delta = (tangent0 - old0, tangent1 - old1, 0.0)
            row[13] = tangent0
            row[14] = tangent1
            linear = add3(linear, (delta[0] / mass, delta[1] / mass, delta[2] / mass))
            angular = add3(angular, gemv(inverse_inertia, cross3(r, delta)))
    s[L.S_PL_VEL], s[L.S_PL_VEL + 1], s[L.S_PL_VEL + 2] = linear
    s[L.S_PL_OMEGA], s[L.S_PL_OMEGA + 1], s[L.S_PL_OMEGA + 2] = angular
    s[L.S_PL_GROUND] = 1.0
    return L.OK
