'Kernels mirroring :mod:`phy_simulator.models.kinematics`.'

from __future__ import annotations

import numpy as np

from .._jit import jit
from .. import layout as L
from .blas import cos1, gemm, gemv, gemv_cols, sin1
from .math3d import add3, cross3, get3, get9, put3, put9, scale3, sub3

_ZERO3 = (0.0, 0.0, 0.0)

@jit
def axis_angle_matrix(nat, axis, angle):
    """Mirrors ``kinematics.axis_angle_matrix``."""
    x, y, z = axis[0], axis[1], axis[2]
    c, s = cos1(nat, angle), sin1(nat, angle)
    k = 1.0 - c
    return (c + x * x * k, x * y * k - z * s, x * z * k + y * s,
            y * x * k + z * s, c + y * y * k, y * z * k - x * s,
            z * x * k - y * s, z * y * k + x * s, c + z * z * k)

@jit
def arm_kinematics(p, nat, q0, q1, qd0, qd1, kin):
    """Mirrors ``ArmKinematics.__init__``: fills ``kin`` for joint angles and rates."""
    parent_1 = get9(p, L.P_J_PARENT_ROT)
    parent_2 = get9(p, L.P_J_PARENT_ROT + 9)
    rotation_1 = gemm(parent_1, axis_angle_matrix(nat, get3(p, L.P_J_AXIS), q0 + p[L.P_J_ZERO_OFFSET]))
    axis_1 = get3(p, L.P_J_PARENT_AXIS)
    origin_1 = get3(p, L.P_J_PARENT_POS)
    rotation_2 = gemm(gemm(rotation_1, parent_2),
                      axis_angle_matrix(nat, get3(p, L.P_J_AXIS + 3), q1 + p[L.P_J_ZERO_OFFSET + 1]))
    axis_2 = gemv(rotation_1, get3(p, L.P_J_PARENT_AXIS + 3))
    origin_2 = add3(origin_1, gemv(rotation_1, get3(p, L.P_J_PARENT_POS + 3)))
    rate_1 = scale3(qd0, axis_1)
    put9(kin, L.K_R1, rotation_1)
    put9(kin, L.K_R2, rotation_2)
    put3(kin, L.K_O1, origin_1)
    put3(kin, L.K_O2, origin_2)
    put3(kin, L.K_A1, axis_1)
    put3(kin, L.K_A2, axis_2)
    put3(kin, L.K_AR1, _ZERO3)
    put3(kin, L.K_AR2, cross3(rate_1, axis_2))
    put3(kin, L.K_OR1, _ZERO3)
    put3(kin, L.K_OR2, cross3(rate_1, sub3(origin_2, origin_1)))
    kin[L.K_QD] = qd0
    kin[L.K_QD + 1] = qd1

@jit
def point_position(kin, link, local):
    """Mirrors ``ArmKinematics.point_position``."""
    if link == 0:
        return add3(get3(kin, L.K_O1), gemv(get9(kin, L.K_R1), local))
    return add3(get3(kin, L.K_O2), gemv(get9(kin, L.K_R2), local))

@jit
def point(kin, link, local):
    """Mirrors ``ArmKinematics.point``: ``(position, j0, j1, velocity, bias)``."""
    position = point_position(kin, link, local)
    origin_1 = get3(kin, L.K_O1)
    axis_1 = get3(kin, L.K_A1)
    qd0 = kin[L.K_QD]
    qd1 = kin[L.K_QD + 1]
    j0 = cross3(axis_1, sub3(position, origin_1))
    j1 = _ZERO3
    if link == 1:
        j1 = cross3(get3(kin, L.K_A2), sub3(position, get3(kin, L.K_O2)))
    velocity = gemv_cols(j0, j1, qd0, qd1)
    term = scale3(qd0, add3(cross3(get3(kin, L.K_AR1), sub3(position, origin_1)),
                            cross3(axis_1, sub3(velocity, get3(kin, L.K_OR1)))))
    bias = add3(_ZERO3, term)
    if link == 1:
        origin_2 = get3(kin, L.K_O2)
        term = scale3(qd1, add3(cross3(get3(kin, L.K_AR2), sub3(position, origin_2)),
                                cross3(get3(kin, L.K_A2), sub3(velocity, get3(kin, L.K_OR2)))))
        bias = add3(bias, term)
    return position, j0, j1, velocity, bias

@jit
def _frame(kin, link, rotation):
    """Shared tail of ``ArmKinematics.frame`` once the rotation is known."""
    qd0 = kin[L.K_QD]
    a0 = get3(kin, L.K_A1)
    a1 = _ZERO3
    angular_bias = add3(_ZERO3, scale3(qd0, get3(kin, L.K_AR1)))
    if link == 1:
        a1 = get3(kin, L.K_A2)
        angular_bias = add3(angular_bias, scale3(kin[L.K_QD + 1], get3(kin, L.K_AR2)))
    return rotation, a0, a1, angular_bias

@jit
def frame(kin, link):
    """Mirrors ``ArmKinematics.frame(link)``: ``(rotation, a0, a1, angular_bias)``."""
    rotation = get9(kin, L.K_R1) if link == 0 else get9(kin, L.K_R2)
    return _frame(kin, link, rotation)

@jit
def frame_rotated(kin, link, relative_rotation):
    """Mirrors ``ArmKinematics.frame(link, relative_rotation)``."""
    rotation = get9(kin, L.K_R1) if link == 0 else get9(kin, L.K_R2)
    return _frame(kin, link, gemm(rotation, relative_rotation))

@jit
def end_effector_point(p, kin):
    """Mirrors ``ArmKinematics.end_effector_point()`` (the grasp centre)."""
    return point(kin, 1, get3(p, L.P_EE_POS))

@jit
def end_effector_point_offset(p, kin, offset):
    """Mirrors ``ArmKinematics.end_effector_point(offset)``."""
    local = add3(get3(p, L.P_EE_POS), gemv(get9(p, L.P_EE_ROT), offset))
    return point(kin, 1, local)

@jit
def end_effector_frame(p, kin):
    """Mirrors ``ArmKinematics.end_effector_frame()``."""
    return frame_rotated(kin, 1, get9(p, L.P_EE_ROT))

@jit
def end_effector_frame_rotated(p, kin, relative_rotation):
    """Mirrors ``ArmKinematics.end_effector_frame(relative_rotation)``."""
    return frame_rotated(kin, 1, gemm(get9(p, L.P_EE_ROT), relative_rotation))
