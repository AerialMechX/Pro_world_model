'Kernels mirroring :mod:`phy_simulator.models.multibody` (``CoupledDynamics``).'

from __future__ import annotations

import numpy as np

from .._jit import jit
from .. import layout as L
from ..native import fma
from .blas import (
    condition_number,
    dot3,
    gemm,
    gemm_col,
    gemv,
    gemv_cols,
    gemv_t,
    make_native_scratch,
    matvec,
    matvec_transposed,
    quadratic_form_columns,
    sandwich,
    solve_matrix,
    solve_vector,
)
from .contacts import (
    compliant_surface_force,
    gripper_contact_force,
    gripper_touching,
    payload_support_lever,
    payload_surface_wrench,
    surface_height,
    surface_penetration,
    vehicle_generalized_force,
)
from .kinematics import (
    arm_kinematics,
    end_effector_frame,
    end_effector_frame_rotated,
    end_effector_point,
    end_effector_point_offset,
    frame,
    point,
    point_position,
)
from .math3d import (
    add3,
    cross3,
    get3,
    get4,
    get9,
    matrix_to_quaternion,
    maximum,
    put3,
    put9,
    quaternion_to_matrix_fast,
    scale3,
    skew_fast,
    sub3,
)
from .propulsion import electrical, rotor_acceleration, rotor_heights, wrench
from .servo import output_into

_ZERO3 = (0.0, 0.0, 0.0)
_IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

W_MASS, W_BIAS, W_GRAVITY, W_DRAG, W_GENERALIZED, W_SOLVE, W_SOLUTION, W_BODIES, W_KIN, W_CONTACT, W_PAYLOAD = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
W_NATIVE = 11

def make_workspace():
    """Preallocated scratch for :func:`evaluate` and friends."""
    return (
        np.zeros((8, 8)),                    # 0 mass matrix
        np.zeros(8),                         # 1 bias
        np.zeros(8),                         # 2 gravity
        np.zeros(8),                         # 3 distributed drag
        np.zeros(8),                         # 4 generalized force
        np.zeros((8, 8)),                    # 5 solve matrix (mass matrix + regularization)
        np.zeros(8),                         # 6 right-hand side / solution
        np.zeros((L.MAX_BODIES, L.B_SIZE)),  # 7 bodies
        np.zeros(L.K_SIZE),                  # 8 arm kinematics
        np.zeros(8),                         # 9 contact force
        np.zeros((17, 16)),                  # 10 payload contact rows
        make_native_scratch(),               # 11 native-call scratch
    )

@jit
def generalized_velocity(s):
    """Mirrors ``CoupledDynamics.generalized_velocity`` as ``(v, omega, qd)``."""
    return get3(s, L.S_VEL), get3(s, L.S_OMEGA), (s[L.S_QD], s[L.S_QD + 1])

@jit
def kinematics(p, pi, nat, s, kin):
    """Mirrors ``CoupledDynamics.kinematics``."""
    if pi[L.PI_ARM_ENABLED] != 0:
        arm_kinematics(p, nat, s[L.S_Q], s[L.S_Q + 1], s[L.S_QD], s[L.S_QD + 1], kin)
    else:
        arm_kinematics(p, nat, s[L.S_Q], s[L.S_Q + 1], 0.0, 0.0, kin)

@jit
def _set_body(row, mass, com, j0, j1, velocity, bias, rotation, a0, a1, angular_bias, inertia, drag):
    row[L.B_MASS] = mass
    put3(row, L.B_COM, com)
    put3(row, L.B_J0, j0)
    put3(row, L.B_J1, j1)
    put3(row, L.B_VEL, velocity)
    put3(row, L.B_BIAS, bias)
    put9(row, L.B_ROT, rotation)
    put3(row, L.B_A0, a0)
    put3(row, L.B_A1, a1)
    put3(row, L.B_ABIAS, angular_bias)
    put9(row, L.B_INERTIA, inertia)
    row[L.B_DRAG] = drag

@jit
def bodies(p, pi, s, kin, out, include_payload):
    """Mirrors ``CoupledDynamics.bodies``; ``include_payload`` -1 uses the state's flags.

    ``kin`` must already hold this state's kinematics.  Returns the body count.
    """
    _set_body(out[L.BODY_AIRFRAME], p[L.P_AF_MASS], get3(p, L.P_AF_COM), _ZERO3, _ZERO3, _ZERO3, _ZERO3,
              _IDENTITY, _ZERO3, _ZERO3, _ZERO3, get9(p, L.P_AF_INERTIA), 0.0)
    if pi[L.PI_ARM_ENABLED] == 0:
        return 1
    for index in range(2):
        position, j0, j1, velocity, bias = point(kin, index, get3(p, L.P_LINK_COM + 3 * index))
        rotation, a0, a1, angular_bias = frame(kin, index)
        _set_body(out[L.BODY_LINK1 + index], p[L.P_LINK_MASS + index], position, j0, j1, velocity, bias,
                  rotation, a0, a1, angular_bias, sandwich(rotation, get9(p, L.P_LINK_INERTIA + 9 * index)),
                  p[L.P_LINK_DRAG + index])
    position, j0, j1, velocity, bias = end_effector_point_offset(p, kin, get3(p, L.P_GR_COM))
    rotation, a0, a1, angular_bias = end_effector_frame(p, kin)
    _set_body(out[L.BODY_GRIPPER], p[L.P_GR_MASS], position, j0, j1, velocity, bias, rotation, a0, a1,
              angular_bias, sandwich(rotation, get9(p, L.P_GR_INERTIA)), p[L.P_GR_DRAG])
    if include_payload < 0:
        include = s[L.S_PL_PRESENT] != 0.0 and s[L.S_PL_ATTACHED] != 0.0 and pi[L.PI_PL_ENABLED] != 0
    else:
        include = include_payload != 0
    if not include:
        return 4
    grasp_rotation = quaternion_to_matrix_fast(get4(s, L.S_GRASP_QUAT))
    position, j0, j1, velocity, bias = end_effector_point_offset(p, kin, get3(s, L.S_GRASP_OFF))
    rotation, a0, a1, angular_bias = end_effector_frame_rotated(p, kin, grasp_rotation)
    _set_body(out[L.BODY_PAYLOAD], p[L.P_PL_MASS], position, j0, j1, velocity, bias, rotation, a0, a1,
              angular_bias, sandwich(rotation, get9(p, L.P_PL_INERTIA)), p[L.P_PL_LINEAR_DRAG])
    return 5

@jit
def assemble(p, pi, s, rotation, body_rows, count, use_air, air_world, mass_matrix, bias, gravity, drag):
    """Mirrors ``CoupledDynamics._assemble``: fills ``(mass_matrix, bias, gravity, drag)``."""
    omega = get3(s, L.S_OMEGA)
    qd0, qd1 = s[L.S_QD], s[L.S_QD + 1]
    magnitude = p[L.P_GRAVITY]
    gravity_world = (0.0, 0.0, -magnitude)
    gravity_body = (rotation[6] * (-magnitude), rotation[7] * (-magnitude), rotation[8] * (-magnitude))
    for i in range(8):
        bias[i] = 0.0
        gravity[i] = 0.0
        drag[i] = 0.0
        for j in range(8):
            mass_matrix[i, j] = 0.0
    air_body = _ZERO3
    if use_air:
        air_body = gemv_t(rotation, sub3(get3(s, L.S_VEL), air_world))
    total_mass = 0.0
    for index in range(count):
        row = body_rows[index]
        mass = row[L.B_MASS]
        total_mass += mass
        com = get3(row, L.B_COM)
        j0 = get3(row, L.B_J0)
        j1 = get3(row, L.B_J1)
        skew_s = skew_fast(com)
        a0 = get3(row, L.B_A0)
        a1 = get3(row, L.B_A1)
        inertia = get9(row, L.B_INERTIA)

        rs = gemm(rotation, skew_s)
        rj0 = gemm_col(rotation, j0)
        rj1 = gemm_col(rotation, j1)
        ss = gemm(skew_s, skew_s)
        sj0 = gemm_col(skew_s, j0)
        sj1 = gemm_col(skew_s, j1)
        ia0 = gemm_col(inertia, a0)
        ia1 = gemm_col(inertia, a1)
        for i in range(3):
            for j in range(3):
                mass_matrix[i, 3 + j] -= mass * rs[3 * i + j]
                mass_matrix[3 + i, 3 + j] += -mass * ss[3 * i + j] + inertia[3 * i + j]
            mass_matrix[i, 6] += mass * rj0[i]
            mass_matrix[i, 7] += mass * rj1[i]
            mass_matrix[3 + i, 6] += mass * sj0[i] + ia0[i]
            mass_matrix[3 + i, 7] += mass * sj1[i] + ia1[i]
        q00, q01, q10, q11 = quadratic_form_columns(a0, a1, inertia)
        j00, j01 = dot3(j0, j0), dot3(j0, j1)
        mass_matrix[6, 6] += mass * j00 + q00
        mass_matrix[6, 7] += mass * j01 + q01
        mass_matrix[7, 6] += mass * j01 + q10
        mass_matrix[7, 7] += mass * dot3(j1, j1) + q11

        acceleration_bias = add3(add3(cross3(omega, cross3(omega, com)),
                                      scale3(2.0, cross3(omega, get3(row, L.B_VEL)))), get3(row, L.B_BIAS))
        relative_angular = gemv_cols(a0, a1, qd0, qd1)
        omega_body = add3(omega, relative_angular)
        torque_bias = add3(gemv(inertia, add3(cross3(omega, relative_angular), get3(row, L.B_ABIAS))),
                           cross3(omega_body, gemv(inertia, omega_body)))
        force_bias = scale3(mass, acceleration_bias)
        rf = gemv(rotation, force_bias)
        sf = gemv(skew_s, force_bias)
        for i in range(3):
            bias[i] += rf[i]
            bias[3 + i] += sf[i] + torque_bias[i]
        bias[6] += dot3(j0, force_bias) + dot3(a0, torque_bias)
        bias[7] += dot3(j1, force_bias) + dot3(a1, torque_bias)

        sg = gemv(skew_s, gravity_body)
        for i in range(3):
            gravity[i] += mass * gravity_world[i]
            gravity[3 + i] += mass * sg[i]
        gravity[6] += mass * dot3(j0, gravity_body)
        gravity[7] += mass * dot3(j1, gravity_body)

        coefficient = row[L.B_DRAG]
        if use_air and coefficient > 0.0:
            force_body = scale3(-coefficient, add3(add3(air_body, cross3(omega, com)), get3(row, L.B_VEL)))
            rd = gemv(rotation, force_body)
            sd = gemv(skew_s, force_body)
            for i in range(3):
                drag[i] += rd[i]
                drag[3 + i] += sd[i]
            drag[6] += dot3(j0, force_body)
            drag[7] += dot3(j1, force_body)

    for i in range(3):
        for j in range(3):
            mass_matrix[i, j] = total_mass * (1.0 if i == j else 0.0)
    for i in range(3):
        for j in range(3):
            mass_matrix[3 + j, i] = mass_matrix[i, 3 + j]
        mass_matrix[6, i] = mass_matrix[i, 6]
        mass_matrix[7, i] = mass_matrix[i, 7]
        mass_matrix[6, 3 + i] = mass_matrix[3 + i, 6]
        mass_matrix[7, 3 + i] = mass_matrix[3 + i, 7]
    if pi[L.PI_ARM_ENABLED] != 0:
        mass_matrix[6, 6] += p[L.P_SV_REFLECTED]
        mass_matrix[6, 7] += 0.0
        mass_matrix[7, 6] += 0.0
        mass_matrix[7, 7] += p[L.P_SV_REFLECTED + 1]
    else:
        for i in range(6, 8):
            for j in range(8):
                mass_matrix[i, j] = 0.0
                mass_matrix[j, i] = 0.0
        mass_matrix[6, 6] = 1.0
        mass_matrix[7, 7] = 1.0
        for i in range(6, 8):
            bias[i] = 0.0
            gravity[i] = 0.0
            drag[i] = 0.0
    for i in range(8):
        for j in range(i, 8):
            upper = mass_matrix[i, j]
            lower = mass_matrix[j, i]
            mass_matrix[i, j] = 0.5 * (upper + lower)
            mass_matrix[j, i] = 0.5 * (lower + upper)

@jit
def linear_world_jacobian(rotation, com, j0, j1):
    """``CoupledDynamics._linear_world_jacobian`` blocks: ``((-R) @ S, R @ j0, R @ j1)``."""
    negative = (-rotation[0], -rotation[1], -rotation[2], -rotation[3], -rotation[4], -rotation[5],
                -rotation[6], -rotation[7], -rotation[8])
    return gemm(negative, skew_fast(com)), gemm_col(rotation, j0), gemm_col(rotation, j1)

@jit
def angular_world_jacobian(rotation, a0, a1):
    """The ``[0, R, R A]`` blocks of ``CoupledDynamics._world_jacobians``."""
    return rotation, gemm_col(rotation, a0), gemm_col(rotation, a1)

@jit
def _fill_linear(rows, jacobian):
    """``np.column_stack((np.eye(3), -R S, R Js))`` into ``rows``."""
    middle, c0, c1 = jacobian
    for i in range(3):
        for j in range(3):
            rows[i, j] = 1.0 if i == j else 0.0
            rows[i, 3 + j] = middle[3 * i + j]
        rows[i, 6] = c0[i]
        rows[i, 7] = c1[i]

@jit
def _fill_angular(rows, jacobian):
    """``np.column_stack((np.zeros((3, 3)), R, R A))`` into ``rows``."""
    middle, c0, c1 = jacobian
    for i in range(3):
        for j in range(3):
            rows[i, j] = 0.0
            rows[i, 3 + j] = middle[3 * i + j]
        rows[i, 6] = c0[i]
        rows[i, 7] = c1[i]

@jit
def _times(nat, linear, angular, qd0, qd1):
    x = nat[15]
    x[0], x[1], x[2] = linear[0], linear[1], linear[2]
    x[3], x[4], x[5] = angular[0], angular[1], angular[2]
    x[6], x[7] = qd0, qd1
    y = nat[16]
    matvec(nat[14], 3, 8, x, y)
    return (y[0], y[1], y[2])

@jit
def jv_times(nat, jacobian, linear, angular, qd0, qd1):
    """``Jv @ [linear, angular, qd]`` (NumPy ``dgemv`` on the dense 3x8 Jacobian)."""
    _fill_linear(nat[14], jacobian)
    return _times(nat, linear, angular, qd0, qd1)

@jit
def jw_times(nat, jacobian, linear, angular, qd0, qd1):
    """``Jw @ [linear, angular, qd]``."""
    _fill_angular(nat[14], jacobian)
    return _times(nat, linear, angular, qd0, qd1)

@jit
def _transpose_times(nat, vector):
    x = nat[15]
    x[0], x[1], x[2] = vector[0], vector[1], vector[2]
    y = nat[16]
    matvec_transposed(nat[14], 3, 8, x, y)
    return (y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7])

@jit
def jv_transpose(nat, jacobian, force):
    """``Jv.T @ force`` as an 8-tuple."""
    _fill_linear(nat[14], jacobian)
    return _transpose_times(nat, force)

@jit
def jw_transpose(nat, jacobian, torque):
    """``Jw.T @ torque`` as an 8-tuple."""
    _fill_angular(nat[14], jacobian)
    return _transpose_times(nat, torque)

@jit
def evaluate(p, pi, s, duty, check_condition, ws, res):
    """Mirrors ``CoupledDynamics.evaluate``; fills ``res`` (``layout.R_*``) and returns a status."""
    mass_matrix, bias, gravity, drag, generalized, solve, solution, body_rows, kin, contact, _, nat = ws
    rotation = quaternion_to_matrix_fast(get4(s, L.S_QUAT))
    kinematics(p, pi, ws[W_NATIVE], s, kin)
    count = bodies(p, pi, s, kin, body_rows, -1)
    air_world = add3(get3(p, L.P_WIND), get3(s, L.S_GUST))
    assemble(p, pi, s, rotation, body_rows, count, True, air_world, mass_matrix, bias, gravity, drag)

    speed = (maximum(s[L.S_ROTOR], 0.0), maximum(s[L.S_ROTOR + 1], 0.0),
             maximum(s[L.S_ROTOR + 2], 0.0), maximum(s[L.S_ROTOR + 3], 0.0))
    electrical(p, pi, nat, duty, speed, res)
    rotor_acceleration(p, speed, res)
    velocity = get3(s, L.S_VEL)
    omega = get3(s, L.S_OMEGA)
    position = get3(s, L.S_POS)
    air_body = gemv_t(rotation, sub3(velocity, air_world))
    wrench(p, pi, speed, omega, air_body, rotor_heights(p, position[2], rotation), res)
    linear_drag = get3(p, L.P_AF_LINEAR_DRAG)
    quadratic_drag = get3(p, L.P_AF_QUADRATIC_DRAG)
    angular_drag = get3(p, L.P_AF_ANGULAR_DRAG)
    drag_force = (-(linear_drag[0] * air_body[0] + quadratic_drag[0] * abs(air_body[0]) * air_body[0]),
                  -(linear_drag[1] * air_body[1] + quadratic_drag[1] * abs(air_body[1]) * air_body[1]),
                  -(linear_drag[2] * air_body[2] + quadratic_drag[2] * abs(air_body[2]) * air_body[2]))
    drag_torque = (-angular_drag[0] * omega[0], -angular_drag[1] * omega[1], -angular_drag[2] * omega[2])
    force_world = add3(gemv(rotation, add3(get3(res, L.R_ROTOR_FORCE), drag_force)), get3(p, L.P_CONSTANT_FORCE))
    torque_body = add3(add3(get3(res, L.R_ROTOR_TORQUE), drag_torque), get3(p, L.P_CONSTANT_TORQUE))
    put3(res, L.R_FORCE_WORLD, force_world)
    put3(res, L.R_TORQUE_BODY, torque_body)

    for i in range(8):
        generalized[i] = gravity[i] + drag[i]
    for i in range(3):
        generalized[i] += force_world[i]
        generalized[3 + i] += torque_body[i]

    arm = pi[L.PI_ARM_ENABLED] != 0
    res[L.R_HAS_SERVO] = 1.0 if arm else 0.0
    if arm:
        output_into(p, pi, nat, s, res)
        generalized[6] += res[L.R_SERVO_TORQUE]
        generalized[7] += res[L.R_SERVO_TORQUE + 1]
    else:
        for k in range(12):
            res[L.R_SERVO_TORQUE + k] = 0.0

    active, penetration, normal = vehicle_generalized_force(p, pi, position, rotation, velocity, omega, contact)
    for i in range(8):
        generalized[i] += contact[i]
    res[L.R_VEH_ACTIVE] = 1.0 if active else 0.0
    res[L.R_VEH_PENETRATION] = penetration
    res[L.R_VEH_NORMAL] = normal

    qd0, qd1 = s[L.S_QD], s[L.S_QD + 1]
    res[L.R_GRIP_ACTIVE] = 0.0
    res[L.R_GRIP_PENETRATION] = 0.0
    res[L.R_GRIP_NORMAL] = 0.0
    ground = pi[L.PI_GROUND_ENABLED] != 0
    if arm and ground and pi[L.PI_GRIPPER_CONTACT] != 0:
        effector_world = add3(position, gemv(rotation, point_position(kin, 1, get3(p, L.P_EE_POS))))
        if gripper_touching(p, pi, effector_world):
            ee_position, j0, j1, _, _ = end_effector_point(p, kin)
            jacobian = linear_world_jacobian(rotation, ee_position, j0, j1)
            g_active, g_penetration, g_normal, g_force = gripper_contact_force(
                p, pi, effector_world, jv_times(nat, jacobian, velocity, omega, qd0, qd1))
            if g_active:
                force = jv_transpose(nat, jacobian, g_force)
                for i in range(8):
                    generalized[i] += 0.0 + force[i]
            else:
                for i in range(8):
                    generalized[i] += 0.0
            res[L.R_GRIP_ACTIVE] = 1.0 if g_active else 0.0
            res[L.R_GRIP_PENETRATION] = g_penetration
            res[L.R_GRIP_NORMAL] = g_normal

    if ground and arm:
        radius = p[L.P_ARM_CONTACT_RADIUS]
        for link in range(2):
            end = get3(p, L.P_J_PARENT_POS + 3) if link == 0 else get3(p, L.P_EE_POS)
            for step in range(3):
                fraction = 0.5 * step
                local = scale3(fraction, end)
                world = add3(position, gemv(rotation, point_position(kin, link, local)))
                if world[2] - radius >= surface_height(p, pi, world):
                    continue
                link_position, j0, j1, _, _ = point(kin, link, local)
                jacobian = linear_world_jacobian(rotation, link_position, j0, j1)
                force = compliant_surface_force(p, pi, world, jv_times(nat, jacobian, velocity, omega, qd0, qd1),
                                                radius)
                generalized_force = jv_transpose(nat, jacobian, force)
                for i in range(8):
                    generalized[i] += generalized_force[i]
        if count == 5:
            row = body_rows[L.BODY_PAYLOAD]
            payload_rotation = gemm(rotation, get9(row, L.B_ROT))
            com = add3(position, gemv(rotation, get3(row, L.B_COM)))
            lever = payload_support_lever(p, pi, payload_rotation)
            if surface_penetration(p, pi, add3(com, lever), 0.0) > 0.0:
                jacobian = linear_world_jacobian(rotation, get3(row, L.B_COM), get3(row, L.B_J0), get3(row, L.B_J1))
                angular_jacobian = angular_world_jacobian(rotation, get3(row, L.B_A0), get3(row, L.B_A1))
                contact_force, contact_torque = payload_surface_wrench(
                    p, pi, com, jv_times(nat, jacobian, velocity, omega, qd0, qd1),
                    jw_times(nat, angular_jacobian, velocity, omega, qd0, qd1), lever)
                linear_part = jv_transpose(nat, jacobian, contact_force)
                angular_part = jw_transpose(nat, angular_jacobian, contact_torque)
                for i in range(8):
                    generalized[i] += linear_part[i] + angular_part[i]

    regularization = p[L.P_REGULARIZATION]
    for i in range(8):
        for j in range(8):
            solve[i, j] = mass_matrix[i, j] + regularization * (1.0 if i == j else 0.0)
    condition = 0.0
    if check_condition:
        status, condition = condition_number(nat, solve, 8)
        if status != L.OK:
            return status
        if not np.isfinite(condition) or condition > p[L.P_CONDITION_LIMIT]:
            res[L.R_CONDITION] = condition
            return L.ERR_ILL_CONDITIONED
    res[L.R_CONDITION] = condition
    for i in range(8):
        contact[i] = generalized[i] - bias[i]
    status = solve_vector(nat, solve, 8, contact, solution)
    if status != L.OK:
        return status
    for i in range(8):
        res[L.R_ACC + i] = solution[i]
    if not arm:
        res[L.R_ACC + 6] = 0.0
        res[L.R_ACC + 7] = 0.0
    return L.OK

@jit
def end_effector(p, pi, s, ws):
    """Mirrors ``CoupledDynamics.end_effector``.

    Returns ``(status, position, quaternion, linear_velocity, angular_velocity)``.
    """
    kin = ws[W_KIN]
    nat = ws[W_NATIVE]
    kinematics(p, pi, ws[W_NATIVE], s, kin)
    rotation = quaternion_to_matrix_fast(get4(s, L.S_QUAT))
    ee_position, j0, j1, _, _ = end_effector_point(p, kin)
    frame_rotation, a0, a1, _ = end_effector_frame(p, kin)
    jacobian = linear_world_jacobian(rotation, ee_position, j0, j1)
    angular_jacobian = angular_world_jacobian(rotation, a0, a1)
    velocity, omega, qd = generalized_velocity(s)
    position = add3(get3(s, L.S_POS), gemv(rotation, ee_position))
    status, quaternion = matrix_to_quaternion(gemm(rotation, frame_rotation))
    linear = jv_times(nat, jacobian, velocity, omega, qd[0], qd[1])
    angular = jw_times(nat, angular_jacobian, velocity, omega, qd[0], qd[1])
    return status, position, quaternion, linear, angular

@jit
def end_effector_jacobians(p, pi, s, ws):
    """The ``(Jv, Jw)`` blocks ``CoupledDynamics.end_effector`` reports (diagnostics)."""
    kin = ws[W_KIN]
    kinematics(p, pi, ws[W_NATIVE], s, kin)
    rotation = quaternion_to_matrix_fast(get4(s, L.S_QUAT))
    ee_position, j0, j1, _, _ = end_effector_point(p, kin)
    _, a0, a1, _ = end_effector_frame(p, kin)
    return linear_world_jacobian(rotation, ee_position, j0, j1), angular_world_jacobian(rotation, a0, a1)

@jit
def grasp_point(p, pi, s, ws):
    """Mirrors ``CoupledDynamics.grasp_point``: ``(position, Jv blocks, Jw blocks)``."""
    kin = ws[W_KIN]
    kinematics(p, pi, ws[W_NATIVE], s, kin)
    rotation = quaternion_to_matrix_fast(get4(s, L.S_QUAT))
    grasp_position, j0, j1, _, _ = end_effector_point_offset(p, kin, get3(s, L.S_GRASP_OFF))
    _, a0, a1, _ = end_effector_frame(p, kin)
    return (add3(get3(s, L.S_POS), gemv(rotation, grasp_position)),
            linear_world_jacobian(rotation, grasp_position, j0, j1), angular_world_jacobian(rotation, a0, a1))

@jit
def attached_payload_acceleration(p, pi, s, acceleration, ws):
    """Mirrors ``CoupledDynamics.attached_payload_acceleration``: ``(linear, angular)``."""
    body_rows = ws[W_BODIES]
    kin = ws[W_KIN]
    nat = ws[W_NATIVE]
    rotation = quaternion_to_matrix_fast(get4(s, L.S_QUAT))
    kinematics(p, pi, ws[W_NATIVE], s, kin)
    bodies(p, pi, s, kin, body_rows, -1)
    row = body_rows[L.BODY_PAYLOAD]
    com = get3(row, L.B_COM)
    a0 = get3(row, L.B_A0)
    a1 = get3(row, L.B_A1)
    jacobian = linear_world_jacobian(rotation, com, get3(row, L.B_J0), get3(row, L.B_J1))
    angular_jacobian = angular_world_jacobian(rotation, a0, a1)
    omega = get3(s, L.S_OMEGA)
    qd0, qd1 = s[L.S_QD], s[L.S_QD + 1]
    linear_bias = gemv(rotation, add3(add3(cross3(omega, cross3(omega, com)),
                                           scale3(2.0, cross3(omega, get3(row, L.B_VEL)))),
                                      get3(row, L.B_BIAS)))
    relative = gemv_cols(a0, a1, qd0, qd1)
    angular_bias = gemv(rotation, add3(cross3(omega, relative), get3(row, L.B_ABIAS)))
    linear = (acceleration[0], acceleration[1], acceleration[2])
    angular = (acceleration[3], acceleration[4], acceleration[5])
    return (add3(jv_times(nat, jacobian, linear, angular, acceleration[6], acceleration[7]), linear_bias),
            add3(jw_times(nat, angular_jacobian, linear, angular, acceleration[6], acceleration[7]), angular_bias))

@jit
def _gemm_chain(a, b, out):
    """``a @ b`` as NumPy's ``dgemm`` computes it (fma chain over the inner index)."""
    rows, inner = a.shape
    columns = b.shape[1]
    for i in range(rows):
        for j in range(columns):
            total = a[i, 0] * b[0, j]
            for k in range(1, inner):
                total = fma(a[i, k], b[k, j], total)
            out[i, j] = total

@jit
def _dot_chain(a, b):
    """``a @ b`` for 1-D arrays (NumPy's ``ddot``)."""
    total = a[0] * b[0]
    for k in range(1, a.shape[0]):
        total = fma(a[k], b[k], total)
    return total

@jit
def apply_attachment_impulse(p, pi, s, ws, result):
    'Mirrors ``CoupledDynamics.apply_attachment_impulse`` in place.'
    mass_matrix, bias, gravity, drag, _, _, _, body_rows, kin, _, _, nat = ws
    rotation = quaternion_to_matrix_fast(get4(s, L.S_QUAT))
    kinematics(p, pi, ws[W_NATIVE], s, kin)
    count = bodies(p, pi, s, kin, body_rows, 0)
    assemble(p, pi, s, rotation, body_rows, count, False, _ZERO3, mass_matrix, bias, gravity, drag)
    _, jacobian, angular_jacobian = grasp_point(p, pi, s, ws)
    payload_rotation = quaternion_to_matrix_fast(get4(s, L.S_PL_QUAT))
    payload_inertia = sandwich(payload_rotation, get9(p, L.P_PL_INERTIA))
    block = np.zeros((14, 14))
    for i in range(8):
        for j in range(8):
            block[i, j] = mass_matrix[i, j]
    mass = p[L.P_PL_MASS]
    for i in range(3):
        for j in range(3):
            block[8 + i, 8 + j] = mass * (1.0 if i == j else 0.0)
            block[11 + i, 11 + j] = payload_inertia[3 * i + j]
    before = np.empty(14)
    for i in range(3):
        before[i] = s[L.S_VEL + i]
        before[3 + i] = s[L.S_OMEGA + i]
        before[8 + i] = s[L.S_PL_VEL + i]
        before[11 + i] = s[L.S_PL_OMEGA + i]
    before[6] = s[L.S_QD]
    before[7] = s[L.S_QD + 1]

    constraint = np.zeros((6, 14))
    rows = nat[14]
    _fill_linear(rows, jacobian)
    for i in range(3):
        for j in range(8):
            constraint[i, j] = -rows[i, j]
    _fill_angular(rows, angular_jacobian)
    for i in range(3):
        for j in range(8):
            constraint[3 + i, j] = -rows[i, j]
        for j in range(3):
            constraint[i, 8 + j] = 1.0 if i == j else 0.0
            constraint[3 + i, 11 + j] = 1.0 if i == j else 0.0
    inverse = np.empty((14, 6))
    status = solve_matrix(nat, block, 14, np.ascontiguousarray(constraint.T), 6, inverse)
    if status != L.OK:
        return status
    relative = np.empty(6)
    matvec(constraint, 6, 14, before, relative)
    reduced = np.empty((6, 6))
    _gemm_chain(constraint, inverse, reduced)
    for i in range(6):
        for j in range(6):
            reduced[i, j] = reduced[i, j] + 1.0e-11 * (1.0 if i == j else 0.0)
    solved = np.empty(6)
    status = solve_vector(nat, reduced, 6, relative, solved)
    if status != L.OK:
        return status
    impulse = np.empty(6)
    for i in range(6):
        impulse[i] = -solved[i]
    change = np.empty(14)
    matvec(inverse, 14, 6, impulse, change)
    after = np.empty(14)
    for i in range(14):
        after[i] = before[i] + change[i]
    for i in range(3):
        s[L.S_VEL + i] = after[i]
        s[L.S_OMEGA + i] = after[3 + i]
        s[L.S_PL_VEL + i] = after[8 + i]
        s[L.S_PL_OMEGA + i] = after[11 + i]
    s[L.S_QD] = after[6]
    s[L.S_QD + 1] = after[7]
    weighted = np.empty(14)
    matvec_transposed(block, 14, 14, before, weighted)
    result[0] = 0.5 * _dot_chain(weighted, before)
    matvec_transposed(block, 14, 14, after, weighted)
    result[1] = 0.5 * _dot_chain(weighted, after)
    result[2] = np.sqrt(_dot_chain(relative, relative))
    constrained = np.empty(6)
    matvec(constraint, 6, 14, after, constrained)
    result[3] = np.sqrt(_dot_chain(constrained, constrained))
    for i in range(6):
        result[4 + i] = impulse[i]
    return L.OK

@jit
def control_terms(p, pi, s, ws):
    """Mirrors ``CoupledDynamics.control_terms``: fills ``ws`` mass matrix and gravity."""
    mass_matrix, bias, gravity, drag = ws[W_MASS], ws[W_BIAS], ws[W_GRAVITY], ws[W_DRAG]
    body_rows, kin = ws[W_BODIES], ws[W_KIN]
    rotation = quaternion_to_matrix_fast(get4(s, L.S_QUAT))
    kinematics(p, pi, ws[W_NATIVE], s, kin)
    count = bodies(p, pi, s, kin, body_rows, -1)
    assemble(p, pi, s, rotation, body_rows, count, False, _ZERO3, mass_matrix, bias, gravity, drag)
