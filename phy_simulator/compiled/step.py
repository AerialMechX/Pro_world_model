'The compiled physics step: mirrors ``AerialManipulatorSimulator.step`` and the'

from __future__ import annotations

import math

import numpy as np

from ._jit import jit
from . import layout as L
from .kernels.gripper import (
    actuator_step,
    actuator_target,
    capture_transform,
    gates,
    holding_wrench,
    object_width,
    payload_pose,
    slips,
)
from .kernels.blas import cos1, gemv, gemv_t, norm3, sandwich, sin1
from .kernels.contacts import payload_resolve
from .kernels.integrators import rk4_step, semi_implicit_step
from .kernels.math3d import (
    add3,
    clip,
    cross3,
    get3,
    get4,
    get9,
    integrate_body_quaternion,
    normalize_quaternion,
    py_max,
    py_min,
    quaternion_multiply,
    quaternion_to_matrix_fast,
    sub3,
)
from .kernels.multibody import (
    W_NATIVE,
    W_PAYLOAD,
    apply_attachment_impulse,
    attached_payload_acceleration,
    end_effector,
    evaluate,
    grasp_point,
    jv_times,
    jw_times,
)
from .kernels.propulsion import duty_from_throttle
from .kernels.servo import (
    advance_integral_joint,
    advance_reference_joint,
    bus_update,
    clamp_goal_joint,
    friction_smoothing,
    output_joint,
)

MAX_SENSOR_DRAWS = 33

@jit
def assert_bounded(p, s):
    """Mirrors ``AerialManipulatorSimulator._assert_bounded``."""
    for i in range(L.S_SIZE):
        if not math.isfinite(s[i]):
            return L.ERR_NONFINITE_STATE
    if norm3(get3(s, L.S_VEL)) > p[L.P_MAX_LINEAR_SPEED]:
        return L.ERR_LINEAR_SPEED
    if norm3(get3(s, L.S_OMEGA)) > p[L.P_MAX_ANGULAR_SPEED]:
        return L.ERR_ANGULAR_SPEED
    if s[L.S_PL_PRESENT] != 0.0 and norm3(get3(s, L.S_PL_VEL)) > p[L.P_MAX_LINEAR_SPEED]:
        return L.ERR_PAYLOAD_SPEED
    return L.OK

@jit
def slave_attached_payload(p, pi, s, ws):
    """Mirrors ``AerialManipulatorSimulator._slave_attached_payload``."""
    nat = ws[W_NATIVE]
    status, ee_position, ee_quaternion, _, _ = end_effector(p, pi, s, ws)
    if status != L.OK:
        return status
    status, position, orientation = payload_pose(get3(s, L.S_GRASP_OFF), get4(s, L.S_GRASP_QUAT),
                                                 ee_position, ee_quaternion)
    if status != L.OK:
        return status
    _, jacobian, angular_jacobian = grasp_point(p, pi, s, ws)
    velocity = get3(s, L.S_VEL)
    omega = get3(s, L.S_OMEGA)
    qd0, qd1 = s[L.S_QD], s[L.S_QD + 1]
    linear = jv_times(nat, jacobian, velocity, omega, qd0, qd1)
    angular = jw_times(nat, angular_jacobian, velocity, omega, qd0, qd1)
    for i in range(3):
        s[L.S_PL_POS + i] = position[i]
        s[L.S_PL_VEL + i] = linear[i]
        s[L.S_PL_OMEGA + i] = angular[i]
    for i in range(4):
        s[L.S_PL_QUAT + i] = orientation[i]
    s[L.S_PL_GROUND] = 0.0
    s[L.S_GRIP_CONTACT] = 1.0
    return L.OK

@jit
def release_payload(p, pi, s, ws):
    """Mirrors ``AerialManipulatorSimulator.release_payload``; returns ``(status, released)``."""
    if s[L.S_PL_ATTACHED] == 0.0:
        return L.OK, False
    status = slave_attached_payload(p, pi, s, ws)
    if status != L.OK:
        return status, False
    s[L.S_PL_ATTACHED] = 0.0
    s[L.S_GRIP_CONTACT] = 0.0
    for i in range(3):
        s[L.S_GRASP_OFF + i] = 0.0
    s[L.S_GRASP_QUAT] = 1.0
    s[L.S_GRASP_QUAT + 1] = 0.0
    s[L.S_GRASP_QUAT + 2] = 0.0
    s[L.S_GRASP_QUAT + 3] = 0.0
    s[L.S_PL_GROUND] = 1.0 if s[L.S_PL_POS + 2] <= p[L.P_PL_RESTING_HEIGHT] else 0.0
    return L.OK, True

@jit
def gate_report(p, pi, s, ws):
    """Mirrors ``AerialManipulatorSimulator._gates``: ``(status, satisfied, ee_position, ee_quaternion)``."""
    status, ee_position, ee_quaternion, ee_velocity, _ = end_effector(p, pi, s, ws)
    if status != L.OK:
        return status, False, ee_position, ee_quaternion
    status, satisfied, _, _, _ = gates(p, pi, ws[W_NATIVE], s, ee_position, ee_quaternion, ee_velocity)
    return status, satisfied, ee_position, ee_quaternion

@jit
def attach_payload(p, pi, s, ws, impulse):
    """Mirrors ``AerialManipulatorSimulator.attach_payload(impulse=True, force=False)``.

    Returns ``(status, attached)``; the impulse report goes to ``impulse``.
    """
    if s[L.S_PL_PRESENT] == 0.0 or s[L.S_PL_ATTACHED] != 0.0 or pi[L.PI_ARM_ENABLED] == 0:
        return L.OK, False
    status, satisfied, ee_position, ee_quaternion = gate_report(p, pi, s, ws)
    if status != L.OK:
        return status, False
    if not satisfied:
        return L.OK, False
    status, offset, quaternion = capture_transform(s, ee_position, ee_quaternion)
    if status != L.OK:
        return status, False
    for i in range(3):
        s[L.S_GRASP_OFF + i] = offset[i]
    for i in range(4):
        s[L.S_GRASP_QUAT + i] = quaternion[i]
    status = apply_attachment_impulse(p, pi, s, ws, impulse)
    if status != L.OK:
        return status, False
    s[L.S_PL_ATTACHED] = 1.0
    s[L.S_GRIP_OPEN] = py_max(s[L.S_GRIP_OPEN], object_width(p, pi, s, ee_quaternion))
    s[L.S_GRIP_VEL] = py_max(0.0, s[L.S_GRIP_VEL])
    s[L.S_GRIP_CONTACT] = 1.0
    s[L.S_PL_GROUND] = 0.0
    status = slave_attached_payload(p, pi, s, ws)
    if status != L.OK:
        return status, False
    return L.OK, True

@jit
def integrate_free_payload(p, pi, s, refinement_index, ws):
    """Mirrors ``AerialManipulatorSimulator._integrate_free_payload`` for ``P_FP_INTERVAL[index]``."""
    dt = p[L.P_FP_INTERVAL + refinement_index]
    air = add3(get3(p, L.P_WIND), get3(s, L.S_GUST))
    gravity = (0.0, 0.0, -p[L.P_GRAVITY])
    decay_rate = p[L.P_FP_DECAY_RATE]
    velocity = get3(s, L.S_PL_VEL)
    if decay_rate > 1e-8:
        decay = p[L.P_FP_DECAY + refinement_index]
        growth = p[L.P_FP_GROWTH + refinement_index]
        for i in range(3):
            equilibrium = air[i] + gravity[i] / decay_rate
            s[L.S_PL_POS + i] += equilibrium * dt + (velocity[i] - equilibrium) * growth / decay_rate
            s[L.S_PL_VEL + i] = equilibrium + (velocity[i] - equilibrium) * decay
    else:
        dt_squared = p[L.P_FP_DT_SQUARED + refinement_index]
        for i in range(3):
            s[L.S_PL_POS + i] += velocity[i] * dt + .5 * gravity[i] * dt_squared
            s[L.S_PL_VEL + i] = velocity[i] + gravity[i] * dt

    omega = get3(s, L.S_PL_OMEGA)
    if omega[0] != 0.0 or omega[1] != 0.0 or omega[2] != 0.0:
        inertia = get9(p, L.P_PL_INERTIA)
        inverse = get9(p, L.P_PL_INERTIA_INV)
        angular_drag = p[L.P_PL_ANGULAR_DRAG]
        rotation = quaternion_to_matrix_fast(get4(s, L.S_PL_QUAT))
        momentum = gemv(sandwich(rotation, inertia), omega)
        start = (s[L.S_PL_QUAT], s[L.S_PL_QUAT + 1], s[L.S_PL_QUAT + 2], s[L.S_PL_QUAT + 3],
                 momentum[0], momentum[1], momentum[2])
        status, k1 = _payload_derivative(start, inverse, angular_drag)
        if status != L.OK:
            return status
        status, k2 = _payload_derivative(_axpy7(start, dt / 2, k1), inverse, angular_drag)
        if status != L.OK:
            return status
        status, k3 = _payload_derivative(_axpy7(start, dt / 2, k2), inverse, angular_drag)
        if status != L.OK:
            return status
        status, k4 = _payload_derivative(_axpy7(start, dt, k3), inverse, angular_drag)
        if status != L.OK:
            return status
        sixth = dt / 6
        result = (start[0] + sixth * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
                  start[1] + sixth * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
                  start[2] + sixth * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]),
                  start[3] + sixth * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]),
                  start[4] + sixth * (k1[4] + 2 * k2[4] + 2 * k3[4] + k4[4]),
                  start[5] + sixth * (k1[5] + 2 * k2[5] + 2 * k3[5] + k4[5]),
                  start[6] + sixth * (k1[6] + 2 * k2[6] + 2 * k3[6] + k4[6]))
        status, quaternion = normalize_quaternion((result[0], result[1], result[2], result[3]))
        if status != L.OK:
            return status
        for i in range(4):
            s[L.S_PL_QUAT + i] = quaternion[i]
        rotation = quaternion_to_matrix_fast(quaternion)
        angular = gemv(sandwich(rotation, inverse), (result[4], result[5], result[6]))
        for i in range(3):
            s[L.S_PL_OMEGA + i] = angular[i]
    return payload_resolve(p, pi, ws[W_NATIVE], s, ws[W_PAYLOAD])

@jit
def _axpy7(start, scale, rate):
    return (start[0] + scale * rate[0], start[1] + scale * rate[1], start[2] + scale * rate[2],
            start[3] + scale * rate[3], start[4] + scale * rate[4], start[5] + scale * rate[5],
            start[6] + scale * rate[6])

@jit
def _payload_derivative(value, inverse, angular_drag):
    """The ``derivative`` closure of ``_integrate_free_payload``."""
    status, q = normalize_quaternion((value[0], value[1], value[2], value[3]))
    if status != L.OK:
        return status, value
    rotation = quaternion_to_matrix_fast(q)
    omega = gemv(sandwich(rotation, inverse), (value[4], value[5], value[6]))
    status, product = quaternion_multiply((0.0, omega[0], omega[1], omega[2]), q)
    if status != L.OK:
        return status, value
    return L.OK, (.5 * product[0], .5 * product[1], .5 * product[2], .5 * product[3],
                  -angular_drag * omega[0], -angular_drag * omega[1], -angular_drag * omega[2])

@jit
def step(p, pi, s, action, mem, scratch, info):
    'Mirrors ``AerialManipulatorSimulator.step`` for a finite 7-vector ``action``.'
    aux, iaux, throttle_queue, bus_time, bus_value, obs_time, obs_values, sensor_normals, gust_normals, impulse, _ = mem
    ws, work, rates, first, other, end = scratch
    status = assert_bounded(p, s)
    if status != L.OK:
        return status
    dt = p[L.P_DT]
    arm = pi[L.PI_ARM_ENABLED] != 0

    requested_throttle = (clip(action[0], 0.0, 1.0), clip(action[1], 0.0, 1.0),
                          clip(action[2], 0.0, 1.0), clip(action[3], 0.0, 1.0))
    requested_joint0 = action[4]
    requested_joint1 = action[5]
    requested_gripper = py_min(1.0, py_max(-1.0, action[6]))

    delay = pi[L.PI_ESC_DELAY_STEPS]
    if delay <= 0:
        throttle = requested_throttle
    else:
        head = iaux[L.IA_THROTTLE_HEAD]
        throttle = (throttle_queue[head, 0], throttle_queue[head, 1], throttle_queue[head, 2],
                    throttle_queue[head, 3])
        for i in range(4):
            throttle_queue[head, i] = requested_throttle[i]
        iaux[L.IA_THROTTLE_HEAD] = (head + 1) % delay
    duty = duty_from_throttle(p, throttle)
    if arm:
        status, latched0, latched1 = bus_update(p, aux, iaux, bus_time, bus_value, requested_joint0,
                                                requested_joint1, s[L.S_TIME])
        if status != L.OK:
            return status
        goal0 = clamp_goal_joint(p, pi, 0, latched0)
        goal1 = clamp_goal_joint(p, pi, 1, latched1)
        s[L.S_SERVO_GOAL] = goal0
        s[L.S_SERVO_GOAL + 1] = goal1
        for j in range(2):
            reference, velocity = advance_reference_joint(
                p, pi, j, s[L.S_SERVO_REF + j], s[L.S_SERVO_REF_VEL + j], s[L.S_SERVO_GOAL + j], dt)
            s[L.S_SERVO_REF + j] = reference
            s[L.S_SERVO_REF_VEL + j] = velocity
    else:
        goal0 = 0.0
        goal1 = 0.0
    s[L.S_GRIP_TARGET] = actuator_target(p, requested_gripper, s[L.S_GRIP_TARGET])
    opening, velocity, gripper_acceleration = actuator_step(p, s[L.S_GRIP_OPEN], s[L.S_GRIP_VEL],
                                                            s[L.S_GRIP_TARGET], dt)
    s[L.S_GRIP_OPEN] = opening
    s[L.S_GRIP_VEL] = velocity

    if s[L.S_PL_ATTACHED] != 0.0:
        status, _, ee_quaternion, _, _ = end_effector(p, pi, s, ws)
        if status != L.OK:
            return status
        width = object_width(p, pi, s, ee_quaternion)
        if s[L.S_GRIP_OPEN] < width:
            s[L.S_GRIP_OPEN] = width
            s[L.S_GRIP_VEL] = py_max(0.0, s[L.S_GRIP_VEL])

    if p[L.P_GUST_STD] <= 0.0:
        for i in range(3):
            s[L.S_GUST + i] = 0.0
    else:
        cursor = iaux[L.IA_GUST_CURSOR]
        if cursor + 3 > gust_normals.shape[0]:
            return L.ERR_NOISE_EXHAUSTED
        decay = p[L.P_GUST_DECAY]
        innovation = p[L.P_GUST_INNOVATION]
        for i in range(3):
            s[L.S_GUST + i] = decay * s[L.S_GUST + i] + innovation * (0.0 + 1.0 * gust_normals[cursor + i])
        iaux[L.IA_GUST_CURSOR] = cursor + 3

    release_event = False
    width = 0.0
    if s[L.S_PL_ATTACHED] != 0.0:
        status, _, ee_quaternion, _, _ = end_effector(p, pi, s, ws)
        if status != L.OK:
            return status
        width = object_width(p, pi, s, ee_quaternion)
    if (s[L.S_PL_ATTACHED] != 0.0 and requested_gripper < p[L.P_GR_RELEASE_THRESHOLD]
            and s[L.S_GRIP_OPEN] > width + 0.002):
        status, release_event = release_payload(p, pi, s, ws)
        if status != L.OK:
            return status

    payload_velocity_before = get3(s, L.S_PL_VEL)
    payload_rate_before = get3(s, L.S_PL_OMEGA)
    velocity_before = (s[L.S_VEL], s[L.S_VEL + 1], s[L.S_VEL + 2], s[L.S_OMEGA], s[L.S_OMEGA + 1],
                       s[L.S_OMEGA + 2], s[L.S_QD], s[L.S_QD + 1])

    stride = pi[L.PI_CONDITION_STRIDE]
    inner_dt = p[L.P_INNER_DT]
    is_first = True
    for _ in range(pi[L.PI_SUBSTEPS]):
        refinement = 1
        if arm:
            for j in range(2):
                qd = s[L.S_QD + j]
                margin = p[L.P_JOINT_STOP_MARGIN] + 2 * abs(qd) * inner_dt
                near_stop = (s[L.S_Q + j] < p[L.P_LOWER + j] + margin) or (s[L.S_Q + j] > p[L.P_UPPER + j] - margin)
                if near_stop and abs(qd) > 0.02:
                    refinement = pi[L.PI_JOINT_STOP_SUBSTEPS]
        refinement_index = 0 if refinement == 1 else 1
        interval = inner_dt / refinement
        for _ in range(refinement):
            check = (iaux[L.IA_SUBSTEP] % stride) == 0
            iaux[L.IA_SUBSTEP] += 1
            target = first if is_first else other
            if pi[L.PI_INTEGRATOR] == L.INTEGRATOR_RK4:
                status = rk4_step(p, pi, s, interval, duty, check, ws, work, rates, target, end)
            else:
                status = semi_implicit_step(p, pi, s, interval, duty, check, ws, target)
            if status != L.OK:
                if status == L.ERR_ILL_CONDITIONED:
                    aux[L.A_ERROR_VALUE] = target[L.R_CONDITION]
                return status
            is_first = False
            if s[L.S_PL_PRESENT] != 0.0 and s[L.S_PL_ATTACHED] == 0.0:
                status = integrate_free_payload(p, pi, s, refinement_index, ws)
                if status != L.OK:
                    return status
    s[L.S_VEH_GROUND] = first[L.R_VEH_ACTIVE]

    if arm:
        for j in range(2):
            s[L.S_SERVO_INT + j] = advance_integral_joint(p, pi, j, s[L.S_SERVO_INT + j], s[L.S_SERVO_REF + j],
                                                          s[L.S_Q + j], dt)

    if s[L.S_PL_PRESENT] != 0.0 and s[L.S_PL_ATTACHED] != 0.0:
        status = slave_attached_payload(p, pi, s, ws)
        if status != L.OK:
            return status

    _finite_difference(s, velocity_before, payload_velocity_before, payload_rate_before, dt, info)

    holding_force = 0.0
    holding_torque = 0.0
    slip_event = False
    if s[L.S_PL_ATTACHED] != 0.0:
        status = evaluate(p, pi, s, duty, False, ws, end)
        if status != L.OK:
            return status
        hold_linear, hold_angular = attached_payload_acceleration(p, pi, s, end[L.R_ACC:L.R_ACC + 8], ws)
        status, holding_force, holding_torque = holding_wrench(p, pi, s, hold_linear, hold_angular)
        if status != L.OK:
            return status
        if slips(p, pi, holding_force, holding_torque):
            status, slip_event = release_payload(p, pi, s, ws)
            if status != L.OK:
                return status
    grasp_event = False
    if (s[L.S_PL_PRESENT] != 0.0 and s[L.S_PL_ATTACHED] == 0.0 and not slip_event
            and requested_gripper > p[L.P_GR_CAPTURE_THRESHOLD]):
        status, grasp_event = attach_payload(p, pi, s, ws, impulse)
        if status != L.OK:
            return status
        if grasp_event:
            _finite_difference(s, velocity_before, payload_velocity_before, payload_rate_before, dt, info)
    if s[L.S_PL_PRESENT] != 0.0 and s[L.S_PL_ATTACHED] == 0.0 and arm:
        status, satisfied, _, _ = gate_report(p, pi, s, ws)
        if status != L.OK:
            return status
        s[L.S_GRIP_CONTACT] = 1.0 if satisfied else 0.0

    if arm:
        smoothed = friction_smoothing(p, ws[W_NATIVE], s[L.S_QD], s[L.S_QD + 1])
        for j in range(2):
            torque, _, _, _, _, _ = output_joint(p, pi, j, s[L.S_Q + j], s[L.S_QD + j], s[L.S_SERVO_GOAL + j],
                                                 s[L.S_SERVO_REF + j], s[L.S_SERVO_INT + j], smoothed[j])
            s[L.S_JOINT_TORQUE + j] = torque
    s[L.S_TIME] += dt

    for i in range(4):
        info[L.I_REQUESTED + i] = requested_throttle[i]
        info[L.I_APPLIED + i] = throttle[i]
        info[L.I_DUTY + i] = duty[i]
        info[L.I_MOTOR_CURRENT + i] = first[L.R_MOTOR_CURRENT + i]
        info[L.I_THRUSTS + i] = first[L.R_THRUSTS + i]
        info[L.I_ROTOR_ACC + i] = first[L.R_ROTOR_ACC + i]
    info[L.I_REQUESTED + 4] = requested_joint0
    info[L.I_REQUESTED + 5] = requested_joint1
    info[L.I_REQUESTED + 6] = requested_gripper
    info[L.I_APPLIED + 4] = goal0
    info[L.I_APPLIED + 5] = goal1
    info[L.I_APPLIED + 6] = requested_gripper
    info[L.I_BUS_VOLTAGE] = first[L.R_BUS_VOLTAGE]
    info[L.I_BATTERY_CURRENT] = first[L.R_BATTERY_CURRENT]
    for j in range(2):
        info[L.I_SERVO_CURRENT + j] = first[L.R_SERVO_CURRENT + j]
        info[L.I_SERVO_PWM + j] = first[L.R_SERVO_PWM + j]
        info[L.I_SERVO_MOTOR_TORQUE + j] = first[L.R_SERVO_MOTOR + j]
        info[L.I_FRICTION + j] = first[L.R_SERVO_FRICTION + j]
        info[L.I_END_STOP + j] = first[L.R_SERVO_STOP + j]
    info[L.I_GRIP_ACC] = gripper_acceleration
    for i in range(3):
        info[L.I_FORCE_WORLD + i] = first[L.R_FORCE_WORLD + i]
        info[L.I_TORQUE_BODY + i] = first[L.R_TORQUE_BODY + i]
    info[L.I_GRASP_EVENT] = 1.0 if grasp_event else 0.0
    info[L.I_RELEASE_EVENT] = 1.0 if release_event else 0.0
    info[L.I_SLIP_EVENT] = 1.0 if slip_event else 0.0
    info[L.I_VEHICLE_FORCE] = first[L.R_VEH_NORMAL]
    info[L.I_GRIPPER_FORCE] = first[L.R_GRIP_NORMAL]
    info[L.I_HOLD_FORCE] = holding_force
    info[L.I_HOLD_TORQUE] = holding_torque
    info[L.I_CONDITION] = first[L.R_CONDITION]

    status = assert_bounded(p, s)
    if status != L.OK:
        return status
    return sample_observation(p, pi, ws[W_NATIVE], s, info, mem)

@jit
def _finite_difference(s, velocity_before, payload_velocity_before, payload_rate_before, dt, info):
    """The ``finite_difference`` closure of ``step``."""
    current = (s[L.S_VEL], s[L.S_VEL + 1], s[L.S_VEL + 2], s[L.S_OMEGA], s[L.S_OMEGA + 1],
               s[L.S_OMEGA + 2], s[L.S_QD], s[L.S_QD + 1])
    for i in range(8):
        info[L.I_GEN_ACC + i] = (current[i] - velocity_before[i]) / dt
    for i in range(3):
        info[L.I_PL_LIN_ACC + i] = (s[L.S_PL_VEL + i] - payload_velocity_before[i]) / dt
        info[L.I_PL_ANG_ACC + i] = (s[L.S_PL_OMEGA + i] - payload_rate_before[i]) / dt

@jit
def _noise(normals, log, iaux, use, deviation):
    """One scalar of ``noise(size, deviation)``: ``0.0 + deviation * z`` or ``0.0``.

    Every drawn value is also written to ``log`` when it is not empty (checks only).
    """
    if use and deviation > 0.0:
        cursor = iaux[L.IA_SENSOR_CURSOR]
        iaux[L.IA_SENSOR_CURSOR] = cursor + 1
        value = 0.0 + deviation * normals[cursor]
        if log.shape[0] > 0:
            count = iaux[L.IA_NOISE_LOG_COUNT]
            log[count % log.shape[0]] = value
            iaux[L.IA_NOISE_LOG_COUNT] = count + 1
        return value
    return 0.0

@jit
def raw_observation(p, pi, nat, s, info, aux, iaux, normals, log, noisy, out):
    'Mirrors ``AerialManipulatorSimulator._raw_observation`` into ``out`` (37 values).'
    use = noisy and pi[L.PI_SENSOR_ENABLED] != 0
    if use and iaux[L.IA_SENSOR_CURSOR] + MAX_SENSOR_DRAWS > normals.shape[0]:
        return L.ERR_NOISE_EXHAUSTED
    rotation = quaternion_to_matrix_fast(get4(s, L.S_QUAT))
    imu_rotation = get9(p, L.P_IMU_ROT)
    magnitude = p[L.P_GRAVITY]
    gravity_world = (0.0, 0.0, -magnitude)
    omega = get3(s, L.S_OMEGA)
    if pi[L.PI_SPECIFIC_FORCE] != 0:
        linear = (info[L.I_GEN_ACC], info[L.I_GEN_ACC + 1], info[L.I_GEN_ACC + 2])
        angular = (info[L.I_GEN_ACC + 3], info[L.I_GEN_ACC + 4], info[L.I_GEN_ACC + 5])
        lever = get3(p, L.P_IMU_POS)
        imu_acceleration = add3(linear, gemv(rotation, add3(cross3(angular, lever),
                                                            cross3(omega, cross3(omega, lever)))))
        accelerometer = gemv_t(rotation, sub3(imu_acceleration, gravity_world))
    else:
        accelerometer = gemv_t(rotation, gravity_world)
    accelerometer = gemv_t(imu_rotation, accelerometer)
    deviation = p[L.P_N_GRAVITY]
    for i in range(3):
        bias = aux[L.A_BIAS_ACCELEROMETER + i] if use else 0.0
        out[i] = accelerometer[i] + _noise(normals, log, iaux, use, deviation) + bias
    gyroscope = gemv_t(imu_rotation, omega)
    deviation = p[L.P_N_ANGULAR]
    for i in range(3):
        bias = aux[L.A_BIAS_GYROSCOPE + i] if use else 0.0
        out[6 + i] = gyroscope[i] + _noise(normals, log, iaux, use, deviation) + bias
    velocity_body = gemv_t(rotation, get3(s, L.S_VEL))
    deviation = p[L.P_N_VELOCITY]
    for i in range(3):
        bias = aux[L.A_BIAS_VELOCITY + i] if use else 0.0
        out[3 + i] = velocity_body[i] + _noise(normals, log, iaux, use, deviation) + bias
    deviation = p[L.P_N_JOINT_POSITION]
    joint0 = s[L.S_Q] + _noise(normals, log, iaux, use, deviation) + (aux[L.A_BIAS_JOINT_POSITION] if use else 0.0)
    joint1 = s[L.S_Q + 1] + _noise(normals, log, iaux, use, deviation) + (aux[L.A_BIAS_JOINT_POSITION + 1] if use else 0.0)
    if pi[L.PI_QUANTIZE] != 0 and pi[L.PI_ARM_ENABLED] != 0:
        resolution = p[L.P_SV_ENCODER_RESOLUTION]
        joint0 = np.rint(joint0 / resolution) * resolution
        resolution = p[L.P_SV_ENCODER_RESOLUTION + 1]
        joint1 = np.rint(joint1 / resolution) * resolution
    out[9] = sin1(nat, joint0)
    out[10] = cos1(nat, joint0)
    out[11] = sin1(nat, joint1)
    out[12] = cos1(nat, joint1)
    deviation = p[L.P_N_JOINT_VELOCITY]
    for j in range(2):
        out[13 + j] = s[L.S_QD + j] + _noise(normals, log, iaux, use, deviation)
    deviation = p[L.P_N_ROTOR]
    for i in range(4):
        out[15 + i] = s[L.S_ROTOR + i] + _noise(normals, log, iaux, use, deviation)
    if pi[L.PI_ARM_ENABLED] != 0:
        deviation = p[L.P_N_JOINT_TORQUE]
        smoothed = friction_smoothing(p, nat, s[L.S_QD], s[L.S_QD + 1])
        for j in range(2):
            _, _, _, _, current, _ = output_joint(p, pi, j, s[L.S_Q + j], s[L.S_QD + j], s[L.S_SERVO_GOAL + j],
                                                  s[L.S_SERVO_REF + j], s[L.S_SERVO_INT + j], smoothed[j])
            bias = aux[L.A_BIAS_JOINT_TORQUE + j] if use else 0.0
            out[19 + j] = current + (_noise(normals, log, iaux, use, deviation) + bias) / p[L.P_SV_KT + j]
    else:
        out[19] = 0.0
        out[20] = 0.0
    out[21] = s[L.S_GRIP_OPEN] + _noise(normals, log, iaux, use, p[L.P_N_GRIPPER])
    out[22] = s[L.S_GRIP_VEL] + _noise(normals, log, iaux, use, p[L.P_N_GRIPPER_VELOCITY])
    if s[L.S_PL_PRESENT] != 0.0:
        offset = gemv_t(rotation, sub3(get3(s, L.S_PL_POS), get3(s, L.S_POS)))
        deviation = p[L.P_N_PAYLOAD_RELATIVE]
        for i in range(3):
            out[23 + i] = offset[i] + _noise(normals, log, iaux, use, deviation)
        relative = sub3(gemv_t(rotation, sub3(get3(s, L.S_PL_VEL), get3(s, L.S_VEL))), cross3(omega, offset))
        deviation = p[L.P_N_PAYLOAD_RELATIVE_VELOCITY]
        for i in range(3):
            out[26 + i] = relative[i] + _noise(normals, log, iaux, use, deviation)
    else:
        for i in range(6):
            out[23 + i] = 0.0
    out[29] = s[L.S_PL_PRESENT]
    deviation = p[L.P_N_POSITION]
    for i in range(3):
        out[30 + i] = s[L.S_POS + i] + _noise(normals, log, iaux, use, deviation)
    deviation = p[L.P_N_ATTITUDE]
    noise_x = _noise(normals, log, iaux, use, deviation)
    noise_y = _noise(normals, log, iaux, use, deviation)
    noise_z = _noise(normals, log, iaux, use, deviation)
    attitude_noise = (noise_x, noise_y, noise_z)
    status, attitude = integrate_body_quaternion(nat, get4(s, L.S_QUAT), attitude_noise, 1.0)
    if status != L.OK:
        return status
    for i in range(4):
        out[33 + i] = attitude[i]
    return L.OK

@jit
def sample_observation(p, pi, nat, s, info, mem):
    """Mirrors ``AerialManipulatorSimulator._sample_observation``."""
    aux, iaux, _, _, _, obs_time, obs_values, sensor_normals, _, _, noise_log = mem
    capacity = obs_time.shape[0]
    length = iaux[L.IA_OBS_LENGTH]
    if length >= capacity:
        return L.ERR_QUEUE_OVERFLOW
    slot = (iaux[L.IA_OBS_HEAD] + length) % capacity
    time = s[L.S_TIME]
    obs_time[slot] = time
    status = raw_observation(p, pi, nat, s, info, aux, iaux, sensor_normals, noise_log, True, obs_values[slot])
    if status != L.OK:
        return status
    length += 1
    delay = p[L.P_OBSERVATION_DELAY] if pi[L.PI_SENSOR_ENABLED] != 0 else 0.0
    cutoff = time - delay
    head = iaux[L.IA_OBS_HEAD]
    while length > 1 and obs_time[(head + 1) % capacity] <= cutoff + 1e-10:
        head = (head + 1) % capacity
        length -= 1
    iaux[L.IA_OBS_HEAD] = head
    iaux[L.IA_OBS_LENGTH] = length
    return L.OK
