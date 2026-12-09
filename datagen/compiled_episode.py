'The closed-loop episode in compiled code (numba backend).'

from __future__ import annotations

import numpy as np

from phy_simulator.compiled import layout as L
from phy_simulator.compiled._jit import jit
from phy_simulator.compiled.errors import exception_for
from phy_simulator.compiled.kernels.blas import (
    cos1,
    dot3,
    gemm,
    gemv,
    inverse,
    matvec,
    norm3,
    sin1,
    transpose,
)
from phy_simulator.compiled.kernels.math3d import (
    clip,
    clip_bounds,
    cross3,
    get3,
    get4,
    get9,
    maximum,
    normalize_quaternion,
    py_max,
    py_min,
    quaternion_to_matrix_fast,
    vee,
)
from phy_simulator.compiled.kernels.multibody import W_MASS, W_GRAVITY, W_NATIVE, control_terms
from phy_simulator.compiled.kernels.propulsion import speed_for_thrust, throttle_for_speed
from phy_simulator.compiled.kernels.servo import clamp_goal_joint
from phy_simulator.compiled.native import fma
from phy_simulator.compiled.step import step as physics_step

__all__ = ["controller_arrays", "run_compiled_episode"]

def controller_arrays(controller) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(c, ci, allocation_inverse)`` for one ``GeometricController``, with its own expressions."""
    c = np.zeros(L.C_SIZE)
    ci = np.zeros(L.CI_SIZE, dtype=np.int64)
    gains = controller.gains
    parameters = controller.parameters
    c[L.C_CONTROL_PERIOD] = controller.control_period
    c[L.C_NOMINAL_VOLTAGE] = controller._nominal_bus_voltage
    c[L.C_K_THRUST:L.C_K_THRUST + 4] = controller._k_thrust
    lag = gains.total_lag(controller._motor_time_constant, controller._esc_latency, controller.control_period)

    frequency = min(gains.maximum_attitude_bandwidth_radps, gains.attitude_bandwidth_ratio / max(lag, 1.0e-6))
    axis_frequency = np.asarray([frequency, frequency, frequency * gains.yaw_bandwidth_ratio])
    damping = np.asarray([gains.attitude_damping_ratio, gains.attitude_damping_ratio, gains.yaw_damping_ratio])
    c[L.C_AXIS_FREQUENCY:L.C_AXIS_FREQUENCY + 3] = axis_frequency
    c[L.C_AXIS_FREQUENCY_SQUARED:L.C_AXIS_FREQUENCY_SQUARED + 3] = axis_frequency**2
    c[L.C_TWO_DAMPING:L.C_TWO_DAMPING + 3] = 2.0 * damping
    position_gain, velocity_gain, integral_gain = gains.translation(frequency)
    c[L.C_POSITION_GAIN:L.C_POSITION_GAIN + 3] = position_gain
    c[L.C_VELOCITY_GAIN:L.C_VELOCITY_GAIN + 3] = velocity_gain
    c[L.C_INTEGRAL_GAIN:L.C_INTEGRAL_GAIN + 3] = integral_gain
    budget = gains.maximum_integral_acceleration_g * float(parameters.simulation.gravity)
    c[L.C_INTEGRAL_BOUND:L.C_INTEGRAL_BOUND + 3] = np.where(
        integral_gain > 0.0, budget / np.maximum(integral_gain, 1.0e-12), 0.0)
    joint_lag = controller._servo_lag + 0.5 * controller.control_period
    joint_frequency = gains.joint_bandwidth_ratio / np.maximum(np.asarray(joint_lag, dtype=np.float64), 1.0e-6)
    c[L.C_JOINT_FREQUENCY:L.C_JOINT_FREQUENCY + 2] = joint_frequency
    c[L.C_JOINT_FREQUENCY_SQUARED:L.C_JOINT_FREQUENCY_SQUARED + 2] = joint_frequency**2
    c[L.C_JOINT_TWO_DAMPING] = 2.0 * gains.joint_damping_ratio
    c[L.C_SAG_DIVISOR:L.C_SAG_DIVISOR + 2] = np.maximum(controller.servos.kp, 1.0e-9)
    propulsion = parameters.propulsion
    motor = propulsion.motor
    ratio = parameters.air_density_ratio

    electrical = motor.torque_constant * motor.back_emf_constant / motor.winding_resistance
    k_q = propulsion.torque_coefficients(ratio)
    limit = float(propulsion.esc.current_limit)
    c[L.C_SS_ELECTRICAL] = electrical
    c[L.C_SS_ELECTRICAL_SQUARED] = electrical**2
    c[L.C_SS_KT] = motor.torque_constant
    c[L.C_SS_KE] = motor.back_emf_constant
    c[L.C_SS_RESISTANCE] = motor.winding_resistance
    c[L.C_SS_FRICTION] = motor.friction_torque
    c[L.C_SS_LIMIT] = limit
    c[L.C_SS_KQ:L.C_SS_KQ + 4] = k_q
    c[L.C_SS_LIMITED:L.C_SS_LIMITED + 4] = np.sqrt(
        np.maximum(motor.torque_constant * limit - motor.friction_torque, 0.0) / k_q)
    c[L.C_IDLE] = float(propulsion.esc.idle_duty)
    ci[L.CI_COMPENSATE_SAG] = int(bool(controller.compensate_servo_sag))
    return c, ci, np.ascontiguousarray(controller._allocation_inverse, dtype=np.float64)

@jit
def _steady_state_speed(c, i, duty, voltage):
    """``PropulsionParameters.steady_state_speed`` for rotor ``i``."""
    k_q = c[L.C_SS_KQ + i]
    resistance = c[L.C_SS_RESISTANCE]
    drive = c[L.C_SS_KT] * duty * voltage / resistance
    constant = c[L.C_SS_FRICTION] - drive
    discriminant = c[L.C_SS_ELECTRICAL_SQUARED] - 4.0 * k_q * constant
    speed = 0.0
    if constant < 0.0:
        speed = (-c[L.C_SS_ELECTRICAL] + np.sqrt(maximum(discriminant, 0.0))) / (2.0 * k_q)
    current = (duty * voltage - c[L.C_SS_KE] * speed) / resistance
    if current > c[L.C_SS_LIMIT]:
        return minimum_of(speed, c[L.C_SS_LIMITED + i])
    return speed

@jit
def minimum_of(a, b):
    """``np.minimum`` on scalars."""
    if a != a:
        return a
    if b != b:
        return b
    return a if a < b else b

@jit
def _largest_scale(base, direction, lower, upper):
    """``GeometricController._largest_scale``."""
    scale = 1.0
    for i in range(4):
        step = direction[i]
        if step > 1.0e-12:
            scale = py_min(scale, (upper[i] - base[i]) / step)
        elif step < -1.0e-12:
            scale = py_min(scale, (lower[i] - base[i]) / step)
    return clip(scale, 0.0, 1.0)

@jit
def _allocate(allocation, vector, x, y):
    """``allocation_inverse @ vector`` (NumPy ``dgemv`` on the 4x4 matrix)."""
    for i in range(4):
        x[i] = vector[i]
    matvec(allocation, 4, 4, x, y)
    return (y[0], y[1], y[2], y[3])

@jit
def _thrust_bound(c, i, duty, voltage):
    """``_k_thrust * steady_state_speed(duty, voltage) ** 2`` for rotor ``i``."""
    speed = _steady_state_speed(c, i, duty, voltage)
    return c[L.C_K_THRUST + i] * (speed * speed)

@jit
def _mix(c, allocation, nat, collective, torque, voltage):
    """``GeometricController._mix``."""
    x, y = nat[15], nat[16]
    idle = c[L.C_IDLE]
    lower = (_thrust_bound(c, 0, idle, voltage), _thrust_bound(c, 1, idle, voltage),
             _thrust_bound(c, 2, idle, voltage), _thrust_bound(c, 3, idle, voltage))
    upper = (_thrust_bound(c, 0, 1.0, voltage), _thrust_bound(c, 1, 1.0, voltage),
             _thrust_bound(c, 2, 1.0, voltage), _thrust_bound(c, 3, 1.0, voltage))
    raw = _allocate(allocation, (collective, 0.0, 0.0, 0.0), x, y)
    base = (clip_bounds(raw[0], lower[0], upper[0]), clip_bounds(raw[1], lower[1], upper[1]),
            clip_bounds(raw[2], lower[2], upper[2]), clip_bounds(raw[3], lower[3], upper[3]))
    roll_pitch = _allocate(allocation, (0.0, torque[0], torque[1], 0.0), x, y)
    scale = _largest_scale(base, roll_pitch, lower, upper)
    mixed = (base[0] + scale * roll_pitch[0], base[1] + scale * roll_pitch[1],
             base[2] + scale * roll_pitch[2], base[3] + scale * roll_pitch[3])
    yaw = _allocate(allocation, (0.0, 0.0, 0.0, torque[2]), x, y)
    scale = _largest_scale(mixed, yaw, lower, upper)
    mixed = (mixed[0] + scale * yaw[0], mixed[1] + scale * yaw[1], mixed[2] + scale * yaw[2],
             mixed[3] + scale * yaw[3])
    return (clip_bounds(mixed[0], lower[0], upper[0]), clip_bounds(mixed[1], lower[1], upper[1]),
            clip_bounds(mixed[2], lower[2], upper[2]), clip_bounds(mixed[3], lower[3], upper[3]))

@jit
def _desired_rotation(nat, force, yaw):
    """``GeometricController._desired_rotation`` as a row-major 9-tuple."""
    norm = norm3(force)
    body_z = (0.0, 0.0, 1.0) if norm < 1.0e-9 else (force[0] / norm, force[1] / norm, force[2] / norm)
    cosine = cos1(nat, yaw)
    sine = sin1(nat, yaw)
    body_y = cross3(body_z, (cosine, sine, 0.0))
    if norm3(body_y) < 1.0e-7:
        body_y = cross3(body_z, (-sin1(nat, yaw), cos1(nat, yaw), 0.0))
    length = norm3(body_y)
    body_y = (body_y[0] / length, body_y[1] / length, body_y[2] / length)
    body_x = cross3(body_y, body_z)
    return (body_x[0], body_y[0], body_z[0], body_x[1], body_y[1], body_z[1], body_x[2], body_y[2], body_z[2])

@jit
def _finite(values, count):
    for i in range(count):
        if not np.isfinite(values[i]):
            return False
    return True

@jit
def _desired_acceleration(c, reference, position_error, velocity_error, integral, i):
    return (reference[L.REF_ACCELERATION + i] - c[L.C_POSITION_GAIN + i] * position_error[i]
            - c[L.C_VELOCITY_GAIN + i] * velocity_error[i] - c[L.C_INTEGRAL_GAIN + i] * integral[i])

@jit
def controller_compute(p, pi, c, ci, allocation, integral, s, reference, bus_voltage, ws, scratch3, out, targets):
    'Mirrors ``GeometricController.compute``; writes the clipped ``Action`` (7) to ``out``.'
    nat = ws[W_NATIVE]
    status, unit = normalize_quaternion(get4(s, L.S_QUAT))
    if status != L.OK:
        return status
    rotation = quaternion_to_matrix_fast(unit)
    control_terms(p, pi, s, ws)
    mass_matrix = ws[W_MASS]
    gravity = ws[W_GRAVITY]
    attached = s[L.S_PL_ATTACHED] != 0.0
    if attached:
        inertia = (mass_matrix[3, 3], mass_matrix[3, 4], mass_matrix[3, 5],
                   mass_matrix[4, 3], mass_matrix[4, 4], mass_matrix[4, 5],
                   mass_matrix[5, 3], mass_matrix[5, 4], mass_matrix[5, 5])
    else:
        full, block = scratch3[0], scratch3[1]
        status = inverse(nat, mass_matrix, 8, full)
        if status != L.OK:
            return status
        status = inverse(nat, full[3:6, 3:6], 3, block)
        if status != L.OK:
            return status
        inertia = (block[0, 0], block[0, 1], block[0, 2], block[1, 0], block[1, 1], block[1, 2],
                   block[2, 0], block[2, 1], block[2, 2])
    principal = (maximum(inertia[0], 1.0e-6), maximum(inertia[4], 1.0e-6), maximum(inertia[8], 1.0e-6))
    attitude_gain = (principal[0] * c[L.C_AXIS_FREQUENCY_SQUARED], principal[1] * c[L.C_AXIS_FREQUENCY_SQUARED + 1],
                     principal[2] * c[L.C_AXIS_FREQUENCY_SQUARED + 2])
    rate_gain = (c[L.C_TWO_DAMPING] * principal[0] * c[L.C_AXIS_FREQUENCY],
                 c[L.C_TWO_DAMPING + 1] * principal[1] * c[L.C_AXIS_FREQUENCY + 1],
                 c[L.C_TWO_DAMPING + 2] * principal[2] * c[L.C_AXIS_FREQUENCY + 2])

    position_error = (s[L.S_POS] - reference[L.REF_POSITION], s[L.S_POS + 1] - reference[L.REF_POSITION + 1],
                      s[L.S_POS + 2] - reference[L.REF_POSITION + 2])
    velocity_error = (s[L.S_VEL] - reference[L.REF_VELOCITY], s[L.S_VEL + 1] - reference[L.REF_VELOCITY + 1],
                      s[L.S_VEL + 2] - reference[L.REF_VELOCITY + 2])
    period = c[L.C_CONTROL_PERIOD]
    if period > 0.0:
        for i in range(3):
            bound = c[L.C_INTEGRAL_BOUND + i]
            integral[i] = clip_bounds(integral[i] + position_error[i] * period, -bound, bound)
    desired_acceleration = (_desired_acceleration(c, reference, position_error, velocity_error, integral, 0),
                            _desired_acceleration(c, reference, position_error, velocity_error, integral, 1),
                            _desired_acceleration(c, reference, position_error, velocity_error, integral, 2))
    extra = 0.0
    if s[L.S_PL_PRESENT] != 0.0 and attached and pi[L.PI_PL_ENABLED] != 0:
        extra = p[L.P_PL_MASS]
    mass = p[L.P_DRY_MASS] + extra
    g = p[L.P_GRAVITY]
    desired_force = (mass * (desired_acceleration[0] + 0.0), mass * (desired_acceleration[1] + 0.0),
                     mass * (desired_acceleration[2] + g))
    desired = _desired_rotation(nat, desired_force, reference[L.REF_YAW])
    rotation_t = transpose(rotation)
    difference = gemm(transpose(desired), rotation)
    other = gemm(rotation_t, desired)
    error_matrix = (difference[0] - other[0], difference[1] - other[1], difference[2] - other[2],
                    difference[3] - other[3], difference[4] - other[4], difference[5] - other[5],
                    difference[6] - other[6], difference[7] - other[7], difference[8] - other[8])
    error_vee = vee(error_matrix)
    attitude_error = (0.5 * error_vee[0], 0.5 * error_vee[1], 0.5 * error_vee[2])
    desired_rate = gemv(other, (0.0, 0.0, reference[L.REF_YAW_RATE]))
    omega = get3(s, L.S_OMEGA)
    rate_error = (omega[0] - desired_rate[0], omega[1] - desired_rate[1], omega[2] - desired_rate[2])
    gyroscopic = cross3(omega, gemv(inertia, omega))
    torque = (-attitude_gain[0] * attitude_error[0] - rate_gain[0] * rate_error[0] + gyroscopic[0] - gravity[3],
              -attitude_gain[1] * attitude_error[1] - rate_gain[1] * rate_error[1] + gyroscopic[1] - gravity[4],
              -attitude_gain[2] * attitude_error[2] - rate_gain[2] * rate_error[2] + gyroscopic[2] - gravity[5])
    collective = py_max(0.0, dot3(desired_force, (rotation[2], rotation[5], rotation[8])))
    for i in range(3):
        targets[i] = desired_rate[i] - attitude_gain[i] * attitude_error[i] / maximum(rate_gain[i], 1e-12)
    targets[3] = collective

    voltage = bus_voltage if bus_voltage > 0.0 else c[L.C_NOMINAL_VOLTAGE]
    thrust = _mix(c, allocation, nat, collective, torque, voltage)
    throttle = throttle_for_speed(p, nat, speed_for_thrust(p, thrust), voltage)

    joint0 = 0.0
    joint1 = 0.0
    if pi[L.PI_ARM_ENABLED] != 0:
        target0 = clip_bounds(reference[L.REF_JOINT_POSITION], p[L.P_LOWER], p[L.P_UPPER])
        target1 = clip_bounds(reference[L.REF_JOINT_POSITION + 1], p[L.P_LOWER + 1], p[L.P_UPPER + 1])
        joint_gravity0 = -gravity[6]
        joint_gravity1 = -gravity[7]
        position_goal0, position_goal1 = target0, target1
        if ci[L.CI_COMPENSATE_SAG] != 0:
            position_goal0 = position_goal0 + joint_gravity0 / c[L.C_SAG_DIVISOR]
            position_goal1 = position_goal1 + joint_gravity1 / c[L.C_SAG_DIVISOR + 1]
        inertia0 = maximum(mass_matrix[6, 6], 1.0e-6)
        inertia1 = maximum(mass_matrix[7, 7], 1.0e-6)
        kp0 = inertia0 * c[L.C_JOINT_FREQUENCY_SQUARED]
        kp1 = inertia1 * c[L.C_JOINT_FREQUENCY_SQUARED + 1]
        kd0 = c[L.C_JOINT_TWO_DAMPING] * inertia0 * c[L.C_JOINT_FREQUENCY]
        kd1 = c[L.C_JOINT_TWO_DAMPING] * inertia1 * c[L.C_JOINT_FREQUENCY + 1]
        acceleration0 = reference[L.REF_JOINT_ACCELERATION]
        acceleration1 = reference[L.REF_JOINT_ACCELERATION + 1]

        from_mass0 = fma(mass_matrix[6, 6], acceleration0, mass_matrix[6, 7] * acceleration1)
        from_mass1 = fma(mass_matrix[7, 6], acceleration0, mass_matrix[7, 7] * acceleration1)
        torque0 = (kp0 * (target0 - s[L.S_Q]) + kd0 * (reference[L.REF_JOINT_VELOCITY] - s[L.S_QD])
                   + joint_gravity0 + from_mass0)
        torque1 = (kp1 * (target1 - s[L.S_Q + 1]) + kd1 * (reference[L.REF_JOINT_VELOCITY + 1] - s[L.S_QD + 1])
                   + joint_gravity1 + from_mass1)
        limit0 = p[L.P_SV_CURRENT_LIMIT]
        limit1 = p[L.P_SV_CURRENT_LIMIT + 1]
        current0 = clip_bounds(torque0 / p[L.P_SV_KT], -limit0, limit0)
        current1 = clip_bounds(torque1 / p[L.P_SV_KT + 1], -limit1, limit1)
        joint0 = position_goal0 if pi[L.PI_SV_POSITION_MODE] != 0 else current0
        joint1 = position_goal1 if pi[L.PI_SV_POSITION_MODE + 1] != 0 else current1
    gripper = reference[L.REF_GRIPPER]

    for i in range(4):
        out[i] = throttle[i]
    out[4] = joint0
    out[5] = joint1
    out[6] = gripper
    return _clipped_action(out)

@jit
def _clipped_action(values):
    """``Action(...)`` validation, then ``Action.clipped()``, in place on a 7-vector."""
    if not _finite(values, 4):
        return L.ERR_THROTTLE_NONFINITE
    if not (np.isfinite(values[4]) and np.isfinite(values[5])):
        return L.ERR_JOINT_COMMANDS_NONFINITE
    if not np.isfinite(values[6]):
        return L.ERR_GRIPPER_COMMAND_NONFINITE
    for i in range(4):
        values[i] = clip(values[i], 0.0, 1.0)
    values[6] = py_min(1.0, py_max(-1.0, values[6]))
    return L.OK

@jit
def exploration_apply(p, pi, baseline, offset, command):
    """Mirrors ``CommandExploration.apply``: clamps ``baseline`` in place, writes ``command``."""
    baseline[4] = clamp_goal_joint(p, pi, 0, baseline[4])
    baseline[5] = clamp_goal_joint(p, pi, 1, baseline[5])
    status = _clipped_action(baseline)
    if status != L.OK:
        return status
    for i in range(7):
        command[i] = baseline[i] + offset[i]
    command[4] = clamp_goal_joint(p, pi, 0, command[4])
    command[5] = clamp_goal_joint(p, pi, 1, command[5])
    return _clipped_action(command)

@jit
def _abs_max(a, b, c):
    """``float(np.max(np.abs([a, b, c])))`` (NaN-propagating)."""
    best = abs(a)
    for value in (abs(b), abs(c)):
        if value != value or best != best:
            return np.nan
        if value > best:
            best = value
    return best

@jit
def _abs_max2(a, b):
    """``float(np.max(np.abs([a, b])))`` (NaN-propagating)."""
    first, second = abs(a), abs(b)
    if first != first or second != second:
        return np.nan
    return second if second > first else first

@jit
def check_envelope(p, s, limits, aux):
    """Mirrors ``runner._check_envelope``."""
    altitude = s[L.S_POS + 2]
    if not (limits[L.E_MIN_ALTITUDE] <= altitude <= limits[L.E_MAX_ALTITUDE]):
        aux[L.A_ERROR_VALUE] = altitude
        return L.ERR_ENV_ALTITUDE
    if _abs_max(s[L.S_VEL], s[L.S_VEL + 1], s[L.S_VEL + 2]) > limits[L.E_MAX_LINEAR]:
        return L.ERR_ENV_LINEAR
    if _abs_max(s[L.S_OMEGA], s[L.S_OMEGA + 1], s[L.S_OMEGA + 2]) > limits[L.E_MAX_ANGULAR]:
        return L.ERR_ENV_ANGULAR
    if _abs_max2(s[L.S_QD], s[L.S_QD + 1]) > limits[L.E_MAX_JOINT_SPEED]:
        return L.ERR_ENV_JOINT_SPEED
    tolerance = limits[L.E_JOINT_TOLERANCE]
    for j in range(2):
        if s[L.S_Q + j] < p[L.P_LOWER + j] - tolerance or s[L.S_Q + j] > p[L.P_UPPER + j] + tolerance:
            return L.ERR_ENV_JOINT_POSITION
    return L.OK

@jit
def run_episode(p, pi, c, ci, allocation, integral, s, mem, scratch, info, references, offsets, limits,
                transitions, log_stride, control_stride, scratch3, applied, outputs, accelerations, conditions,
                events, targets, requested, baselines, interval_states, interval_observations,
                interval_observation_times, result):
    """The episode loop of ``runner._run_loop``; fills the logs and ``result`` (``layout.EP_*``)."""
    aux, iaux = mem[0], mem[1]
    obs_time, obs_values = mem[5], mem[6]
    ws = scratch[0]
    action = np.zeros(7)
    control = 0
    completed = 0
    intervals = 0
    result[L.EP_STATUS] = L.OK
    for transition in range(transitions):
        for local in range(log_stride):
            step = transition * log_stride + local
            if step % control_stride == 0 or step == 0:
                reference = references[control]
                baseline = baselines[control]
                status = controller_compute(p, pi, c, ci, allocation, integral, s, reference, info[L.I_BUS_VOLTAGE],
                                            ws, scratch3, baseline, targets[control])
                if status == L.OK:
                    status = exploration_apply(p, pi, baseline, offsets[control], action)
                if status != L.OK:
                    result[L.EP_STATUS] = status
                    result[L.EP_STATUS_STEP] = step
                    result[L.EP_STATUS_STAGE] = L.STAGE_CONTROLLER
                    result[L.EP_COMPLETED_STEPS] = completed
                    result[L.EP_INTERVALS] = intervals
                    result[L.EP_CONTROLS] = control
                    return
                for i in range(7):
                    requested[control, i] = action[i]
                control += 1
            status = physics_step(p, pi, s, action, mem, scratch, info)
            if status != L.OK:
                result[L.EP_STATUS_STAGE] = L.STAGE_STEP
                result[L.EP_STATUS] = status
                result[L.EP_STATUS_STEP] = step
                result[L.EP_COMPLETED_STEPS] = completed
                result[L.EP_INTERVALS] = intervals
                result[L.EP_CONTROLS] = control
                return
            for i in range(7):
                applied[step, i] = info[L.I_APPLIED + i]
            for i in range(29):
                outputs[step, i] = info[L.I_DUTY + i]
            for i in range(14):
                accelerations[step, i] = info[L.I_GEN_ACC + i]
            conditions[step] = info[L.I_CONDITION]
            events[step, 0] = info[L.I_GRASP_EVENT] != 0.0
            events[step, 1] = info[L.I_RELEASE_EVENT] != 0.0
            events[step, 2] = info[L.I_SLIP_EVENT] != 0.0
            completed += 1
            status = check_envelope(p, s, limits, aux)
            if status != L.OK:
                result[L.EP_STATUS_STAGE] = L.STAGE_ENVELOPE
                if local == log_stride - 1:
                    _record_interval(s, obs_time, obs_values, iaux, intervals, interval_states,
                                     interval_observations, interval_observation_times)
                    intervals += 1
                result[L.EP_STATUS] = status
                result[L.EP_STATUS_STEP] = step
                result[L.EP_COMPLETED_STEPS] = completed
                result[L.EP_INTERVALS] = intervals
                result[L.EP_CONTROLS] = control
                return
        _record_interval(s, obs_time, obs_values, iaux, intervals, interval_states, interval_observations,
                         interval_observation_times)
        intervals += 1
    result[L.EP_COMPLETED_STEPS] = completed
    result[L.EP_INTERVALS] = intervals
    result[L.EP_CONTROLS] = control

@jit
def _record_interval(s, obs_time, obs_values, iaux, row, states, observations, observation_times):
    for i in range(L.S_SIZE):
        states[row, i] = s[i]
    head = iaux[L.IA_OBS_HEAD]
    for i in range(L.N_OBS):
        observations[row, i] = obs_values[head, i]
    observation_times[row] = obs_time[head]

_NUMERICAL = ("FloatingPointError", "LinAlgError")

def _limits(limits) -> np.ndarray:
    values = np.zeros(L.E_SIZE)
    values[L.E_MIN_ALTITUDE] = limits.min_altitude_m
    values[L.E_MAX_ALTITUDE] = limits.max_altitude_m
    values[L.E_MAX_LINEAR] = limits.max_linear_speed_mps
    values[L.E_MAX_ANGULAR] = limits.max_angular_speed_radps
    values[L.E_MAX_JOINT_SPEED] = limits.max_joint_speed_radps
    values[L.E_JOINT_TOLERANCE] = limits.joint_limit_tolerance_rad
    return values

def run_compiled_episode(episode, scenario, rates, limits):
    """Run ``episode`` (a reset ``_Episode`` on ``CompiledAerialManipulatorSimulator``) in one kernel call."""
    from phy_simulator.compiled.step import MAX_SENSOR_DRAWS

    simulator = episode.simulator
    physics_steps = int(round(scenario.duration_s * rates.physics_hz))
    log_stride, control_stride = rates.physics_per_log, rates.physics_per_control
    transitions = physics_steps // log_stride
    steps = transitions * log_stride
    controls = (steps + control_stride - 1) // control_stride

    references = np.empty((controls, L.REF_SIZE))
    offsets = np.empty((controls, 7))
    dt = simulator.dt
    time_s = float(simulator.state.time)
    index = 0
    for step in range(steps):
        if step % control_stride == 0:
            sample = scenario.reference.sample(step / rates.physics_hz)
            references[index] = np.r_[sample.position, sample.velocity, sample.acceleration, sample.yaw,
                                      sample.yaw_rate, sample.joint_position, sample.joint_velocity,
                                      sample.joint_acceleration, sample.gripper]
            offsets[index] = episode.exploration.offset(time_s)
            index += 1
        time_s += dt

    c, ci, allocation = controller_arrays(episode.controller)
    integral = np.array(episode.controller._position_integral, dtype=np.float64)
    memory = simulator._sync_streams(MAX_SENSOR_DRAWS * (steps + 1), 3 * steps)
    s = simulator.state.full_vector()
    initial_state = s.copy()
    initial_observation = simulator.observe()
    initial_time = simulator.observation_time
    initial_labels = simulator.state.event_labels()

    applied = np.zeros((steps, 7))
    outputs = np.zeros((steps, 29))
    accelerations = np.zeros((steps, 14))
    conditions = np.zeros(steps)
    events = np.zeros((steps, 3), dtype=np.int8)
    targets = np.zeros((controls, 4))
    requested = np.zeros((controls, 7))
    baselines = np.zeros((controls, 7))
    interval_states = np.zeros((transitions, L.S_SIZE))
    interval_observations = np.zeros((transitions, L.N_OBS))
    interval_times = np.zeros(transitions)
    result = np.zeros(L.EP_SIZE, dtype=np.int64)
    scratch3 = (np.zeros((8, 8)), np.zeros((3, 3)))
    run_episode(simulator._p, simulator._pi, c, ci, allocation, integral, s, memory, simulator._scratch,
                simulator._info, references, offsets, _limits(limits), transitions, log_stride, control_stride,
                scratch3, applied, outputs, accelerations, conditions, events, targets, requested, baselines,
                interval_states, interval_observations, interval_times, result)
    simulator._store_cursors()

    log = episode_log_from_arrays(
        result=result, error_value=float(simulator._memory[0][L.A_ERROR_VALUE]), rates=rates,
        initial=(initial_state, initial_observation, initial_time, initial_labels), applied=applied,
        outputs=outputs, accelerations=accelerations, conditions=conditions, events=events, targets=targets,
        references=references, requested=requested, baselines=baselines, interval_states=interval_states,
        interval_observations=interval_observations, interval_times=interval_times)
    episode.controller._position_integral = integral
    return log

def episode_log_from_arrays(*, result, error_value, rates, initial, applied, outputs, accelerations, conditions,
                            events, targets, references, requested, baselines, interval_states,
                            interval_observations, interval_times):
    "Turn the episode kernel's logs into an ``EpisodeLog`` with the reference's termination rules."
    from .runner import EnvelopeViolation, EpisodeLog

    log_stride, control_stride = rates.physics_per_log, rates.physics_per_control
    status = int(result[L.EP_STATUS])
    status_step = int(result[L.EP_STATUS_STEP])
    completed = int(result[L.EP_COMPLETED_STEPS])
    kept = int(result[L.EP_INTERVALS])
    termination_reason = termination_kind = termination_time = None
    if status != L.OK:
        kind, _ = L.ERROR_MESSAGES[status]
        error = exception_for(status, error_value, envelope_type=EnvelopeViolation)
        stage = int(result[L.EP_STATUS_STAGE])

        if stage == L.STAGE_ENVELOPE and kind == "EnvelopeViolation":
            termination_kind = "envelope_violation"
        elif stage == L.STAGE_STEP and kind in _NUMERICAL:
            termination_kind = "numerical_error"
        else:
            raise error
        termination_reason = str(error)
        termination_time = (status_step + 1) / rates.physics_hz

    maximum_condition = 0.0
    for value in conditions[:completed]:
        if value > 0.0:
            maximum_condition = max(maximum_condition, float(value))
    per_interval = log_stride // control_stride
    names = ("grasp", "release", "slip")
    initial_state, initial_observation, initial_time, initial_labels = initial
    log = EpisodeLog([initial_state], [initial_observation], [initial_time], [initial_labels], [], [], [], [], [], [],
                     [], [], [], maximum_condition, termination_reason, termination_kind, termination_time)
    for interval in range(kept):
        first, last = interval * log_stride, (interval + 1) * log_stride
        controls_first, controls_last = interval * per_interval, (interval + 1) * per_interval
        interval_events: dict[str, float] = {}
        for step in range(first, last):
            for column, name in enumerate(names):
                if events[step, column]:
                    stamp = step / rates.physics_hz if name == "release" else (step + 1) / rates.physics_hz
                    interval_events[name] = stamp
                    log.all_events.append({"type": name, "time_s": stamp})
        log.baseline_sequences.append(baselines[controls_first:controls_last].copy())
        log.target_rows.append(targets[controls_first:controls_last].copy())
        log.reference_rows.append(references[controls_first:controls_last].copy())
        log.requested_sequences.append(requested[controls_first:controls_last].copy())
        log.applied_sequences.append(applied[first:last].copy())
        log.output_sequences.append(outputs[first:last].copy())
        log.acceleration_sequences.append(accelerations[first:last].copy())
        log.event_times.append(interval_events)
        row = interval_states[interval].copy()
        log.states.append(row)
        log.observations.append(interval_observations[interval].copy())
        log.observation_times.append(float(interval_times[interval]))
        log.labels.append(np.asarray(
            [row[L.S_PL_PRESENT] != 0.0, row[L.S_PL_ATTACHED] != 0.0, row[L.S_GRIP_CONTACT] != 0.0,
             row[L.S_PL_GROUND] != 0.0, row[L.S_VEH_GROUND] != 0.0,
             "grasp" in interval_events, "release" in interval_events, "slip" in interval_events], dtype=np.int8))
    return log
