'Kernels mirroring :mod:`phy_simulator.models.propulsion`.'

from __future__ import annotations

import numpy as np

from .._jit import jit
from .. import layout as L
from .blas import dot4, tanh4
from ..native import fma
from .math3d import clip, cross3, maximum, py_max, smoothstep

@jit
def duty_from_throttle(p, throttle):
    """Mirrors ``PropulsionModel.duty_from_throttle`` for a 4-tuple."""
    idle = p[L.P_ESC_IDLE]
    scale = 1.0 - idle
    return (idle + scale * clip(throttle[0], 0.0, 1.0), idle + scale * clip(throttle[1], 0.0, 1.0),
            idle + scale * clip(throttle[2], 0.0, 1.0), idle + scale * clip(throttle[3], 0.0, 1.0))

@jit
def _bounded(raw, lower, limit):
    """``np.where(free, 0.0, clip(raw, lower, limit))`` for one channel."""
    if (raw > lower) and (raw < limit):
        return 0.0
    return clip(raw, lower, limit)

@jit
def _current_bounds(p, pi):
    limit = p[L.P_ESC_CURRENT_LIMIT]
    lower = -limit if pi[L.PI_ESC_BRAKING] != 0 else 0.0
    return lower, limit

@jit
def _subset_dot(duty, values, lower, limit, voltage, back_emf, resistance):
    """``duty[free] @ values[free]``: a ``ddot`` over the free channels only."""
    total = 0.0
    started = False
    for i in range(4):
        raw = (duty[i] * voltage - back_emf[i]) / resistance
        if (raw > lower) and (raw < limit):
            if started:
                total = fma(duty[i], values[i], total)
            else:
                total = duty[i] * values[i]
                started = True
    return total

@jit
def electrical(p, pi, nat, duty, speed, res):
    """Mirrors ``PropulsionModel.electrical``; writes duty, voltage, currents and shaft torque."""
    open_circuit = p[L.P_V_OPEN_CIRCUIT]
    battery_resistance = p[L.P_R_BATTERY]
    resistance = p[L.P_RESISTANCE]
    k_e = p[L.P_K_E]
    lower, limit = _current_bounds(p, pi)
    back_emf = (k_e * speed[0], k_e * speed[1], k_e * speed[2], k_e * speed[3])
    duty_duty = dot4(duty, duty)
    duty_emf = dot4(duty, back_emf)
    denominator = 1.0 + battery_resistance * duty_duty / resistance
    voltage = (open_circuit + battery_resistance * duty_emf / resistance) / denominator
    voltage = py_max(voltage, 0.0)
    current = res[L.R_MOTOR_CURRENT:L.R_MOTOR_CURRENT + 4]
    equal = True
    for i in range(4):
        raw = (duty[i] * voltage - back_emf[i]) / resistance
        current[i] = clip(raw, lower, limit)
        if not current[i] == raw:
            equal = False
    if not equal:
        converged = False
        ratio = battery_resistance / resistance
        for _ in range(8):
            raw0 = (duty[0] * voltage - back_emf[0]) / resistance
            raw1 = (duty[1] * voltage - back_emf[1]) / resistance
            raw2 = (duty[2] * voltage - back_emf[2]) / resistance
            raw3 = (duty[3] * voltage - back_emf[3]) / resistance
            bounded = (_bounded(raw0, lower, limit), _bounded(raw1, lower, limit), _bounded(raw2, lower, limit),
                       _bounded(raw3, lower, limit))
            free_emf = _subset_dot(duty, back_emf, lower, limit, voltage, back_emf, resistance)
            free_duty = _subset_dot(duty, duty, lower, limit, voltage, back_emf, resistance)
            voltage = py_max(0.0, (open_circuit - battery_resistance * dot4(duty, bounded) + ratio * free_emf)
                             / (1 + ratio * free_duty))
            for i in range(4):
                current[i] = clip((duty[i] * voltage - back_emf[i]) / resistance, lower, limit)
            duty_current = dot4(duty, (current[0], current[1], current[2], current[3]))
            if abs(voltage + battery_resistance * duty_current - open_circuit) < 1e-11:
                converged = True
                break
        if not converged:
            low = 0.0
            high = open_circuit + battery_resistance * (((duty[0] + duty[1]) + duty[2]) + duty[3]) * limit
            for _ in range(44):
                voltage = (low + high) / 2
                for i in range(4):
                    current[i] = clip((duty[i] * voltage - back_emf[i]) / resistance, lower, limit)
                duty_current = dot4(duty, (current[0], current[1], current[2], current[3]))
                if voltage + battery_resistance * duty_current > open_circuit:
                    high = voltage
                else:
                    low = voltage
    friction = p[L.P_MOTOR_FRICTION]
    friction_speed = p[L.P_MOTOR_FRICTION_SPEED]
    k_t = p[L.P_K_T]
    smoothed = tanh4(nat, (speed[0] / friction_speed, speed[1] / friction_speed, speed[2] / friction_speed,
                           speed[3] / friction_speed))
    for i in range(4):
        res[L.R_DUTY + i] = duty[i]
        res[L.R_SHAFT + i] = k_t * current[i] - friction * smoothed[i]
    res[L.R_BUS_VOLTAGE] = voltage
    res[L.R_BATTERY_CURRENT] = dot4(duty, (current[0], current[1], current[2], current[3]))

@jit
def rotor_acceleration(p, speed, res):
    """Mirrors ``PropulsionModel.rotor_acceleration`` using the shaft torque in ``res``."""
    inertia = p[L.P_ROTOR_INERTIA]
    for i in range(4):
        k_torque = p[L.P_K_TORQUE + i]
        acceleration = (res[L.R_SHAFT + i] - k_torque * speed[i] * speed[i]) / inertia
        if speed[i] <= 0.0 and acceleration < 0.0:
            acceleration = 0.0
        res[L.R_ROTOR_ACC + i] = acceleration

@jit
def _gain(radius, safe, taper, maximum_gain):
    """One rotor of ``ground_effect_gain`` below the cutoff."""
    ratio = radius / (4.0 * safe)
    raw = clip(1.0 / maximum(1.0 - ratio * ratio, 1.0e-3), 1.0, maximum_gain)
    window = 1.0 - smoothstep(taper)
    return 1.0 + (raw - 1.0) * window

@jit
def ground_effect_gain(p, pi, heights):
    """Mirrors ``PropulsionModel.ground_effect_gain``; returns a 4-tuple."""
    if not (pi[L.PI_GROUND_ENABLED] != 0 and pi[L.PI_GROUND_EFFECT] != 0):
        return (1.0, 1.0, 1.0, 1.0)
    radius = p[L.P_PROP_RADIUS]
    cutoff = p[L.P_GE_CUTOFF_RADII] * radius
    ground = p[L.P_GROUND_HEIGHT]
    floor = 0.30 * radius
    span = py_max(cutoff - 2.0 * radius, 1.0e-9)
    s0 = maximum(heights[0] - ground, floor)
    s1 = maximum(heights[1] - ground, floor)
    s2 = maximum(heights[2] - ground, floor)
    s3 = maximum(heights[3] - ground, floor)
    safe = (s0, s1, s2, s3)
    taper = ((s0 - 2.0 * radius) / span, (s1 - 2.0 * radius) / span,
             (s2 - 2.0 * radius) / span, (s3 - 2.0 * radius) / span)
    if taper[0] >= 1.0 and taper[1] >= 1.0 and taper[2] >= 1.0 and taper[3] >= 1.0:
        return (1.0, 1.0, 1.0, 1.0)
    maximum_gain = p[L.P_GE_MAX_GAIN]
    return (_gain(radius, safe[0], taper[0], maximum_gain), _gain(radius, safe[1], taper[1], maximum_gain),
            _gain(radius, safe[2], taper[2], maximum_gain), _gain(radius, safe[3], taper[3], maximum_gain))

@jit
def rotor_heights(p, position_z, rotation):
    """Mirrors ``CoupledDynamics.rotor_heights``."""

    r20, r21, r22 = rotation[6], rotation[7], rotation[8]
    o = L.P_ROTOR_POS
    return (position_z + fma(p[o + 2], r22, fma(p[o + 1], r21, p[o] * r20)),
            position_z + fma(p[o + 5], r22, fma(p[o + 4], r21, p[o + 3] * r20)),
            position_z + fma(p[o + 8], r22, fma(p[o + 7], r21, p[o + 6] * r20)),
            position_z + fma(p[o + 11], r22, fma(p[o + 10], r21, p[o + 9] * r20)))

@jit
def wrench(p, pi, speed, omega, air_body, heights, res):
    """Mirrors ``PropulsionModel.wrench``; reads shaft torque from and writes the wrench to ``res``."""
    gain = ground_effect_gain(p, pi, heights)
    drag = p[L.P_ROTOR_DRAG]
    in_plane = (air_body[0] - 0.0 * air_body[2], air_body[1] - 0.0 * air_body[2], air_body[2] - 1.0 * air_body[2])
    fx0 = fy0 = fz0 = 0.0
    tx0 = ty0 = tz0 = 0.0
    for i in range(4):
        thrust = p[L.P_K_THRUST + i] * speed[i] * speed[i] * gain[i]
        res[L.R_THRUSTS + i] = thrust
        res[L.R_GAIN + i] = gain[i]
        fx, fy, fz = 0.0, 0.0, thrust
        if drag > 0.0:
            rotor_drag = drag * speed[i]
            fx = fx - rotor_drag * in_plane[0]
            fy = fy - rotor_drag * in_plane[1]
            fz = fz - rotor_drag * in_plane[2]
        px, py, pz = p[L.P_ROTOR_POS + 3 * i], p[L.P_ROTOR_POS + 3 * i + 1], p[L.P_ROTOR_POS + 3 * i + 2]
        mx = py * fz - pz * fy
        my = pz * fx - px * fz
        mz = px * fy - py * fx
        if i == 0:
            fx0, fy0, fz0, tx0, ty0, tz0 = fx, fy, fz, mx, my, mz
        else:
            fx0, fy0, fz0 = fx0 + fx, fy0 + fy, fz0 + fz
            tx0, ty0, tz0 = tx0 + mx, ty0 + my, tz0 + mz
    spin = (p[L.P_SPIN], p[L.P_SPIN + 1], p[L.P_SPIN + 2], p[L.P_SPIN + 3])
    spin_torque = dot4(spin, (res[L.R_SHAFT], res[L.R_SHAFT + 1], res[L.R_SHAFT + 2], res[L.R_SHAFT + 3]))
    spin_speed = dot4(spin, speed)
    tz0 = tz0 - spin_torque
    momentum = p[L.P_ROTOR_INERTIA] * spin_speed
    if momentum != 0.0:
        gyro = cross3(omega, (0.0 * momentum, 0.0 * momentum, 1.0 * momentum))
        tx0, ty0, tz0 = tx0 - gyro[0], ty0 - gyro[1], tz0 - gyro[2]
    res[L.R_ROTOR_FORCE] = fx0
    res[L.R_ROTOR_FORCE + 1] = fy0
    res[L.R_ROTOR_FORCE + 2] = fz0
    res[L.R_ROTOR_TORQUE] = tx0
    res[L.R_ROTOR_TORQUE + 1] = ty0
    res[L.R_ROTOR_TORQUE + 2] = tz0

@jit
def _throttle(p, i, s, smoothed, divisor):
    """One rotor of ``throttle_for_speed``; ``s`` is the clamped speed, ``smoothed`` its tanh term."""
    idle = p[L.P_ESC_IDLE]
    torque = p[L.P_K_TORQUE + i] * s * s + p[L.P_MOTOR_FRICTION] * smoothed
    current = torque / p[L.P_K_T]
    motor_voltage = p[L.P_K_E] * s + p[L.P_RESISTANCE] * current
    duty = motor_voltage / divisor
    return clip((duty - idle) / (1.0 - idle), 0.0, 1.0)

@jit
def throttle_for_speed(p, nat, speed, bus_voltage):
    """Mirrors ``PropulsionModel.throttle_for_speed`` for a 4-tuple."""
    divisor = py_max(bus_voltage, 1.0e-6)
    s = (maximum(speed[0], 0.0), maximum(speed[1], 0.0), maximum(speed[2], 0.0), maximum(speed[3], 0.0))
    scale = p[L.P_MOTOR_FRICTION_SPEED]
    smoothed = tanh4(nat, (s[0] / scale, s[1] / scale, s[2] / scale, s[3] / scale))
    return (_throttle(p, 0, s[0], smoothed[0], divisor), _throttle(p, 1, s[1], smoothed[1], divisor),
            _throttle(p, 2, s[2], smoothed[2], divisor), _throttle(p, 3, s[3], smoothed[3], divisor))

@jit
def speed_for_thrust(p, thrust):
    """Mirrors ``PropulsionModel.speed_for_thrust`` for a 4-tuple."""
    return (np.sqrt(maximum(thrust[0], 0.0) / p[L.P_K_THRUST]),
            np.sqrt(maximum(thrust[1], 0.0) / p[L.P_K_THRUST + 1]),
            np.sqrt(maximum(thrust[2], 0.0) / p[L.P_K_THRUST + 2]),
            np.sqrt(maximum(thrust[3], 0.0) / p[L.P_K_THRUST + 3]))
