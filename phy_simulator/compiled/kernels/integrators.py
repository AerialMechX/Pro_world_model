'Kernels mirroring :mod:`phy_simulator.sim.integrators`.'

from __future__ import annotations

from .._jit import jit
from .. import layout as L
from .math3d import get3, get4, integrate_body_quaternion, maximum, normalize_quaternion, quaternion_multiply
from .multibody import W_NATIVE, evaluate

_V, _QR, _JR, _ACC, _RACC = 0, 3, 7, 9, 17
RATE_SIZE = 21

@jit
def _record_rates(work, res, row):
    """Append one RK4 stage: ``(v, 0.5 * q x [0, omega], qd, acceleration, rotor_acceleration)``."""
    status, product = quaternion_multiply(get4(work, L.S_QUAT),
                                          (0.0, work[L.S_OMEGA], work[L.S_OMEGA + 1], work[L.S_OMEGA + 2]))
    if status != L.OK:
        return status
    for i in range(3):
        row[_V + i] = work[L.S_VEL + i]
    for i in range(4):
        row[_QR + i] = 0.5 * product[i]
        row[_RACC + i] = res[L.R_ROTOR_ACC + i]
    row[_JR] = work[L.S_QD]
    row[_JR + 1] = work[L.S_QD + 1]
    for i in range(8):
        row[_ACC + i] = res[L.R_ACC + i]
    return L.OK

@jit
def _shift(s, rates, duration, work):
    """Mirrors ``RungeKutta4._shifted`` into ``work`` (already a copy of ``s``)."""
    for i in range(3):
        work[L.S_POS + i] = s[L.S_POS + i] + rates[_V + i] * duration
        work[L.S_VEL + i] = s[L.S_VEL + i] + rates[_ACC + i] * duration
        work[L.S_OMEGA + i] = s[L.S_OMEGA + i] + rates[_ACC + 3 + i] * duration
    status, quaternion = normalize_quaternion(
        (s[L.S_QUAT] + rates[_QR] * duration, s[L.S_QUAT + 1] + rates[_QR + 1] * duration,
         s[L.S_QUAT + 2] + rates[_QR + 2] * duration, s[L.S_QUAT + 3] + rates[_QR + 3] * duration))
    if status != L.OK:
        return status
    for i in range(4):
        work[L.S_QUAT + i] = quaternion[i]
    for i in range(2):
        work[L.S_Q + i] = s[L.S_Q + i] + rates[_JR + i] * duration
        work[L.S_QD + i] = s[L.S_QD + i] + rates[_ACC + 6 + i] * duration
    for i in range(4):
        work[L.S_ROTOR + i] = maximum(s[L.S_ROTOR + i] + rates[_RACC + i] * duration, 0.0)
    return L.OK

@jit
def _combine(rates, index):
    return (rates[0, index] + 2.0 * rates[1, index] + 2.0 * rates[2, index] + rates[3, index]) / 6.0

@jit
def rk4_step(p, pi, s, dt, duty, check_condition, ws, work, rates, first, scratch):
    """Mirrors ``RungeKutta4.step``: advances ``s`` by ``dt``; stage 0's result goes to ``first``."""
    for i in range(L.S_SIZE):
        work[i] = s[i]
    for index in range(4):
        if index == 0:
            status = evaluate(p, pi, s, duty, check_condition, ws, first)
            if status != L.OK:
                return status
            status = _record_rates(s, first, rates[0])
        else:
            duration = (0.5 if index < 3 else 1.0) * dt
            status = _shift(s, rates[index - 1], duration, work)
            if status != L.OK:
                return status
            status = evaluate(p, pi, work, duty, False, ws, scratch)
            if status != L.OK:
                return status
            status = _record_rates(work, scratch, rates[index])
        if status != L.OK:
            return status

    position = (s[L.S_POS] + _combine(rates, _V) * dt, s[L.S_POS + 1] + _combine(rates, _V + 1) * dt,
                s[L.S_POS + 2] + _combine(rates, _V + 2) * dt)
    status, quaternion = normalize_quaternion(
        (s[L.S_QUAT] + _combine(rates, _QR) * dt, s[L.S_QUAT + 1] + _combine(rates, _QR + 1) * dt,
         s[L.S_QUAT + 2] + _combine(rates, _QR + 2) * dt, s[L.S_QUAT + 3] + _combine(rates, _QR + 3) * dt))
    if status != L.OK:
        return status
    for i in range(3):
        s[L.S_POS + i] = position[i]
    for i in range(4):
        s[L.S_QUAT + i] = quaternion[i]
    for i in range(3):
        s[L.S_VEL + i] = s[L.S_VEL + i] + _combine(rates, _ACC + i) * dt
        s[L.S_OMEGA + i] = s[L.S_OMEGA + i] + _combine(rates, _ACC + 3 + i) * dt
    if pi[L.PI_ARM_ENABLED] != 0:
        for i in range(2):
            s[L.S_Q + i] = s[L.S_Q + i] + _combine(rates, _JR + i) * dt
            s[L.S_QD + i] = s[L.S_QD + i] + _combine(rates, _ACC + 6 + i) * dt
    for i in range(4):
        s[L.S_ROTOR + i] = maximum(s[L.S_ROTOR + i] + _combine(rates, _RACC + i) * dt, 0.0)
    return L.OK

@jit
def semi_implicit_step(p, pi, s, dt, duty, check_condition, ws, first):
    """Mirrors ``SemiImplicitEuler.step``."""
    status = evaluate(p, pi, s, duty, check_condition, ws, first)
    if status != L.OK:
        return status
    previous_omega = get3(s, L.S_OMEGA)
    for i in range(3):
        s[L.S_VEL + i] = s[L.S_VEL + i] + first[L.R_ACC + i] * dt
        s[L.S_OMEGA + i] = s[L.S_OMEGA + i] + first[L.R_ACC + 3 + i] * dt
    if pi[L.PI_ARM_ENABLED] != 0:
        for i in range(2):
            s[L.S_QD + i] = s[L.S_QD + i] + first[L.R_ACC + 6 + i] * dt
            s[L.S_Q + i] = s[L.S_Q + i] + s[L.S_QD + i] * dt
    for i in range(4):
        s[L.S_ROTOR + i] = maximum(s[L.S_ROTOR + i] + first[L.R_ROTOR_ACC + i] * dt, 0.0)
    for i in range(3):
        s[L.S_POS + i] = s[L.S_POS + i] + s[L.S_VEL + i] * dt
    average = (0.5 * (previous_omega[0] + s[L.S_OMEGA]), 0.5 * (previous_omega[1] + s[L.S_OMEGA + 1]),
               0.5 * (previous_omega[2] + s[L.S_OMEGA + 2]))
    status, quaternion = integrate_body_quaternion(ws[W_NATIVE], get4(s, L.S_QUAT), average, dt)
    if status != L.OK:
        return status
    for i in range(4):
        s[L.S_QUAT + i] = quaternion[i]
    return L.OK
