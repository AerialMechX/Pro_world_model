'Kernels mirroring :mod:`phy_simulator.math3d`, plus elementwise tuple algebra.'

from __future__ import annotations

import math

import numpy as np

from .._jit import jit
from .. import layout as L
from .blas import cos1, dot4, sin1

@jit
def clip(x, lower, upper):
    """``np.clip`` with *scalar* bounds: NaN passes through, a value equal to a bound is kept."""
    if x < lower:
        return lower
    if x > upper:
        return upper
    return x

@jit
def clip_bounds(x, lower, upper):
    """``np.clip`` with *array* bounds, which NumPy evaluates with its C macro:
    ``min(max(x, lower), upper)`` returning the bound on a tie (so signed zeros
    differ from :func:`clip`, the scalar-bounds path)."""
    held = x if (x != x or x > lower) else lower
    return held if (held != held or held < upper) else upper

@jit
def maximum(a, b):
    """``np.maximum`` on scalars (NaN-propagating)."""
    if a != a:
        return a
    if b != b:
        return b
    return a if a > b else b

@jit
def minimum(a, b):
    """``np.minimum`` on scalars (NaN-propagating)."""
    if a != a:
        return a
    if b != b:
        return b
    return a if a < b else b

@jit
def py_max(a, b):
    """Python's builtin ``max(a, b)``: the first argument unless the second is larger."""
    return b if b > a else a

@jit
def py_min(a, b):
    """Python's builtin ``min(a, b)``: the first argument unless the second is smaller."""
    return b if b < a else a

@jit
def sign(x):
    """``np.sign`` on a scalar."""
    if x > 0.0:
        return 1.0
    if x < 0.0:
        return -1.0
    if x == 0.0:
        return 0.0
    return x

@jit
def isfinite3(v):
    return math.isfinite(v[0]) and math.isfinite(v[1]) and math.isfinite(v[2])

@jit
def isfinite4(q):
    return math.isfinite(q[0]) and math.isfinite(q[1]) and math.isfinite(q[2]) and math.isfinite(q[3])

@jit
def add3(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

@jit
def sub3(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

@jit
def scale3(s, a):
    return (s * a[0], s * a[1], s * a[2])

@jit
def neg3(a):
    return (-a[0], -a[1], -a[2])

@jit
def mul3(a, b):
    """Elementwise product."""
    return (a[0] * b[0], a[1] * b[1], a[2] * b[2])

@jit
def cross3(a, b):
    """Mirrors ``math3d.cross3``."""
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

@jit
def get3(array, offset):
    return (array[offset], array[offset + 1], array[offset + 2])

@jit
def put3(array, offset, value):
    array[offset] = value[0]
    array[offset + 1] = value[1]
    array[offset + 2] = value[2]

@jit
def get4(array, offset):
    return (array[offset], array[offset + 1], array[offset + 2], array[offset + 3])

@jit
def put4(array, offset, value):
    array[offset] = value[0]
    array[offset + 1] = value[1]
    array[offset + 2] = value[2]
    array[offset + 3] = value[3]

@jit
def get9(array, offset):
    return (array[offset], array[offset + 1], array[offset + 2],
            array[offset + 3], array[offset + 4], array[offset + 5],
            array[offset + 6], array[offset + 7], array[offset + 8])

@jit
def put9(array, offset, m):
    for index in range(9):
        array[offset + index] = m[index]

@jit
def column(m, j):
    """Column ``j`` of a row-major 3x3 tuple (``m[:, j]``)."""
    return (m[j], m[3 + j], m[6 + j])

@jit
def skew_fast(v):
    """Mirrors ``math3d.skew_fast``."""
    x, y, z = v[0], v[1], v[2]
    return (0.0, -z, y, z, 0.0, -x, -y, x, 0.0)

@jit
def vee(m):
    """Mirrors ``math3d.vee``."""
    return (m[7], m[2], m[3])

@jit
def smoothstep(value):
    """Mirrors ``math3d.smoothstep`` for a scalar."""
    clamped = clip(value, 0.0, 1.0)
    return clamped * clamped * (3.0 - 2.0 * clamped)

@jit
def quaternion_to_matrix_fast(q):
    """Mirrors ``math3d.quaternion_to_matrix_fast``."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    return (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y),
            2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
            2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y))

@jit
def normalize_quaternion(q):
    """Mirrors ``math3d.normalize_quaternion`` (without a reference); returns ``(status, q)``."""
    if not isfinite4(q):
        return L.ERR_QUATERNION_NONFINITE, q
    norm = math.sqrt(dot4(q, q))
    if norm < 1.0e-12:
        return L.ERR_QUATERNION_ZERO, q
    return L.OK, (q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm)

@jit
def quaternion_multiply_unchecked(left, right):
    """The Hamilton product of ``math3d.quaternion_multiply`` without its finiteness checks."""
    w1, x1, y1, z1 = left[0], left[1], left[2], left[3]
    w2, x2, y2, z2 = right[0], right[1], right[2], right[3]
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)

@jit
def quaternion_multiply(left, right):
    """Mirrors ``math3d.quaternion_multiply``; returns ``(status, q)``."""
    if not isfinite4(left):
        return L.ERR_LEFT_NONFINITE, left
    if not isfinite4(right):
        return L.ERR_RIGHT_NONFINITE, right
    return L.OK, quaternion_multiply_unchecked(left, right)

@jit
def quaternion_conjugate(q):
    """Mirrors ``math3d.quaternion_conjugate``; returns ``(status, q)``."""
    if not isfinite4(q):
        return L.ERR_QUATERNION_NONFINITE, q
    return L.OK, (q[0] * 1.0, q[1] * -1.0, q[2] * -1.0, q[3] * -1.0)

@jit
def quaternion_to_matrix(q):
    """Mirrors ``math3d.quaternion_to_matrix``; returns ``(status, R)``."""
    status, n = normalize_quaternion(q)
    return status, quaternion_to_matrix_fast(n)

@jit
def matrix_to_quaternion(m):
    """Mirrors ``math3d.matrix_to_quaternion``; returns ``(status, q)``."""
    trace = m[0] + m[4] + m[8]
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        q = (0.25 * scale, (m[7] - m[5]) / scale, (m[2] - m[6]) / scale, (m[3] - m[1]) / scale)
    else:

        index = 0
        best = m[0]
        if best == best:
            for candidate, value in ((1, m[4]), (2, m[8])):
                if value != value:
                    index = candidate
                    break
                if value > best:
                    index = candidate
                    best = value
        if index == 0:
            scale = 2.0 * np.sqrt(py_max(1.0 + m[0] - m[4] - m[8], 0.0))
            q = ((m[7] - m[5]) / scale, 0.25 * scale, (m[1] + m[3]) / scale, (m[2] + m[6]) / scale)
        elif index == 1:
            scale = 2.0 * np.sqrt(py_max(1.0 + m[4] - m[0] - m[8], 0.0))
            q = ((m[2] - m[6]) / scale, (m[1] + m[3]) / scale, 0.25 * scale, (m[5] + m[7]) / scale)
        else:
            scale = 2.0 * np.sqrt(py_max(1.0 + m[8] - m[0] - m[4], 0.0))
            q = ((m[3] - m[1]) / scale, (m[2] + m[6]) / scale, (m[5] + m[7]) / scale, 0.25 * scale)
    return normalize_quaternion(q)

@jit
def integrate_body_quaternion(nat, q, omega, dt):
    """Mirrors ``math3d.integrate_body_quaternion``; returns ``(status, q)``."""
    norm = np.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if norm < 1.0e-12:
        return L.ERR_QUATERNION_ZERO, q
    w0, x0, y0, z0 = q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm
    ax, ay, az = omega[0] * dt, omega[1] * dt, omega[2] * dt
    squared = ax * ax + ay * ay + az * az
    if not math.isfinite(squared):
        return L.ERR_OMEGA_NONFINITE, q
    angle = np.sqrt(squared)
    if angle < 1.0e-10:
        cw, scale = 1.0 - angle * angle / 8.0, 0.5
    else:
        half = 0.5 * angle
        cw, scale = cos1(nat, half), sin1(nat, half) / angle
    dx, dy, dz = ax * scale, ay * scale, az * scale
    rw = w0 * cw - x0 * dx - y0 * dy - z0 * dz
    rx = w0 * dx + x0 * cw + y0 * dz - z0 * dy
    ry = w0 * dy - x0 * dz + y0 * cw + z0 * dx
    rz = w0 * dz + x0 * dy - y0 * dx + z0 * cw
    result = (rw, rx, ry, rz)
    length = np.sqrt(dot4(result, result))
    rw, rx, ry, rz = rw / length, rx / length, ry / length, rz / length
    if rw * w0 + rx * x0 + ry * y0 + rz * z0 < 0.0:
        rw, rx, ry, rz = -rw, -rx, -ry, -rz
    return L.OK, (rw, rx, ry, rz)
