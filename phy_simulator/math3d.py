'Small, dependency-free SO(3) and quaternion utilities.'

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

try:  # numpy >= 2
    from numpy._core.umath import clip as _clip_ufunc
except ImportError:  # numpy < 2
    from numpy.core.umath import clip as _clip_ufunc

FloatArray = NDArray[np.float64]

def clip(value, lower, upper):
    '``np.clip`` without its Python-level dispatch.'
    return _clip_ufunc(value, lower, upper)

def vector(value: Sequence[float] | FloatArray, size: int, name: str) -> FloatArray:
    """Return a copied finite vector with a checked size."""
    result = np.array(value, dtype=np.float64).reshape(-1)
    if result.size != size:
        raise ValueError(f"{name} must contain {size} values, got {result.size}")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result

def skew(value: Sequence[float] | FloatArray) -> FloatArray:
    """Return the matrix ``[value]_x`` such that ``skew(a) @ b == a x b``."""
    x, y, z = vector(value, 3, "value")
    return np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)

def normalize_quaternion(
    quaternion: Sequence[float] | FloatArray,
    reference: Sequence[float] | FloatArray | None = None,
) -> FloatArray:
    """Normalize a quaternion and optionally preserve sign continuity."""
    q = vector(quaternion, 4, "quaternion")

    norm = math.sqrt(float(q.dot(q)))
    if norm < 1.0e-12:
        raise ValueError("quaternion norm is zero")
    q /= norm
    if reference is not None and float(q @ vector(reference, 4, "reference")) < 0.0:
        q = -q
    return q

def quaternion_multiply(
    left: Sequence[float] | FloatArray,
    right: Sequence[float] | FloatArray,
) -> FloatArray:
    """Hamilton product of two scalar-first quaternions."""
    w1, x1, y1, z1 = vector(left, 4, "left")
    w2, x2, y2, z2 = vector(right, 4, "right")
    return np.asarray(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )

def quaternion_conjugate(quaternion: Sequence[float] | FloatArray) -> FloatArray:
    q = vector(quaternion, 4, "quaternion")
    return q * np.asarray([1.0, -1.0, -1.0, -1.0], dtype=np.float64)

def quaternion_from_rotvec(rotation_vector: Sequence[float] | FloatArray) -> FloatArray:
    """Return a quaternion for an exponential-coordinate rotation."""
    value = vector(rotation_vector, 3, "rotation_vector")
    angle = float(np.linalg.norm(value))
    if angle < 1.0e-10:

        q = np.concatenate(([1.0 - angle * angle / 8.0], 0.5 * value))
        return normalize_quaternion(q)
    half = 0.5 * angle
    return np.concatenate(([np.cos(half)], np.sin(half) * value / angle)).astype(np.float64)

def quaternion_to_matrix(quaternion: Sequence[float] | FloatArray) -> FloatArray:
    """Convert a body-to-world quaternion to a rotation matrix."""
    w, x, y, z = normalize_quaternion(quaternion)
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )

def matrix_to_quaternion(matrix: Sequence[Sequence[float]] | FloatArray) -> FloatArray:
    """Convert a proper rotation matrix to a scalar-first quaternion."""
    rotation = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        q = np.asarray(
            [0.25 * scale, (rotation[2, 1] - rotation[1, 2]) / scale,
             (rotation[0, 2] - rotation[2, 0]) / scale,
             (rotation[1, 0] - rotation[0, 1]) / scale],
            dtype=np.float64,
        )
    else:
        index = int(np.argmax(np.diag(rotation)))
        if index == 0:
            scale = 2.0 * np.sqrt(max(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2], 0.0))
            q = np.asarray([(rotation[2, 1] - rotation[1, 2]) / scale, 0.25 * scale,
                            (rotation[0, 1] + rotation[1, 0]) / scale,
                            (rotation[0, 2] + rotation[2, 0]) / scale])
        elif index == 1:
            scale = 2.0 * np.sqrt(max(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2], 0.0))
            q = np.asarray([(rotation[0, 2] - rotation[2, 0]) / scale,
                            (rotation[0, 1] + rotation[1, 0]) / scale, 0.25 * scale,
                            (rotation[1, 2] + rotation[2, 1]) / scale])
        else:
            scale = 2.0 * np.sqrt(max(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1], 0.0))
            q = np.asarray([(rotation[1, 0] - rotation[0, 1]) / scale,
                            (rotation[0, 2] + rotation[2, 0]) / scale,
                            (rotation[1, 2] + rotation[2, 1]) / scale, 0.25 * scale])
    return normalize_quaternion(q)

def integrate_body_quaternion(
    quaternion: Sequence[float] | FloatArray,
    angular_velocity_body: Sequence[float] | FloatArray,
    dt: float,
) -> FloatArray:
    'Advance a body-to-world quaternion using the SO(3) exponential map.'
    q = np.asarray(quaternion, dtype=np.float64)
    norm = float(np.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]))
    if norm < 1.0e-12:
        raise ValueError("quaternion norm is zero")
    w0, x0, y0, z0 = q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm

    omega = np.asarray(angular_velocity_body, dtype=np.float64)
    ax, ay, az = float(omega[0]) * dt, float(omega[1]) * dt, float(omega[2]) * dt
    squared = ax * ax + ay * ay + az * az
    if not np.isfinite(squared):

        raise ValueError("angular_velocity_body must be finite")
    angle = float(np.sqrt(squared))
    if angle < 1.0e-10:

        cw, scale = 1.0 - angle * angle / 8.0, 0.5
    else:
        half = 0.5 * angle
        cw, scale = float(np.cos(half)), float(np.sin(half)) / angle
    dx, dy, dz = ax * scale, ay * scale, az * scale

    result = np.asarray(
        (
            w0 * cw - x0 * dx - y0 * dy - z0 * dz,
            w0 * dx + x0 * cw + y0 * dz - z0 * dy,
            w0 * dy - x0 * dz + y0 * cw + z0 * dx,
            w0 * dz + x0 * dy - y0 * dx + z0 * cw,
        ),
        dtype=np.float64,
    )
    result /= float(np.sqrt(result @ result))

    if result[0] * w0 + result[1] * x0 + result[2] * y0 + result[3] * z0 < 0.0:
        result = -result
    return result

def rotation_y(angle: float) -> FloatArray:
    cosine, sine = np.cos(float(angle)), np.sin(float(angle))
    return np.asarray([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])

def box_inertia(mass: float, dimensions: Sequence[float] | FloatArray) -> FloatArray:
    """Principal inertia of a uniform box about its centre."""
    x, y, z = vector(dimensions, 3, "dimensions")
    return np.diag(
        [mass * (y * y + z * z) / 12.0,
         mass * (x * x + z * z) / 12.0,
         mass * (x * x + y * y) / 12.0]
    ).astype(np.float64)

def cylinder_inertia(mass: float, length: float, radius: float) -> FloatArray:
    """Principal inertia for a cylinder whose long axis is local z."""
    transverse = mass * (3.0 * radius * radius + length * length) / 12.0
    axial = 0.5 * mass * radius * radius
    return np.diag([transverse, transverse, axial]).astype(np.float64)

def vee(matrix: Sequence[Sequence[float]] | FloatArray) -> FloatArray:
    value = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    return np.asarray([value[2, 1], value[0, 2], value[1, 0]], dtype=np.float64)

def cross3(a: FloatArray, b: FloatArray) -> FloatArray:
    'Cross product of two length-3 float arrays.'
    return np.asarray(
        (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ),
        dtype=np.float64,
    )

def skew_fast(v: FloatArray) -> FloatArray:
    """Unchecked ``skew`` for inner-loop use."""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.asarray(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64
    )

def quaternion_to_matrix_fast(quaternion: FloatArray) -> FloatArray:
    """Unchecked, already-normalized variant of :func:`quaternion_to_matrix`."""
    w, x, y, z = float(quaternion[0]), float(quaternion[1]), float(quaternion[2]), float(quaternion[3])
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )

def smoothstep(value: FloatArray | float) -> FloatArray | float:
    """Hermite smoothstep on ``[0, 1]`` with zero endpoint derivatives."""
    clamped = clip(value, 0.0, 1.0)
    return clamped * clamped * (3.0 - 2.0 * clamped)
