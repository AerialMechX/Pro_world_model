from __future__ import annotations
import numpy as np

GRAVITY = 9.81

ATTITUDE_FREQUENCY = 8.0

POSITION_FREQUENCY = 0.2 * ATTITUDE_FREQUENCY * np.array([1.0, 1.0, 1.35])

POSITION_GAIN, VELOCITY_GAIN = POSITION_FREQUENCY ** 2, 2.0 * POSITION_FREQUENCY

INTEGRAL_GAIN = 0.15 * POSITION_FREQUENCY ** 3

ATTITUDE_TO_RATE = np.array([ATTITUDE_FREQUENCY / 1.7, ATTITUDE_FREQUENCY / 1.7, 0.25 * ATTITUDE_FREQUENCY / 2.0])

def _split(inputs: np.ndarray) -> tuple[np.ndarray, ...]:
    raw = np.asarray(inputs, dtype=np.float64)
    return (raw[..., 0:3], raw[..., 3:6], raw[..., 6:10], raw[..., 10:13], raw[..., 13:16], raw[..., 16:19],
            raw[..., 19], raw[..., 20], raw[..., 21:24])

def _rotation(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(quaternion, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)

def teacher_commands(inputs: np.ndarray, mass: np.ndarray) -> np.ndarray:
    "(n, 24) policy inputs and (n,) masses -> (n, 4) the data-generation controller's targets."
    position, velocity, quaternion, reference_position, reference_velocity, reference_acceleration, \
        reference_yaw, reference_yaw_rate, integral = _split(inputs)
    rotation = _rotation(quaternion)
    acceleration = (reference_acceleration - POSITION_GAIN * (position - reference_position)
                    - VELOCITY_GAIN * (velocity - reference_velocity) - INTEGRAL_GAIN * integral)
    force = np.asarray(mass, dtype=np.float64)[:, None] * (acceleration + np.array([0.0, 0.0, GRAVITY]))
    body_z = force / np.maximum(np.linalg.norm(force, axis=-1, keepdims=True), 1e-9)
    heading = np.stack([np.cos(reference_yaw), np.sin(reference_yaw), np.zeros_like(reference_yaw)], -1)
    body_y = np.cross(body_z, heading)
    body_y /= np.maximum(np.linalg.norm(body_y, axis=-1, keepdims=True), 1e-9)
    desired = np.stack([np.cross(body_y, body_z), body_y, body_z], -1)
    transpose = lambda matrix: np.swapaxes(matrix, -1, -2)
    error = 0.5 * (transpose(desired) @ rotation - transpose(rotation) @ desired)
    attitude_error = np.stack([error[:, 2, 1], error[:, 0, 2], error[:, 1, 0]], -1)
    yaw_rate = np.stack([np.zeros_like(reference_yaw_rate), np.zeros_like(reference_yaw_rate), reference_yaw_rate], -1)
    desired_rate = (transpose(rotation) @ desired @ yaw_rate[..., None])[..., 0]
    collective = np.maximum(0.0, np.einsum("ni,ni->n", force, rotation[:, :, 2]))
    return np.column_stack((desired_rate - ATTITUDE_TO_RATE * attitude_error, collective))

