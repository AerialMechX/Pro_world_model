'Body-frame kinematics of the configured two-joint serial arm.'

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config.hardware import ArmParameters
from ..math3d import FloatArray, cross3, quaternion_to_matrix

__all__ = ["ArmKinematics", "FrameKinematics", "PointKinematics", "axis_angle_matrix"]

_ROTATION_CACHE: dict[bytes, FloatArray] = {}

def _configured_rotation(quaternion: FloatArray) -> FloatArray:
    '``quaternion_to_matrix`` of a configured mount orientation, memoized by value.'
    key = np.asarray(quaternion, dtype=np.float64).tobytes()
    rotation = _ROTATION_CACHE.get(key)
    if rotation is None:
        rotation = quaternion_to_matrix(quaternion)
        rotation.setflags(write=False)
        if len(_ROTATION_CACHE) < 4096:
            _ROTATION_CACHE[key] = rotation
    return rotation

def axis_angle_matrix(axis: FloatArray, angle: float) -> FloatArray:
    """Rotation by ``angle`` about the unit vector ``axis`` (Rodrigues)."""
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    c, s = np.cos(angle), np.sin(angle)
    k = 1.0 - c
    return np.asarray(
        [
            [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
            [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
            [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
        ],
        dtype=np.float64,
    )

@dataclass(frozen=True)
class PointKinematics:
    """A point fixed in a link: position, Jacobian, velocity, and ``Jdot qd``."""

    position: FloatArray
    jacobian: FloatArray
    velocity: FloatArray
    bias: FloatArray

@dataclass(frozen=True)
class FrameKinematics:
    """A frame fixed in a link: body-to-frame rotation and angular terms."""

    rotation: FloatArray
    angular_jacobian: FloatArray
    angular_bias: FloatArray

class ArmKinematics:
    """Kinematics of the arm at one joint position and velocity."""

    def __init__(
        self, arm: ArmParameters, joint_position: FloatArray, joint_velocity: FloatArray
    ) -> None:
        first, second = arm.joints
        q = np.asarray(joint_position, dtype=np.float64)
        qd = np.asarray(joint_velocity, dtype=np.float64)

        parent_1 = _configured_rotation(first.parent_orientation)
        parent_2 = _configured_rotation(second.parent_orientation)
        rotation_1 = parent_1 @ axis_angle_matrix(first.axis, float(q[0]) + float(first.zero_offset))
        axis_1 = parent_1 @ first.axis
        origin_1 = np.asarray(first.parent_position, dtype=np.float64)

        rotation_2 = rotation_1 @ parent_2 @ axis_angle_matrix(
            second.axis, float(q[1]) + float(second.zero_offset)
        )
        axis_2 = rotation_1 @ (parent_2 @ second.axis)
        origin_2 = origin_1 + rotation_1 @ second.parent_position

        rate_1 = axis_1 * float(qd[0])
        self.joint_velocity = qd
        self.rotations = (rotation_1, rotation_2)
        self.origins = (origin_1, origin_2)
        self.axes = (axis_1, axis_2)
        self.axis_rates = (np.zeros(3), cross3(rate_1, axis_2))
        self.origin_rates = (np.zeros(3), cross3(rate_1, origin_2 - origin_1))
        self.end_effector_position = np.asarray(arm.end_effector_position, dtype=np.float64)
        self.end_effector_rotation = _configured_rotation(arm.end_effector_orientation)

    def point_position(self, link: int, local: FloatArray) -> FloatArray:
        """Body-frame position of ``local`` on ``link``; the same value :meth:`point` returns."""
        return self.origins[link] + self.rotations[link] @ np.asarray(local, dtype=np.float64)

    def point(self, link: int, local: FloatArray) -> PointKinematics:
        """Kinematics of the point ``local`` (link-frame coordinates) on ``link``."""
        position = self.point_position(link, local)
        jacobian = np.zeros((3, 2), dtype=np.float64)
        for joint in range(link + 1):
            jacobian[:, joint] = cross3(self.axes[joint], position - self.origins[joint])
        velocity = jacobian @ self.joint_velocity
        bias = np.zeros(3, dtype=np.float64)
        for joint in range(link + 1):
            bias += (
                cross3(self.axis_rates[joint], position - self.origins[joint])
                + cross3(self.axes[joint], velocity - self.origin_rates[joint])
            ) * float(self.joint_velocity[joint])
        return PointKinematics(position, jacobian, velocity, bias)

    def frame(self, link: int, relative_rotation: FloatArray | None = None) -> FrameKinematics:
        """A frame fixed in ``link``, optionally rotated within it."""
        rotation = self.rotations[link]
        if relative_rotation is not None:
            rotation = rotation @ relative_rotation
        angular_jacobian = np.zeros((3, 2), dtype=np.float64)
        angular_bias = np.zeros(3, dtype=np.float64)
        for joint in range(link + 1):
            angular_jacobian[:, joint] = self.axes[joint]
            angular_bias += self.axis_rates[joint] * float(self.joint_velocity[joint])
        return FrameKinematics(rotation, angular_jacobian, angular_bias)

    def end_effector_point(self, offset: FloatArray | None = None) -> PointKinematics:
        """A point given in end-effector coordinates (the grasp centre by default)."""
        local = self.end_effector_position
        if offset is not None:
            local = local + self.end_effector_rotation @ np.asarray(offset, dtype=np.float64)
        return self.point(1, local)

    def end_effector_frame(self, relative_rotation: FloatArray | None = None) -> FrameKinematics:
        rotation = self.end_effector_rotation
        if relative_rotation is not None:
            rotation = rotation @ relative_rotation
        return self.frame(1, rotation)
