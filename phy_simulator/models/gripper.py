'Gripper: lumped finger actuator, grasp capture, and slip.'

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contacts import payload_surface_wrench
from ..config.system import SystemParameters
from ..math3d import (
    FloatArray,
    clip,
    cross3,
    normalize_quaternion,
    quaternion_conjugate,
    quaternion_multiply,
    quaternion_to_matrix_fast,
)
from ..state import AerialManipulatorState

__all__ = ["GraspGateReport", "GraspModel", "GraspTransform", "GripperActuator"]

class GripperActuator:
    """One opening coordinate driven toward open/closed set-points."""

    def __init__(self, parameters: SystemParameters) -> None:
        self.gripper = parameters.gripper

    def target(self, command: float, current_target: float) -> float:
        gripper = self.gripper
        if command > float(gripper.close_target_threshold):
            return float(gripper.minimum_opening)
        if command < float(gripper.open_target_threshold):
            return float(gripper.maximum_opening)
        return float(current_target)

    def step(self, opening: float, velocity: float, target: float, dt: float) -> tuple[float, float, float]:
        gripper = self.gripper
        frequency = 1.0 / float(gripper.time_constant)
        acceleration = frequency**2 * (target - opening) - 2.0 * float(gripper.damping_ratio) * frequency * velocity
        velocity += acceleration * dt
        opening += velocity * dt
        lower, upper = float(gripper.minimum_opening), float(gripper.maximum_opening)
        if opening <= lower:
            opening, velocity = lower, max(0.0, velocity)
        elif opening >= upper:
            opening, velocity = upper, min(0.0, velocity)
        return opening, velocity, float(acceleration)

@dataclass(frozen=True)
class GraspTransform:
    offset_ee: FloatArray
    quaternion_ee: FloatArray

@dataclass(frozen=True)
class GraspGateReport:
    satisfied: bool
    distance: float
    relative_speed: float
    orientation_error: float
    opening: float

class GraspModel:
    """Capture gating, grasp-pose capture, and holding-strength slip test."""

    def __init__(self, parameters: SystemParameters) -> None:
        self.parameters = parameters

    def gates(
        self,
        state: AerialManipulatorState,
        end_effector_position: FloatArray,
        end_effector_quaternion: FloatArray,
        end_effector_linear_velocity: FloatArray,
    ) -> GraspGateReport:
        gripper = self.parameters.gripper
        payload = self.parameters.payload
        rotation = quaternion_to_matrix_fast(state.payload_quaternion_wxyz)
        grasp_offset = rotation @ payload.grasp_position
        grasp_position = state.payload_position_world + grasp_offset
        distance = float(np.linalg.norm(grasp_position - end_effector_position))
        relative_speed = float(
            np.linalg.norm(state.payload_linear_velocity_world + cross3(state.payload_angular_velocity_world, grasp_offset) - end_effector_linear_velocity)
        )
        relative = quaternion_multiply(
            quaternion_conjugate(end_effector_quaternion), state.payload_quaternion_wxyz
        )
        orientation_error = 2.0 * float(np.arccos(clip(abs(relative[0]), 0.0, 1.0)))
        if payload.shape == "cylinder":
            jaw_axis = quaternion_to_matrix_fast(end_effector_quaternion)[:, 1]
            orientation_error = float(np.arcsin(clip(abs(jaw_axis @ rotation[:, 2]), 0.0, 1.0)))
        width = self.object_width(state, end_effector_quaternion)
        satisfied = bool(
            state.payload_present
            and not state.payload_attached
            and width <= float(gripper.maximum_opening)
            and state.gripper_opening <= max(width + 0.002, float(gripper.capture_opening))
            and distance <= float(gripper.capture_distance)
            and relative_speed <= float(gripper.capture_relative_speed)
            and orientation_error <= float(gripper.capture_orientation_tolerance)
        )
        return GraspGateReport(satisfied, distance, relative_speed, orientation_error,
                               float(state.gripper_opening))

    def object_width(self, state: AerialManipulatorState, effector_quaternion: FloatArray) -> float:
        rotation = quaternion_to_matrix_fast(state.payload_quaternion_wxyz)
        jaw = quaternion_to_matrix_fast(effector_quaternion)[:, 1]
        direction = rotation.T @ jaw
        return 2 * float(direction @ self.parameters.payload.support_point(direction))

    def capture_transform(
        self,
        state: AerialManipulatorState,
        end_effector_position: FloatArray,
        end_effector_quaternion: FloatArray,
    ) -> GraspTransform:
        rotation = quaternion_to_matrix_fast(normalize_quaternion(end_effector_quaternion))
        offset = rotation.T @ (state.payload_position_world - end_effector_position)
        relative = quaternion_multiply(
            quaternion_conjugate(end_effector_quaternion), state.payload_quaternion_wxyz
        )
        return GraspTransform(offset, normalize_quaternion(relative))

    def payload_pose(
        self,
        transform: GraspTransform,
        end_effector_position: FloatArray,
        end_effector_quaternion: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        quaternion = normalize_quaternion(end_effector_quaternion)
        position = end_effector_position + quaternion_to_matrix_fast(quaternion) @ transform.offset_ee
        orientation = normalize_quaternion(quaternion_multiply(quaternion, transform.quaternion_ee))
        return position, orientation

    def holding_wrench(
        self,
        state: AerialManipulatorState,
        payload_linear_acceleration: FloatArray,
        payload_angular_acceleration: FloatArray,
    ) -> tuple[float, float]:
        """Force and torque the fingers must supply to keep the payload rigid."""
        payload = self.parameters.payload
        gravity = np.asarray([0.0, 0.0, -float(self.parameters.simulation.gravity)])
        relative_air = (
            state.payload_linear_velocity_world
            - self.parameters.disturbance.wind_velocity_world
            - state.gust_velocity_world
        )
        force = (
            float(payload.mass) * (payload_linear_acceleration - gravity)
            + float(payload.linear_drag) * relative_air
        )
        rotation = quaternion_to_matrix_fast(state.payload_quaternion_wxyz)
        inertia = rotation @ payload.inertia @ rotation.T
        omega = state.payload_angular_velocity_world
        torque = (
            inertia @ payload_angular_acceleration
            + cross3(omega, inertia @ omega)
            + float(payload.angular_drag) * omega
        )
        end_effector_quaternion = quaternion_multiply(
            state.payload_quaternion_wxyz, quaternion_conjugate(state.grasp_quaternion_ee)
        )
        lever = quaternion_to_matrix_fast(normalize_quaternion(end_effector_quaternion)) @ state.grasp_offset_ee
        external_force, external_torque = payload_surface_wrench(
            self.parameters, state.payload_position_world, rotation,
            state.payload_linear_velocity_world, state.payload_angular_velocity_world)
        force -= external_force
        torque -= external_torque
        torque = torque + cross3(lever, force)
        return float(np.linalg.norm(force)), float(np.linalg.norm(torque))

    def slips(self, holding_force: float, holding_torque: float) -> bool:
        gripper = self.parameters.gripper
        if not gripper.slip_enabled:
            return False
        return bool(
            holding_force > float(gripper.maximum_holding_force)
            or holding_torque > float(gripper.maximum_holding_torque)
        )
