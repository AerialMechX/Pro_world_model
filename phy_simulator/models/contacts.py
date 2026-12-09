'Ground-plane contact for the vehicle and for the free payload.'

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config.system import SystemParameters
from ..math3d import FloatArray, cross3, quaternion_to_matrix_fast, skew

__all__ = [
    "VehicleGroundContact",
    "EndEffectorGroundContact",
    "PayloadGroundContact",
    "ContactReport",
    "compliant_surface_force",
    "payload_support_lever",
    "payload_surface_wrench",
    "surface_penetration",
]

_UP = np.asarray([0.0, 0.0, 1.0])

@dataclass(frozen=True)
class ContactReport:
    """Summary of one contact evaluation."""

    active: bool
    penetration: float
    normal_force: float

class VehicleGroundContact:
    """Compliant contact between the airframe landing points and the ground."""

    def __init__(self, parameters: SystemParameters) -> None:
        self.parameters = parameters

    def generalized_force(
        self,
        *,
        position_world: FloatArray,
        rotation: FloatArray,
        linear_velocity_world: FloatArray,
        angular_velocity_body: FloatArray,
    ) -> tuple[FloatArray, ContactReport]:
        """Return the 8-vector generalized contact force and a report."""
        generalized = np.zeros(8, dtype=np.float64)
        ground = self.parameters.ground
        if not (ground.enabled and ground.vehicle_contact_enabled):
            return generalized, ContactReport(False, 0.0, 0.0)

        points = self.parameters.airframe.landing_contact_points
        deepest = 0.0
        total_normal = 0.0
        for point in points:
            offset_world = rotation @ point
            height = float(position_world[2] + offset_world[2]) - ground.surface_height(position_world + offset_world)
            if height >= 0.0:
                continue
            penetration = -height
            velocity = linear_velocity_world + rotation @ cross3(angular_velocity_body, point)
            normal_force = (
                ground.normal_stiffness * penetration - ground.normal_damping * float(velocity[2])
            )
            if normal_force <= 0.0:
                continue
            deepest = max(deepest, penetration)
            total_normal += normal_force

            force_world = _UP * normal_force
            tangential = velocity - _UP * float(velocity[2])
            speed = float(np.linalg.norm(tangential))
            if ground.friction_coefficient > 0.0 and speed > 0.0:

                scale = ground.friction_coefficient * normal_force / (
                    speed + ground.friction_smoothing_velocity
                )
                force_world = force_world - scale * tangential

            generalized[:3] += force_world
            generalized[3:6] += cross3(point, rotation.T @ force_world)
        return generalized, ContactReport(deepest > 0.0, deepest, total_normal)

class EndEffectorGroundContact:
    'Compliant contact between the gripper body and the ground.'

    def __init__(self, parameters: SystemParameters) -> None:
        self.parameters = parameters

    def _height(self, position_world: FloatArray) -> float:
        return (
            float(position_world[2]) - self.parameters.ground.surface_height(position_world)
            - float(self.parameters.gripper.contact_radius)
        )

    def touching(self, position_world: FloatArray) -> bool:
        """Whether :meth:`generalized_force` can act; needs the position only."""
        ground = self.parameters.ground
        return bool(ground.enabled and ground.gripper_contact_enabled and self._height(position_world) < 0.0)

    def generalized_force(
        self,
        *,
        position_world: FloatArray,
        linear_velocity_world: FloatArray,
        linear_jacobian: FloatArray,
    ) -> tuple[FloatArray, ContactReport]:
        generalized = np.zeros(8, dtype=np.float64)
        ground = self.parameters.ground
        if not (ground.enabled and ground.gripper_contact_enabled):
            return generalized, ContactReport(False, 0.0, 0.0)
        height = self._height(position_world)
        if height >= 0.0:
            return generalized, ContactReport(False, 0.0, 0.0)
        penetration = -height
        normal_force = (
            ground.normal_stiffness * penetration
            - ground.normal_damping * float(linear_velocity_world[2])
        )
        if normal_force <= 0.0:
            return generalized, ContactReport(False, penetration, 0.0)

        force_world = _UP * normal_force
        tangential = linear_velocity_world - _UP * float(linear_velocity_world[2])
        speed = float(np.linalg.norm(tangential))
        if ground.friction_coefficient > 0.0 and speed > 0.0:
            scale = ground.friction_coefficient * normal_force / (
                speed + ground.friction_smoothing_velocity
            )
            force_world = force_world - scale * tangential
        generalized += linear_jacobian.T @ force_world
        return generalized, ContactReport(True, penetration, normal_force)

class PayloadGroundContact:
    """Impulse/projection contact for a payload that is not held."""

    def __init__(self, parameters: SystemParameters) -> None:
        self.parameters = parameters

    def resolve(
        self,
        *,
        position_world: FloatArray,
        quaternion_wxyz: FloatArray,
        linear_velocity_world: FloatArray,
        angular_velocity_world: FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray, bool]:
        'Project the payload out of the ground and apply contact impulses.'
        payload = self.parameters.payload
        ground = self.parameters.ground
        position = np.array(position_world, dtype=np.float64, copy=True)
        linear = np.array(linear_velocity_world, dtype=np.float64, copy=True)
        angular = np.array(angular_velocity_world, dtype=np.float64, copy=True)
        if not ground.enabled:
            return position, linear, angular, False

        rotation = quaternion_to_matrix_fast(quaternion_wxyz)
        support = payload.support_point(rotation.T @ -_UP)
        lever = rotation @ support
        floor = ground.surface_height(position + lever)
        if position[2] + lever[2] > floor + 1e-9:
            return position, linear, angular, False
        position[2] += max(0.0, floor - position[2] - lever[2])

        if np.linalg.norm(lever[:2]) < 1e-12 and np.linalg.norm(angular) < 1e-12 and np.linalg.norm(linear[:2]) < 1e-12:
            outgoing = -payload.restitution * min(0.0, linear[2])
            linear[2] = 0.0 if outgoing < payload.resting_speed_threshold else outgoing
            return position, linear, angular, True

        if payload.shape == "cylinder":
            angles = np.arange(8) * (np.pi / 4)
            rim = np.c_[np.cos(angles), np.sin(angles)] * payload.dimensions[0] / 2
            candidates = [np.r_[xy, z] for z in (-payload.half_height, payload.half_height) for xy in rim]
        else:
            candidates = [payload.dimensions / 2 * [x, y, z]
                          for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        candidates.append(support)
        contacts = []
        inverse_inertia = rotation @ np.linalg.inv(payload.inertia) @ rotation.T
        for local in candidates:
            r = rotation @ local
            point = position + r
            if point[2] > ground.surface_height(point) + 1e-7:
                continue
            response = np.eye(3) / payload.mass - skew(r) @ inverse_inertia @ skew(r)
            incoming = float((linear + cross3(angular, r))[2])
            target = -payload.restitution * min(0.0, incoming)
            if target < payload.resting_speed_threshold:
                target = 0.0
            contacts.append([r, response, target, np.zeros(3)])

        for _ in range(8):
            for contact in contacts:
                r, response, target, impulse = contact
                velocity = linear + cross3(angular, r)
                old = impulse.copy()
                impulse[2] = max(0.0, impulse[2] + (target - velocity[2]) / response[2, 2])
                delta = _UP * (impulse[2] - old[2])
                linear += delta / payload.mass
                angular += inverse_inertia @ cross3(r, delta)
                velocity = linear + cross3(angular, r)
                tangent = impulse[:2] - np.linalg.solve(response[:2, :2], velocity[:2])
                cap = payload.ground_friction * impulse[2]
                tangent *= min(1.0, cap / max(float(np.linalg.norm(tangent)), 1e-15))
                delta = np.r_[tangent - old[:2], 0.0]
                impulse[:2] = tangent
                linear += delta / payload.mass
                angular += inverse_inertia @ cross3(r, delta)
        return position, linear, angular, True

def surface_penetration(parameters: SystemParameters, point: FloatArray, radius: float = 0.0) -> float:
    """Depth of a sphere/point below the ground or tabletop; positive means contact."""
    return parameters.ground.surface_height(point) + radius - float(point[2])

def compliant_surface_force(parameters: SystemParameters, point: FloatArray,
                            velocity: FloatArray, radius: float = 0.0) -> FloatArray:
    """Force on a sphere/point from the ground or finite horizontal tabletop."""
    ground = parameters.ground
    penetration = surface_penetration(parameters, point, radius)
    if not ground.enabled or penetration <= 0.0:
        return np.zeros(3)
    normal = max(0.0, ground.normal_stiffness * penetration - ground.normal_damping * velocity[2])
    tangent = np.r_[velocity[:2], 0.0]
    return _UP * normal - (ground.friction_coefficient * normal /
                           (np.linalg.norm(tangent) + ground.friction_smoothing_velocity)) * tangent

def payload_support_lever(parameters: SystemParameters, rotation: FloatArray) -> FloatArray:
    """World vector from a held object's centre to its lowest point."""
    return rotation @ parameters.payload.support_point(rotation.T @ -_UP)

def payload_surface_wrench(parameters: SystemParameters, position: FloatArray,
                           rotation: FloatArray, linear: FloatArray,
                           angular: FloatArray, lever: FloatArray | None = None) -> tuple[FloatArray, FloatArray]:
    """Contact wrench about the centre of a held object."""
    if lever is None:
        lever = payload_support_lever(parameters, rotation)
    force = compliant_surface_force(parameters, position + lever, linear + cross3(angular, lever))
    return force, cross3(lever, force)
