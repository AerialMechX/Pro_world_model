'Coupled floating-base multibody dynamics of the aerial manipulator.'

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contacts import compliant_surface_force, payload_support_lever, payload_surface_wrench, surface_penetration
from ..config.system import SystemParameters
from ..math3d import (
    FloatArray,
    cross3,
    matrix_to_quaternion,
    quaternion_to_matrix_fast,
    skew_fast,
)
from ..state import AerialManipulatorState
from .contacts import ContactReport, EndEffectorGroundContact, VehicleGroundContact
from .kinematics import ArmKinematics
from .propulsion import ElectricalState, PropulsionModel, RotorWrench
from .servo import ServoModel, ServoOutput

__all__ = [
    "AttachmentImpulseResult",
    "CoupledDynamics",
    "DynamicsResult",
    "EndEffectorKinematics",
    "RigidBody",
]

_ZERO_JACOBIAN = np.zeros((3, 2))
_ZERO3 = np.zeros(3)

@dataclass(frozen=True)
class RigidBody:
    """One body expressed against the shared generalized coordinates."""

    name: str
    mass: float
    com_body: FloatArray
    com_jacobian: FloatArray
    com_velocity: FloatArray
    com_bias: FloatArray
    rotation: FloatArray
    angular_jacobian: FloatArray
    angular_bias: FloatArray
    inertia_body: FloatArray
    drag_coefficient: float = 0.0

@dataclass(frozen=True)
class EndEffectorKinematics:
    position_world: FloatArray
    quaternion_wxyz: FloatArray
    linear_velocity_world: FloatArray
    angular_velocity_world: FloatArray
    linear_jacobian: FloatArray
    angular_jacobian: FloatArray

@dataclass(frozen=True)
class DynamicsResult:
    generalized_acceleration: FloatArray
    rotor_acceleration: FloatArray
    mass_matrix: FloatArray
    bias: FloatArray
    generalized_force: FloatArray
    rotor: RotorWrench
    electrical: ElectricalState
    servo: ServoOutput | None
    force_world: FloatArray
    torque_body: FloatArray
    condition_number: float
    vehicle_contact: ContactReport
    gripper_contact: ContactReport

@dataclass(frozen=True)
class AttachmentImpulseResult:
    kinetic_energy_before: float
    kinetic_energy_after: float
    constraint_speed_before: float
    constraint_speed_after: float
    impulse: FloatArray

class CoupledDynamics:
    """Assemble and solve the coupled equations of motion."""

    def __init__(self, parameters: SystemParameters) -> None:
        parameters.validate()
        self.parameters = parameters
        self.propulsion = PropulsionModel(parameters)
        self.servos = ServoModel(parameters.arm)
        self.vehicle_contact = VehicleGroundContact(parameters)
        self.gripper_contact = EndEffectorGroundContact(parameters)

    @staticmethod
    def generalized_velocity(state: AerialManipulatorState) -> FloatArray:
        return np.concatenate(
            (state.linear_velocity_world, state.angular_velocity_body, state.joint_velocity)
        ).astype(np.float64)

    def kinematics(self, state: AerialManipulatorState) -> ArmKinematics:
        joint_velocity = state.joint_velocity if self.parameters.arm.enabled else np.zeros(2)
        return ArmKinematics(self.parameters.arm, state.joint_position, joint_velocity)

    def bodies(
        self,
        state: AerialManipulatorState,
        kinematics: ArmKinematics | None = None,
        *,
        include_attached_payload: bool | None = None,
    ) -> tuple[RigidBody, ...]:
        parameters = self.parameters
        airframe = parameters.airframe
        result = [
            RigidBody(
                "airframe", float(airframe.mass), np.asarray(airframe.center_of_mass),
                _ZERO_JACOBIAN, _ZERO3, _ZERO3, np.eye(3), _ZERO_JACOBIAN, _ZERO3,
                np.asarray(airframe.inertia), 0.0,
            )
        ]
        if not parameters.arm.enabled:
            return tuple(result)
        kinematics = kinematics or self.kinematics(state)
        for index, link in enumerate(parameters.arm.links):
            point = kinematics.point(index, link.center_of_mass)
            frame = kinematics.frame(index)
            result.append(RigidBody(
                link.name, float(link.mass), point.position, point.jacobian, point.velocity,
                point.bias, frame.rotation, frame.angular_jacobian, frame.angular_bias,
                frame.rotation @ link.inertia @ frame.rotation.T, float(link.drag_coefficient),
            ))
        gripper = parameters.gripper
        point = kinematics.end_effector_point(gripper.center_of_mass)
        frame = kinematics.end_effector_frame()
        result.append(RigidBody(
            "gripper", float(gripper.mass), point.position, point.jacobian, point.velocity,
            point.bias, frame.rotation, frame.angular_jacobian, frame.angular_bias,
            frame.rotation @ gripper.inertia @ frame.rotation.T, float(gripper.drag_coefficient),
        ))
        include = (
            state.payload_present and state.payload_attached and parameters.payload.enabled
            if include_attached_payload is None
            else bool(include_attached_payload)
        )
        if include:
            payload = parameters.payload
            grasp_rotation = quaternion_to_matrix_fast(state.grasp_quaternion_ee)
            point = kinematics.end_effector_point(state.grasp_offset_ee)
            frame = kinematics.end_effector_frame(grasp_rotation)
            result.append(RigidBody(
                "payload", float(payload.mass), point.position, point.jacobian, point.velocity,
                point.bias, frame.rotation, frame.angular_jacobian, frame.angular_bias,
                frame.rotation @ payload.inertia @ frame.rotation.T, float(payload.linear_drag),
            ))
        return tuple(result)

    def _assemble(
        self,
        state: AerialManipulatorState,
        rotation: FloatArray,
        bodies: tuple[RigidBody, ...],
        air_velocity_world: FloatArray | None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """``(mass_matrix, bias, gravity, distributed_drag)`` in one pass."""
        omega = state.angular_velocity_body
        gravity_magnitude = float(self.parameters.simulation.gravity)
        gravity_world = np.asarray([0.0, 0.0, -gravity_magnitude])
        gravity_body = rotation[2, :] * (-gravity_magnitude)
        mass_matrix = np.zeros((8, 8))
        bias = np.zeros(8)
        gravity = np.zeros(8)
        drag = np.zeros(8)
        air_body = (
            rotation.T @ (state.linear_velocity_world - air_velocity_world)
            if air_velocity_world is not None
            else None
        )
        total_mass = 0.0
        for body in bodies:
            mass = body.mass
            total_mass += mass
            s = body.com_body
            js = body.com_jacobian
            skew_s = skew_fast(s)
            angular = body.angular_jacobian
            inertia = body.inertia_body

            mass_matrix[0:3, 3:6] -= mass * (rotation @ skew_s)
            mass_matrix[0:3, 6:8] += mass * (rotation @ js)
            mass_matrix[3:6, 3:6] += -mass * (skew_s @ skew_s) + inertia
            mass_matrix[3:6, 6:8] += mass * (skew_s @ js) + inertia @ angular
            mass_matrix[6:8, 6:8] += mass * (js.T @ js) + angular.T @ inertia @ angular

            acceleration_bias = (
                cross3(omega, cross3(omega, s)) + 2.0 * cross3(omega, body.com_velocity) + body.com_bias
            )
            relative_angular = angular @ state.joint_velocity
            omega_body = omega + relative_angular
            torque_bias = inertia @ (cross3(omega, relative_angular) + body.angular_bias) + cross3(
                omega_body, inertia @ omega_body
            )
            force_bias = mass * acceleration_bias
            bias[0:3] += rotation @ force_bias
            bias[3:6] += skew_s @ force_bias + torque_bias
            bias[6:8] += js.T @ force_bias + angular.T @ torque_bias

            gravity[0:3] += mass * gravity_world
            gravity[3:6] += mass * (skew_s @ gravity_body)
            gravity[6:8] += mass * (js.T @ gravity_body)

            if air_body is not None and body.drag_coefficient > 0.0:
                force_body = -body.drag_coefficient * (air_body + cross3(omega, s) + body.com_velocity)
                drag[0:3] += rotation @ force_body
                drag[3:6] += skew_s @ force_body
                drag[6:8] += js.T @ force_body

        mass_matrix[0:3, 0:3] = total_mass * np.eye(3)
        mass_matrix[3:6, 0:3] = mass_matrix[0:3, 3:6].T
        mass_matrix[6:8, 0:3] = mass_matrix[0:3, 6:8].T
        mass_matrix[6:8, 3:6] = mass_matrix[3:6, 6:8].T
        if self.parameters.arm.enabled:
            mass_matrix[6:8, 6:8] += np.diag(self.servos.reflected_inertia)
        else:
            mass_matrix[6:8, :] = 0.0
            mass_matrix[:, 6:8] = 0.0
            mass_matrix[6:8, 6:8] = np.eye(2)
            bias[6:8] = gravity[6:8] = drag[6:8] = 0.0
        return 0.5 * (mass_matrix + mass_matrix.T), bias, gravity, drag

    def mass_matrix(self, state: AerialManipulatorState) -> FloatArray:
        rotation = quaternion_to_matrix_fast(state.quaternion_wxyz)
        return self._assemble(state, rotation, self.bodies(state), None)[0]

    def control_terms(self, state: AerialManipulatorState) -> tuple[FloatArray, FloatArray]:
        """Mass matrix and generalized gravity from one assembly pass."""
        rotation = quaternion_to_matrix_fast(state.quaternion_wxyz)
        mass_matrix, _, gravity, _ = self._assemble(state, rotation, self.bodies(state), None)
        return mass_matrix, gravity

    def rotor_heights(self, state: AerialManipulatorState, rotation: FloatArray) -> FloatArray:
        offsets = np.asarray(self.parameters.propulsion.rotor_positions) @ rotation.T
        return float(state.position_world[2]) + offsets[:, 2]

    def evaluate(
        self,
        state: AerialManipulatorState,
        duty: FloatArray,
        *,
        check_condition: bool = True,
    ) -> DynamicsResult:
        parameters = self.parameters
        rotation = quaternion_to_matrix_fast(state.quaternion_wxyz)
        kinematics = self.kinematics(state)
        bodies = self.bodies(state, kinematics)
        disturbance = parameters.disturbance
        air_world = disturbance.wind_velocity_world + state.gust_velocity_world
        mass_matrix, bias, gravity, drag = self._assemble(state, rotation, bodies, air_world)

        speed = np.maximum(state.rotor_speed, 0.0)
        electrical = self.propulsion.electrical(duty, speed)
        rotor_acceleration = self.propulsion.rotor_acceleration(electrical, speed)
        air_body = rotation.T @ (state.linear_velocity_world - air_world)
        rotor = self.propulsion.wrench(
            rotor_speed=speed,
            shaft_torque=electrical.shaft_torque,
            angular_velocity_body=state.angular_velocity_body,
            air_velocity_body=air_body,
            rotor_heights=self.rotor_heights(state, rotation),
        )
        airframe = parameters.airframe
        drag_force = -(airframe.linear_drag * air_body + airframe.quadratic_drag * np.abs(air_body) * air_body)
        drag_torque = -airframe.angular_drag * state.angular_velocity_body
        force_world = rotation @ (rotor.force_body + drag_force) + disturbance.constant_force_world
        torque_body = rotor.torque_body + drag_torque + disturbance.constant_torque_body

        generalized = gravity + drag
        generalized[0:3] += force_world
        generalized[3:6] += torque_body

        servo = None
        if parameters.arm.enabled:
            servo = self.servos.output(
                state.joint_position, state.joint_velocity, state.servo_goal,
                state.servo_reference, state.servo_integral,
            )
            generalized[6:8] += servo.joint_torque

        contact_force, vehicle_contact = self.vehicle_contact.generalized_force(
            position_world=state.position_world,
            rotation=rotation,
            linear_velocity_world=state.linear_velocity_world,
            angular_velocity_body=state.angular_velocity_body,
        )
        generalized += contact_force
        velocity = self.generalized_velocity(state)

        gripper_contact = ContactReport(False, 0.0, 0.0)
        if parameters.arm.enabled and parameters.ground.enabled and parameters.ground.gripper_contact_enabled:
            effector_world = state.position_world + rotation @ kinematics.point_position(
                1, kinematics.end_effector_position)
            if self.gripper_contact.touching(effector_world):
                point = kinematics.end_effector_point()
                jv = self._linear_world_jacobian(rotation, point.position, point.jacobian)
                gripper_force, gripper_contact = self.gripper_contact.generalized_force(
                    position_world=effector_world,
                    linear_velocity_world=jv @ velocity,
                    linear_jacobian=jv,
                )
                generalized += gripper_force

        if parameters.ground.enabled and parameters.arm.enabled:

            radius = parameters.arm.contact_radius
            for link, end in ((0, parameters.arm.joints[1].parent_position),
                              (1, parameters.arm.end_effector_position)):
                for fraction in (0.0, 0.5, 1.0):
                    local = fraction * end
                    world = state.position_world + rotation @ kinematics.point_position(link, local)
                    if world[2] - radius >= parameters.ground.surface_height(world):
                        continue
                    point = kinematics.point(link, local)
                    jv = self._linear_world_jacobian(rotation, point.position, point.jacobian)
                    generalized += jv.T @ compliant_surface_force(parameters, world, jv @ velocity, radius)
            if state.payload_present and state.payload_attached:
                body = next(body for body in bodies if body.name == "payload")
                payload_rotation = rotation @ body.rotation
                com = state.position_world + rotation @ body.com_body
                lever = payload_support_lever(parameters, payload_rotation)
                if surface_penetration(parameters, com + lever) > 0.0:
                    jv, jw, _, com = self.body_quantities(state, body, rotation)
                    contact_f, contact_t = payload_surface_wrench(
                        parameters, com, payload_rotation, jv @ velocity, jw @ velocity, lever)
                    generalized += jv.T @ contact_f + jw.T @ contact_t

        solve_matrix = mass_matrix + float(parameters.simulation.mass_matrix_regularization) * np.eye(8)
        condition = 0.0
        if check_condition:
            condition = float(np.linalg.cond(solve_matrix))
            if not np.isfinite(condition) or condition > float(parameters.simulation.condition_number_limit):
                raise FloatingPointError(f"ill-conditioned coupled mass matrix ({condition:.3e})")
        acceleration = np.linalg.solve(solve_matrix, generalized - bias)
        if not parameters.arm.enabled:
            acceleration[6:8] = 0.0
        return DynamicsResult(
            acceleration, rotor_acceleration, mass_matrix, bias, generalized, rotor,
            electrical, servo, force_world, torque_body, condition, vehicle_contact,
            gripper_contact,
        )

    @staticmethod
    def _linear_world_jacobian(rotation: FloatArray, s: FloatArray, js: FloatArray) -> FloatArray:
        return np.column_stack((np.eye(3), -rotation @ skew_fast(s), rotation @ js))

    def _world_jacobians(
        self, rotation: FloatArray, s: FloatArray, js: FloatArray, angular: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        jv = self._linear_world_jacobian(rotation, s, js)
        jw = np.column_stack((np.zeros((3, 3)), rotation, rotation @ angular))
        return jv, jw

    def end_effector(
        self,
        state: AerialManipulatorState,
        kinematics: ArmKinematics | None = None,
        rotation: FloatArray | None = None,
    ) -> EndEffectorKinematics:
        kinematics = kinematics or self.kinematics(state)
        rotation = quaternion_to_matrix_fast(state.quaternion_wxyz) if rotation is None else rotation
        point = kinematics.end_effector_point()
        frame = kinematics.end_effector_frame()
        jv, jw = self._world_jacobians(rotation, point.position, point.jacobian, frame.angular_jacobian)
        velocity = self.generalized_velocity(state)
        return EndEffectorKinematics(
            state.position_world + rotation @ point.position,
            matrix_to_quaternion(rotation @ frame.rotation),
            jv @ velocity, jw @ velocity, jv, jw,
        )

    def grasp_point(self, state: AerialManipulatorState) -> tuple[FloatArray, FloatArray, FloatArray]:
        """World position and Jacobians of the held payload's centre of mass."""
        rotation = quaternion_to_matrix_fast(state.quaternion_wxyz)
        kinematics = self.kinematics(state)
        point = kinematics.end_effector_point(state.grasp_offset_ee)
        frame = kinematics.end_effector_frame()
        jv, jw = self._world_jacobians(rotation, point.position, point.jacobian, frame.angular_jacobian)
        return state.position_world + rotation @ point.position, jv, jw

    def system_center_of_mass(self, state: AerialManipulatorState) -> FloatArray:
        """World position of the centre of mass of every attached body."""
        rotation = quaternion_to_matrix_fast(state.quaternion_wxyz)
        bodies = self.bodies(state)
        total = sum(body.mass for body in bodies)
        body_frame = sum(body.mass * body.com_body for body in bodies) / total
        return state.position_world + rotation @ body_frame

    def body_quantities(
        self, state: AerialManipulatorState, body: RigidBody, rotation: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """``(Jv, Jw, inertia_world, com_world)`` for one body."""
        jv, jw = self._world_jacobians(rotation, body.com_body, body.com_jacobian, body.angular_jacobian)
        return jv, jw, rotation @ body.inertia_body @ rotation.T, state.position_world + rotation @ body.com_body

    def free_payload_acceleration(self, state: AerialManipulatorState) -> tuple[FloatArray, FloatArray]:
        payload = self.parameters.payload
        gravity = np.asarray([0.0, 0.0, -float(self.parameters.simulation.gravity)])
        relative = state.payload_linear_velocity_world - (
            self.parameters.disturbance.wind_velocity_world + state.gust_velocity_world
        )
        linear = gravity - float(payload.linear_drag) * relative / float(payload.mass)
        rotation = quaternion_to_matrix_fast(state.payload_quaternion_wxyz)
        inertia = rotation @ payload.inertia @ rotation.T
        omega = state.payload_angular_velocity_world
        angular = np.linalg.solve(
            inertia, -float(payload.angular_drag) * omega - cross3(omega, inertia @ omega)
        )
        return linear, angular

    def attached_payload_acceleration(
        self, state: AerialManipulatorState, generalized_acceleration: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        rotation = quaternion_to_matrix_fast(state.quaternion_wxyz)
        body = next(b for b in self.bodies(state) if b.name == "payload")
        jv, jw, _, _ = self.body_quantities(state, body, rotation)
        omega = state.angular_velocity_body
        linear_bias = rotation @ (
            cross3(omega, cross3(omega, body.com_body)) + 2.0 * cross3(omega, body.com_velocity) + body.com_bias
        )
        angular_bias = rotation @ (cross3(omega, body.angular_jacobian @ state.joint_velocity) + body.angular_bias)
        acceleration = np.asarray(generalized_acceleration, dtype=np.float64)
        return jv @ acceleration + linear_bias, jw @ acceleration + angular_bias

    def total_momentum(self, state: AerialManipulatorState) -> tuple[FloatArray, FloatArray]:
        'Linear and angular momentum about the world origin.'
        rotation = quaternion_to_matrix_fast(state.quaternion_wxyz)
        velocity = self.generalized_velocity(state)
        linear_total = np.zeros(3)
        angular_total = np.zeros(3)
        for body in self.bodies(state):
            jv, jw, inertia, com = self.body_quantities(state, body, rotation)
            linear = body.mass * (jv @ velocity)
            linear_total += linear
            angular_total += cross3(com, linear) + inertia @ (jw @ velocity)
        if state.payload_present and not state.payload_attached and self.parameters.payload.enabled:
            payload = self.parameters.payload
            linear = float(payload.mass) * state.payload_linear_velocity_world
            payload_rotation = quaternion_to_matrix_fast(state.payload_quaternion_wxyz)
            linear_total += linear
            angular_total += cross3(state.payload_position_world, linear) + (
                payload_rotation @ payload.inertia @ payload_rotation.T
            ) @ state.payload_angular_velocity_world
        return linear_total, angular_total

    def kinetic_energy(self, state: AerialManipulatorState) -> float:
        velocity = self.generalized_velocity(state)
        energy = 0.5 * float(velocity @ self.mass_matrix(state) @ velocity)
        if state.payload_present and not state.payload_attached and self.parameters.payload.enabled:
            payload = self.parameters.payload
            rotation = quaternion_to_matrix_fast(state.payload_quaternion_wxyz)
            inertia = rotation @ payload.inertia @ rotation.T
            energy += 0.5 * float(payload.mass) * float(
                state.payload_linear_velocity_world @ state.payload_linear_velocity_world
            )
            energy += 0.5 * float(
                state.payload_angular_velocity_world @ inertia @ state.payload_angular_velocity_world
            )
        return energy

    def apply_attachment_impulse(self, state: AerialManipulatorState) -> AttachmentImpulseResult:
        """Perfectly inelastic 6-DoF grasp impulse at the grasp point, in place."""
        if not state.payload_present or state.payload_attached or not self.parameters.payload.enabled:
            raise ValueError("attachment impulse requires a present, detached payload")
        rotation = quaternion_to_matrix_fast(state.quaternion_wxyz)
        aerial = self._assemble(state, rotation, self.bodies(state, include_attached_payload=False), None)[0]
        _, jv, jw = self.grasp_point(state)
        payload = self.parameters.payload
        payload_rotation = quaternion_to_matrix_fast(state.payload_quaternion_wxyz)
        block = np.zeros((14, 14))
        block[:8, :8] = aerial
        block[8:11, 8:11] = float(payload.mass) * np.eye(3)
        block[11:14, 11:14] = payload_rotation @ payload.inertia @ payload_rotation.T
        before = np.concatenate(
            (self.generalized_velocity(state), state.payload_linear_velocity_world,
             state.payload_angular_velocity_world)
        )
        constraint = np.zeros((6, 14))
        constraint[:3, :8] = -jv
        constraint[3:6, :8] = -jw
        constraint[:3, 8:11] = np.eye(3)
        constraint[3:6, 11:14] = np.eye(3)
        inverse = np.linalg.solve(block, constraint.T)
        relative = constraint @ before
        impulse = -np.linalg.solve(constraint @ inverse + 1.0e-11 * np.eye(6), relative)
        after = before + inverse @ impulse
        state.linear_velocity_world = after[:3]
        state.angular_velocity_body = after[3:6]
        state.joint_velocity = after[6:8]
        state.payload_linear_velocity_world = after[8:11]
        state.payload_angular_velocity_world = after[11:14]
        return AttachmentImpulseResult(
            0.5 * float(before @ block @ before), 0.5 * float(after @ block @ after),
            float(np.linalg.norm(relative)), float(np.linalg.norm(constraint @ after)), impulse,
        )
