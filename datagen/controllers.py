'Tracking controller used only to generate data.'

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from phy_simulator.config import SystemParameters
from phy_simulator.math3d import FloatArray, quaternion_to_matrix, vector, vee
from phy_simulator.models import CoupledDynamics
from phy_simulator.state import Action, AerialManipulatorState

__all__ = ["ControlReference", "ControllerGains", "GeometricController"]

class ReferenceLike(Protocol):
    position: FloatArray
    velocity: FloatArray
    acceleration: FloatArray
    yaw: float
    yaw_rate: float
    joint_position: FloatArray
    joint_velocity: FloatArray
    joint_acceleration: FloatArray
    gripper: float

@dataclass(frozen=True)
class ControlReference:
    position: FloatArray
    velocity: FloatArray = field(default_factory=lambda: np.zeros(3))
    acceleration: FloatArray = field(default_factory=lambda: np.zeros(3))
    yaw: float = 0.0
    yaw_rate: float = 0.0
    joint_position: FloatArray = field(default_factory=lambda: np.zeros(2))
    joint_velocity: FloatArray = field(default_factory=lambda: np.zeros(2))
    joint_acceleration: FloatArray = field(default_factory=lambda: np.zeros(2))
    gripper: float = 0.0

    def __post_init__(self) -> None:
        for name, size in (("position", 3), ("velocity", 3), ("acceleration", 3),
                           ("joint_position", 2), ("joint_velocity", 2), ("joint_acceleration", 2)):
            object.__setattr__(self, name, vector(getattr(self, name), size, name))

@dataclass
class ControllerGains:
    """Loop bandwidths as fractions of ``1 / total_lag``."""

    attitude_bandwidth_ratio: float = 0.70
    maximum_attitude_bandwidth_radps: float = 8.0
    position_bandwidth_ratio: float = 0.20
    joint_bandwidth_ratio: float = 0.35
    attitude_damping_ratio: float = 0.85

    yaw_bandwidth_ratio: float = 0.25
    yaw_damping_ratio: float = 1.0
    position_damping_ratio: float = 1.0
    joint_damping_ratio: float = 1.0
    vertical_bandwidth_gain: float = 1.35
    position_integral_ratio: float = 0.15
    maximum_integral_acceleration_g: float = 0.35

    @staticmethod
    def total_lag(time_constant: float, latency: float, control_period: float) -> float:
        return float(time_constant) + float(latency) + 0.5 * float(control_period)

    def attitude(self, inertia: FloatArray, lag: float) -> tuple[FloatArray, FloatArray, float]:
        """Per-axis attitude gains; returns the roll/pitch bandwidth as well."""
        frequency = min(self.maximum_attitude_bandwidth_radps, self.attitude_bandwidth_ratio / max(lag, 1.0e-6))
        axis_frequency = np.asarray([frequency, frequency, frequency * self.yaw_bandwidth_ratio])
        damping = np.asarray([self.attitude_damping_ratio, self.attitude_damping_ratio, self.yaw_damping_ratio])
        principal = np.maximum(np.diag(np.asarray(inertia, dtype=np.float64)), 1.0e-6)
        return principal * axis_frequency**2, 2.0 * damping * principal * axis_frequency, frequency

    def position_frequencies(self, attitude_frequency: float) -> FloatArray:
        base = self.position_bandwidth_ratio * attitude_frequency
        return np.asarray([base, base, base * self.vertical_bandwidth_gain])

    def translation(self, attitude_frequency: float) -> tuple[FloatArray, FloatArray, FloatArray]:
        frequency = self.position_frequencies(attitude_frequency)
        return (frequency**2, 2.0 * self.position_damping_ratio * frequency,
                self.position_integral_ratio * frequency**3)

    def joint(self, inertia: FloatArray, lag: FloatArray) -> tuple[FloatArray, FloatArray]:
        frequency = self.joint_bandwidth_ratio / np.maximum(np.asarray(lag, dtype=np.float64), 1.0e-6)
        inertia = np.maximum(np.asarray(inertia, dtype=np.float64), 1.0e-6)
        return inertia * frequency**2, 2.0 * self.joint_damping_ratio * inertia * frequency

class GeometricController:
    """SE(3) position/attitude tracking, thrust allocation, and servo goals."""

    def __init__(
        self,
        parameters: SystemParameters,
        gains: ControllerGains | None = None,
        dynamics: CoupledDynamics | None = None,
        *,
        control_period: float = 0.0,
        compensate_servo_sag: bool = False,
    ) -> None:
        self.parameters = parameters
        self.gains = gains or ControllerGains()
        self.control_period = float(control_period)
        self.compensate_servo_sag = bool(compensate_servo_sag)
        self.dynamics = dynamics if dynamics is not None else CoupledDynamics(parameters)
        self.propulsion = self.dynamics.propulsion
        self.servos = self.dynamics.servos

        propulsion = parameters.propulsion
        ratio = parameters.air_density_ratio
        self._k_thrust = propulsion.thrust_coefficients(ratio)
        self._k_torque = propulsion.torque_coefficients(ratio)
        positions = np.asarray(propulsion.rotor_positions)
        allocation = np.empty((4, 4))
        allocation[0] = 1.0
        allocation[1] = positions[:, 1]
        allocation[2] = -positions[:, 0]

        allocation[3] = -np.asarray(propulsion.spin_directions) * self._k_torque / self._k_thrust
        self._allocation_inverse = np.linalg.inv(allocation)

        hover_speed, _, hover_voltage = self.propulsion.hover_state(parameters.dry_mass)
        self._motor_time_constant = self.propulsion.time_constant(float(np.mean(hover_speed)))
        self._nominal_bus_voltage = hover_voltage
        self._esc_latency = float(propulsion.esc.command_latency)
        self._servo_lag = np.asarray([
            float(joint.servo.command_latency) + 0.5 / float(joint.servo.bus_rate)
            for joint in parameters.arm.joints
        ])
        self._position_integral = np.zeros(3)
        self.last_targets = np.zeros(4)

    def reset(self) -> None:
        self._position_integral = np.zeros(3)

    @staticmethod
    def _desired_rotation(force_world: FloatArray, yaw: float) -> FloatArray:
        norm = float(np.linalg.norm(force_world))
        body_z = np.asarray([0.0, 0.0, 1.0]) if norm < 1.0e-9 else force_world / norm
        heading = np.asarray([np.cos(yaw), np.sin(yaw), 0.0])
        body_y = np.cross(body_z, heading)
        if np.linalg.norm(body_y) < 1.0e-7:
            body_y = np.cross(body_z, np.asarray([-np.sin(yaw), np.cos(yaw), 0.0]))
        body_y /= np.linalg.norm(body_y)
        return np.column_stack((np.cross(body_y, body_z), body_y, body_z))

    @staticmethod
    def _largest_scale(base: FloatArray, direction: FloatArray, lower: FloatArray, upper: FloatArray) -> float:
        """Largest ``s`` in [0, 1] keeping ``base + s * direction`` inside the bounds."""
        scale = 1.0
        for value, step, low, high in zip(base, direction, lower, upper):
            if step > 1.0e-12:
                scale = min(scale, (high - value) / step)
            elif step < -1.0e-12:
                scale = min(scale, (low - value) / step)
        return float(np.clip(scale, 0.0, 1.0))

    def _mix(self, collective: float, torque: FloatArray, voltage: float) -> FloatArray:
        'Prioritized allocation: collective, then roll/pitch, then yaw.'
        propulsion = self.parameters.propulsion
        ratio = self.parameters.air_density_ratio
        lower = self._k_thrust * propulsion.steady_state_speed(float(propulsion.esc.idle_duty), voltage, ratio) ** 2
        upper = self._k_thrust * propulsion.steady_state_speed(1.0, voltage, ratio) ** 2
        inverse = self._allocation_inverse
        base = np.clip(inverse @ np.asarray([collective, 0.0, 0.0, 0.0]), lower, upper)
        roll_pitch = inverse @ np.asarray([0.0, torque[0], torque[1], 0.0])
        mixed = base + self._largest_scale(base, roll_pitch, lower, upper) * roll_pitch
        yaw = inverse @ np.asarray([0.0, 0.0, 0.0, torque[2]])
        mixed = mixed + self._largest_scale(mixed, yaw, lower, upper) * yaw
        return np.clip(mixed, lower, upper)

    def _mass(self, state: AerialManipulatorState) -> float:
        extra = (float(self.parameters.payload.mass)
                 if state.payload_present and state.payload_attached and self.parameters.payload.enabled
                 else 0.0)
        return self.parameters.dry_mass + extra

    def compute(
        self,
        state: AerialManipulatorState,
        reference: ReferenceLike,
        *,
        bus_voltage: float | None = None,
    ) -> Action:
        parameters = self.parameters
        rotation = quaternion_to_matrix(state.quaternion_wxyz)
        mass_matrix, gravity = self.dynamics.control_terms(state)

        inertia = (mass_matrix[3:6, 3:6] if state.payload_attached else
                   np.linalg.inv(np.linalg.inv(mass_matrix)[3:6, 3:6]))
        lag = self.gains.total_lag(self._motor_time_constant, self._esc_latency, self.control_period)
        attitude_gain, rate_gain, attitude_frequency = self.gains.attitude(inertia, lag)
        position_gain, velocity_gain, integral_gain = self.gains.translation(attitude_frequency)

        position_error = state.position_world - reference.position
        velocity_error = state.linear_velocity_world - reference.velocity
        if self.control_period > 0.0:
            budget = self.gains.maximum_integral_acceleration_g * float(parameters.simulation.gravity)
            bound = np.where(integral_gain > 0.0, budget / np.maximum(integral_gain, 1.0e-12), 0.0)
            self._position_integral = np.clip(
                self._position_integral + position_error * self.control_period, -bound, bound
            )
        desired_acceleration = (
            reference.acceleration - position_gain * position_error - velocity_gain * velocity_error
            - integral_gain * self._position_integral
        )
        desired_force = self._mass(state) * (
            desired_acceleration + np.asarray([0.0, 0.0, float(parameters.simulation.gravity)])
        )
        desired_rotation = self._desired_rotation(desired_force, float(reference.yaw))
        attitude_error = 0.5 * vee(desired_rotation.T @ rotation - rotation.T @ desired_rotation)
        desired_rate = rotation.T @ desired_rotation @ np.asarray([0.0, 0.0, float(reference.yaw_rate)])
        rate_error = state.angular_velocity_body - desired_rate
        torque = (
            -attitude_gain * attitude_error - rate_gain * rate_error
            + np.cross(state.angular_velocity_body, inertia @ state.angular_velocity_body)

            - gravity[3:6]
        )
        collective = max(0.0, float(desired_force @ rotation[:, 2]))
        rate_target = desired_rate - attitude_gain * attitude_error / np.maximum(rate_gain, 1e-12)
        self.last_targets = np.r_[rate_target, collective]

        voltage = float(bus_voltage) if bus_voltage is not None and bus_voltage > 0.0 else self._nominal_bus_voltage
        thrust = self._mix(collective, torque, voltage)
        throttle = self.propulsion.throttle_for_speed(self.propulsion.speed_for_thrust(thrust), voltage)

        joint_commands = np.zeros(2)
        if parameters.arm.enabled:
            arm = parameters.arm
            target = np.clip(reference.joint_position, arm.lower_limits, arm.upper_limits)
            joint_gravity = -gravity[6:8]

            position_goal = target.copy()
            if self.compensate_servo_sag:
                position_goal += joint_gravity / np.maximum(self.servos.kp, 1.0e-9)

            joint_inertia = np.diag(mass_matrix[6:8, 6:8])
            joint_lag = self._servo_lag + 0.5 * self.control_period
            kp, kd = self.gains.joint(joint_inertia, joint_lag)
            joint_torque = (
                kp * (target - state.joint_position)
                + kd * (reference.joint_velocity - state.joint_velocity)
                + joint_gravity
                + mass_matrix[6:8, 6:8] @ reference.joint_acceleration
            )
            current_goal = np.clip(
                joint_torque / self.servos.torque_constant, -self.servos.current_limit, self.servos.current_limit
            )
            joint_commands = np.where(self.servos.position_mask, position_goal, current_goal)
        return Action(throttle, joint_commands, float(reference.gripper)).clipped()
