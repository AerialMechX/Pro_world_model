'State, action, and per-step diagnostic records shared by all layers.'

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from .math3d import clip, normalize_quaternion, vector

FloatArray = NDArray[np.float64]

ACTION_NAMES: tuple[str, ...] = (
    "esc_throttle_0", "esc_throttle_1", "esc_throttle_2", "esc_throttle_3",
    "joint_1_command", "joint_2_command",
    "gripper_command",
)

OBSERVATION_NAMES: tuple[str, ...] = (
    "accelerometer_x", "accelerometer_y", "accelerometer_z",
    "linear_velocity_body_x", "linear_velocity_body_y", "linear_velocity_body_z",
    "gyroscope_x", "gyroscope_y", "gyroscope_z",
    "sin_joint_1", "cos_joint_1", "sin_joint_2", "cos_joint_2",
    "joint_1_velocity", "joint_2_velocity",
    "rotor_speed_0", "rotor_speed_1", "rotor_speed_2", "rotor_speed_3",
    "joint_1_present_current", "joint_2_present_current",
    "gripper_opening", "gripper_opening_velocity",
    "payload_relative_position_body_x", "payload_relative_position_body_y",
    "payload_relative_position_body_z", "payload_relative_velocity_body_x",
    "payload_relative_velocity_body_y", "payload_relative_velocity_body_z",
    "payload_detected",
    "position_world_x", "position_world_y", "position_world_z",
    "attitude_w", "attitude_x", "attitude_y", "attitude_z",
)

FULL_STATE_NAMES: tuple[str, ...] = (
    "position_world_x", "position_world_y", "position_world_z",
    "quaternion_w", "quaternion_x", "quaternion_y", "quaternion_z",
    "linear_velocity_world_x", "linear_velocity_world_y", "linear_velocity_world_z",
    "angular_velocity_body_x", "angular_velocity_body_y", "angular_velocity_body_z",
    "joint_1_position", "joint_2_position", "joint_1_velocity", "joint_2_velocity",
    "rotor_speed_0", "rotor_speed_1", "rotor_speed_2", "rotor_speed_3",
    "joint_1_applied_torque", "joint_2_applied_torque",
    "servo_1_goal", "servo_2_goal",
    "servo_1_reference", "servo_2_reference",
    "servo_1_reference_velocity", "servo_2_reference_velocity",
    "servo_1_integral", "servo_2_integral",
    "gripper_opening", "gripper_opening_velocity", "gripper_target_opening",
    "payload_position_world_x", "payload_position_world_y", "payload_position_world_z",
    "payload_quaternion_w", "payload_quaternion_x", "payload_quaternion_y", "payload_quaternion_z",
    "payload_linear_velocity_world_x", "payload_linear_velocity_world_y",
    "payload_linear_velocity_world_z", "payload_angular_velocity_world_x",
    "payload_angular_velocity_world_y", "payload_angular_velocity_world_z",
    "payload_present", "payload_attached", "gripper_contact", "payload_ground_contact",
    "vehicle_ground_contact",
    "grasp_offset_ee_x", "grasp_offset_ee_y", "grasp_offset_ee_z",
    "grasp_quaternion_ee_w", "grasp_quaternion_ee_x",
    "grasp_quaternion_ee_y", "grasp_quaternion_ee_z",
    "gust_velocity_world_x", "gust_velocity_world_y", "gust_velocity_world_z",
    "simulation_time",
)

ACCELERATION_NAMES: tuple[str, ...] = (
    "base_linear_acceleration_world_x", "base_linear_acceleration_world_y",
    "base_linear_acceleration_world_z", "base_angular_acceleration_body_x",
    "base_angular_acceleration_body_y", "base_angular_acceleration_body_z",
    "joint_1_acceleration", "joint_2_acceleration",
    "payload_linear_acceleration_world_x", "payload_linear_acceleration_world_y",
    "payload_linear_acceleration_world_z", "payload_angular_acceleration_world_x",
    "payload_angular_acceleration_world_y", "payload_angular_acceleration_world_z",
)

ACTUATOR_OUTPUT_NAMES: tuple[str, ...] = (
    "esc_duty_0", "esc_duty_1", "esc_duty_2", "esc_duty_3",
    "motor_current_0", "motor_current_1", "motor_current_2", "motor_current_3",
    "bus_voltage", "battery_current",
    "rotor_thrust_0", "rotor_thrust_1", "rotor_thrust_2", "rotor_thrust_3",
    "rotor_acceleration_0", "rotor_acceleration_1", "rotor_acceleration_2", "rotor_acceleration_3",
    "servo_1_current", "servo_2_current",
    "servo_1_pwm", "servo_2_pwm",
    "servo_1_motor_torque", "servo_2_motor_torque",
    "joint_1_friction_torque", "joint_2_friction_torque",
    "joint_1_end_stop_torque", "joint_2_end_stop_torque",
    "gripper_acceleration",
)

PAYLOAD_PROPERTY_NAMES: tuple[str, ...] = (
    "payload_mass", "payload_dimension_x", "payload_dimension_y", "payload_dimension_z",
    "payload_inertia_xx", "payload_inertia_yy", "payload_inertia_zz",
)

EVENT_LABEL_NAMES: tuple[str, ...] = (
    "payload_present", "payload_attached", "gripper_contact", "payload_ground_contact",
    "vehicle_ground_contact", "grasp_event", "release_event", "slip_event",
)

@dataclass
class Action:
    'Commands as the hardware receives them.'

    throttle: FloatArray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))
    joint_commands: FloatArray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    gripper_command: float = 0.0

    def __post_init__(self) -> None:
        self.throttle = vector(self.throttle, 4, "throttle")
        self.joint_commands = vector(self.joint_commands, 2, "joint_commands")
        self.gripper_command = float(self.gripper_command)
        if not np.isfinite(self.gripper_command):
            raise ValueError("gripper_command must be finite")

    @classmethod
    def from_vector(cls, value: Sequence[float] | FloatArray) -> "Action":
        array = vector(value, 7, "action")
        return cls(array[:4], array[4:6], float(array[6]))

    def as_vector(self) -> FloatArray:
        return np.concatenate((self.throttle, self.joint_commands, [self.gripper_command]))

    def clipped(self) -> "Action":
        'Clip what the command interface itself bounds.'
        clipped = Action.__new__(Action)
        clipped.throttle = clip(self.throttle, 0.0, 1.0)
        clipped.joint_commands = np.array(self.joint_commands, dtype=np.float64, copy=True)
        clipped.gripper_command = min(1.0, max(-1.0, self.gripper_command))
        return clipped

@dataclass
class AerialManipulatorState:
    """Complete continuous and hybrid simulator state."""

    position_world: FloatArray = field(default_factory=lambda: np.asarray([0.0, 0.0, 1.5]))
    quaternion_wxyz: FloatArray = field(default_factory=lambda: np.asarray([1.0, 0.0, 0.0, 0.0]))
    linear_velocity_world: FloatArray = field(default_factory=lambda: np.zeros(3))
    angular_velocity_body: FloatArray = field(default_factory=lambda: np.zeros(3))
    joint_position: FloatArray = field(default_factory=lambda: np.zeros(2))
    joint_velocity: FloatArray = field(default_factory=lambda: np.zeros(2))
    rotor_speed: FloatArray = field(default_factory=lambda: np.zeros(4))
    joint_torque: FloatArray = field(default_factory=lambda: np.zeros(2))
    servo_goal: FloatArray = field(default_factory=lambda: np.zeros(2))
    servo_reference: FloatArray = field(default_factory=lambda: np.zeros(2))
    servo_reference_velocity: FloatArray = field(default_factory=lambda: np.zeros(2))
    servo_integral: FloatArray = field(default_factory=lambda: np.zeros(2))
    gripper_opening: float = 0.07
    gripper_velocity: float = 0.0
    gripper_target: float = 0.07
    payload_position_world: FloatArray = field(default_factory=lambda: np.asarray([0.5, 0.0, 0.04]))
    payload_quaternion_wxyz: FloatArray = field(default_factory=lambda: np.asarray([1.0, 0.0, 0.0, 0.0]))
    payload_linear_velocity_world: FloatArray = field(default_factory=lambda: np.zeros(3))
    payload_angular_velocity_world: FloatArray = field(default_factory=lambda: np.zeros(3))
    payload_present: bool = True
    payload_attached: bool = False
    gripper_contact: bool = False
    payload_ground_contact: bool = True
    vehicle_ground_contact: bool = False
    grasp_offset_ee: FloatArray = field(default_factory=lambda: np.zeros(3))
    grasp_quaternion_ee: FloatArray = field(default_factory=lambda: np.asarray([1.0, 0.0, 0.0, 0.0]))
    gust_velocity_world: FloatArray = field(default_factory=lambda: np.zeros(3))
    time: float = 0.0

    _VECTORS = {
        "position_world": 3, "linear_velocity_world": 3, "angular_velocity_body": 3,
        "joint_position": 2, "joint_velocity": 2, "rotor_speed": 4, "joint_torque": 2,
        "servo_goal": 2, "servo_reference": 2, "servo_reference_velocity": 2,
        "servo_integral": 2, "payload_position_world": 3,
        "payload_linear_velocity_world": 3, "payload_angular_velocity_world": 3,
        "grasp_offset_ee": 3, "gust_velocity_world": 3,
    }

    def __post_init__(self) -> None:
        for name, size in self._VECTORS.items():
            setattr(self, name, vector(getattr(self, name), size, name))
        self.quaternion_wxyz = normalize_quaternion(self.quaternion_wxyz)
        self.payload_quaternion_wxyz = normalize_quaternion(self.payload_quaternion_wxyz)
        self.grasp_quaternion_ee = normalize_quaternion(self.grasp_quaternion_ee)
        for name in ("gripper_opening", "gripper_velocity", "gripper_target", "time"):
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
            setattr(self, name, value)

    def copy(self) -> "AerialManipulatorState":
        return copy.deepcopy(self)

    def full_vector(self) -> FloatArray:
        result = np.concatenate(
            (
                self.position_world, self.quaternion_wxyz, self.linear_velocity_world,
                self.angular_velocity_body, self.joint_position, self.joint_velocity,
                self.rotor_speed, self.joint_torque,
                self.servo_goal, self.servo_reference, self.servo_reference_velocity,
                self.servo_integral,
                [self.gripper_opening, self.gripper_velocity, self.gripper_target],
                self.payload_position_world, self.payload_quaternion_wxyz,
                self.payload_linear_velocity_world, self.payload_angular_velocity_world,
                [float(self.payload_present), float(self.payload_attached),
                 float(self.gripper_contact), float(self.payload_ground_contact),
                 float(self.vehicle_ground_contact)],
                self.grasp_offset_ee, self.grasp_quaternion_ee, self.gust_velocity_world,
                [self.time],
            )
        ).astype(np.float64)
        if result.size != len(FULL_STATE_NAMES):
            raise RuntimeError("full state schema and implementation differ")
        return result

    def event_labels(
        self, grasp_event: bool = False, release_event: bool = False, slip_event: bool = False
    ) -> NDArray[np.int8]:
        return np.asarray(
            [self.payload_present, self.payload_attached, self.gripper_contact,
             self.payload_ground_contact, self.vehicle_ground_contact,
             grasp_event, release_event, slip_event],
            dtype=np.int8,
        )

@dataclass
class StepInfo:
    """Diagnostics evaluated over one physics step."""

    requested_action: Action
    applied_action: Action
    generalized_acceleration: FloatArray
    payload_linear_acceleration_world: FloatArray
    payload_angular_acceleration_world: FloatArray
    rotor_acceleration: FloatArray
    rotor_thrusts: FloatArray
    force_world: FloatArray
    torque_body: FloatArray
    esc_duty: FloatArray
    motor_current: FloatArray
    bus_voltage: float
    battery_current: float
    servo_current: FloatArray
    servo_pwm: FloatArray
    servo_motor_torque: FloatArray
    joint_friction_torque: FloatArray
    joint_end_stop_torque: FloatArray
    gripper_acceleration: float = 0.0
    grasp_event: bool = False
    release_event: bool = False
    slip_event: bool = False
    vehicle_contact_force: float = 0.0
    gripper_contact_force: float = 0.0
    holding_force: float = 0.0
    holding_torque: float = 0.0
    mass_matrix_condition: float = 0.0

    def acceleration_vector(self) -> FloatArray:
        result = np.concatenate(
            (self.generalized_acceleration, self.payload_linear_acceleration_world,
             self.payload_angular_acceleration_world)
        ).astype(np.float64)
        if result.size != len(ACCELERATION_NAMES):
            raise RuntimeError("acceleration schema and implementation differ")
        return result

    def actuator_output_vector(self) -> FloatArray:
        result = np.concatenate(
            (
                self.esc_duty, self.motor_current, [self.bus_voltage, self.battery_current],
                self.rotor_thrusts, self.rotor_acceleration,
                self.servo_current, self.servo_pwm, self.servo_motor_torque,
                self.joint_friction_torque, self.joint_end_stop_torque,
                [self.gripper_acceleration],
            )
        ).astype(np.float64)
        if result.size != len(ACTUATOR_OUTPUT_NAMES):
            raise RuntimeError("actuator output schema and implementation differ")
        return result
