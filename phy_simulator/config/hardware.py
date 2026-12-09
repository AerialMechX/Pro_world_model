'Typed hardware parameters of the quadrotor + 2-DOF arm + gripper (SI units).'

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..math3d import quaternion_to_matrix
from .quantities import (
    FloatArray,
    ProvenanceRecord,
    ProvenanceReport,
    check_physical_inertia,
    flag,
    nested,
    quantity,
    sequence,
    text,
)

__all__ = [
    "AirframeParameters",
    "ArmParameters",
    "BatteryParameters",
    "EscParameters",
    "GripperParameters",
    "JointParameters",
    "LinkParameters",
    "MotorParameters",
    "PropellerParameters",
    "PropulsionParameters",
    "SensorParameters",
    "ServoParameters",
]

def _positive(name: str, value: object) -> None:
    if not np.all(np.isfinite(value)) or np.any(np.asarray(value, dtype=np.float64) <= 0.0):
        raise ValueError(f"{name} must be strictly positive")

def _non_negative(name: str, value: object) -> None:
    if not np.all(np.isfinite(value)) or np.any(np.asarray(value, dtype=np.float64) < 0.0):
        raise ValueError(f"{name} must be non-negative")

def _vector(value: object, size: int, name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size != size or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be {size} finite values")
    return array

def _matrix(value: object, name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64).reshape(3, 3)
    check_physical_inertia(array, name)
    return array

def _unit_quaternion(value: object, name: str) -> FloatArray:
    array = _vector(value, 4, name)
    norm = float(np.linalg.norm(array))
    if norm < 1.0e-9:
        raise ValueError(f"{name} must be a non-zero quaternion")
    return array / norm

@dataclass(kw_only=True)
class AirframeParameters:
    'Everything rigidly attached to the frame, including the battery, motors,'

    mass: float = quantity("mass")
    center_of_mass: FloatArray = quantity("length", shape=(3,))
    inertia: FloatArray = quantity("inertia", shape=(3, 3))
    linear_drag: FloatArray = quantity("linear_damping", shape=(3,))
    quadratic_drag: FloatArray = quantity("quadratic_damping", shape=(3,))
    angular_drag: FloatArray = quantity("rotational_damping", shape=(3,))
    landing_contact_points: FloatArray = quantity("length", shape=(None, 3))

    def validate(self) -> None:
        _positive("airframe.mass", self.mass)
        self.center_of_mass = _vector(self.center_of_mass, 3, "airframe.center_of_mass")
        self.inertia = _matrix(self.inertia, "airframe.inertia")
        for name in ("linear_drag", "quadratic_drag", "angular_drag"):
            setattr(self, name, _vector(getattr(self, name), 3, f"airframe.{name}"))
            _non_negative(f"airframe.{name}", getattr(self, name))
        self.landing_contact_points = np.asarray(
            self.landing_contact_points, dtype=np.float64
        ).reshape(-1, 3)

@dataclass(kw_only=True)
class PropellerParameters:
    'Propeller aerodynamics and spin inertia.'

    diameter: float = quantity("length")
    blade_count: float = quantity("count", default=2.0)
    inertia: float = quantity("inertia_scalar", doc="about the spin axis")
    reference_air_density: float = quantity("density")
    thrust_coefficient: float | None = quantity("thrust_coefficient", optional=True)
    torque_coefficient: float | None = quantity("torque_coefficient", optional=True)
    thrust_coefficient_ct: float | None = quantity("dimensionless", optional=True)
    torque_coefficient_cq: float | None = quantity("dimensionless", optional=True)
    rotor_drag_coefficient: float = quantity("rotor_drag_coefficient")

    @property
    def radius(self) -> float:
        return 0.5 * float(self.diameter)

    def resolve(self, report: ProvenanceReport | None = None, path: str = "") -> None:
        """Derive dimensional coefficients from C_T / C_Q when not given."""
        rho = float(self.reference_air_density)
        diameter = float(self.diameter)

        def origin(name: str) -> str:
            record = report.get(f"{path}.{name}") if report is not None else None
            return record.source if record is not None else "unknown"

        if self.thrust_coefficient is None:
            if self.thrust_coefficient_ct is None:
                raise ValueError(f"{path}: give thrust_coefficient or thrust_coefficient_ct")
            self.thrust_coefficient = (
                float(self.thrust_coefficient_ct) * rho * diameter**4 / (4.0 * math.pi**2)
            )
            if report is not None:
                report.add(ProvenanceRecord(
                    f"{path}.thrust_coefficient", "derived", "N/(rad/s)^2",
                    self.thrust_coefficient,
                    note=(
                        f"k_T = C_T rho D^4 / (4 pi^2) from C_T [{origin('thrust_coefficient_ct')}], "
                        f"D [{origin('diameter')}], rho [{origin('reference_air_density')}]"
                    ),
                ))
        if self.torque_coefficient is None:
            if self.torque_coefficient_cq is None:
                raise ValueError(f"{path}: give torque_coefficient or torque_coefficient_cq")
            self.torque_coefficient = (
                float(self.torque_coefficient_cq) * rho * diameter**5 / (4.0 * math.pi**2)
            )
            if report is not None:
                report.add(ProvenanceRecord(
                    f"{path}.torque_coefficient", "derived", "N*m/(rad/s)^2",
                    self.torque_coefficient,
                    note=(
                        f"k_Q = C_Q rho D^5 / (4 pi^2) from C_Q [{origin('torque_coefficient_cq')}], "
                        f"D [{origin('diameter')}], rho [{origin('reference_air_density')}]"
                    ),
                ))

    def validate(self) -> None:
        _positive("propeller.diameter", self.diameter)
        _positive("propeller.inertia", self.inertia)
        _positive("propeller.reference_air_density", self.reference_air_density)
        if self.thrust_coefficient is None or self.torque_coefficient is None:
            self.resolve()
        _positive("propeller.thrust_coefficient", self.thrust_coefficient)
        _positive("propeller.torque_coefficient", self.torque_coefficient)
        _non_negative("propeller.rotor_drag_coefficient", self.rotor_drag_coefficient)

@dataclass(kw_only=True)
class MotorParameters:
    'Brushless DC motor, modelled as an ideal DC machine.'

    velocity_constant: float = quantity("motor_velocity_constant", doc="KV")
    winding_resistance: float = quantity("resistance", doc="phase-to-phase / 2 equivalent")
    no_load_current: float = quantity("current")
    rotor_inertia: float = quantity("inertia_scalar", doc="bell/rotor only")
    friction_smoothing_speed: float = quantity("angular_velocity", default=5.0)

    @property
    def back_emf_constant(self) -> float:
        return 1.0 / float(self.velocity_constant)

    @property
    def torque_constant(self) -> float:
        return 1.0 / float(self.velocity_constant)

    @property
    def friction_torque(self) -> float:
        return self.torque_constant * float(self.no_load_current)

    def validate(self) -> None:
        for name in ("velocity_constant", "winding_resistance", "rotor_inertia",
                     "friction_smoothing_speed"):
            _positive(f"motor.{name}", getattr(self, name))
        _non_negative("motor.no_load_current", self.no_load_current)

@dataclass(kw_only=True)
class EscParameters:
    'Electronic speed controller: throttle to average motor voltage.'

    rated_continuous_current: float = quantity("current")
    current_limit: float = quantity("current")
    idle_duty: float = quantity("dimensionless", default=0.0)
    active_braking: bool = flag(default=True)
    command_latency: float = quantity("time", default=0.0)

    def validate(self) -> None:
        _positive("esc.rated_continuous_current", self.rated_continuous_current)
        _positive("esc.current_limit", self.current_limit)
        if not 0.0 <= float(self.idle_duty) < 1.0:
            raise ValueError("esc.idle_duty must lie in [0, 1)")
        _non_negative("esc.command_latency", self.command_latency)

@dataclass(kw_only=True)
class BatteryParameters:
    'Battery as an open-circuit voltage behind an internal resistance.'

    chemistry: str = text(default="LiPo")
    cell_count: float = quantity("count")
    open_circuit_voltage: float = quantity("voltage")
    internal_resistance: float = quantity("resistance")

    def validate(self) -> None:
        _positive("battery.cell_count", self.cell_count)
        _positive("battery.open_circuit_voltage", self.open_circuit_voltage)
        _non_negative("battery.internal_resistance", self.internal_resistance)

@dataclass(kw_only=True)
class PropulsionParameters:
    'Four identical rotor units plus the shared battery.'

    rotor_positions: FloatArray = quantity("length", shape=(4, 3))
    spin_directions: FloatArray = quantity("dimensionless", shape=(4,))
    propeller: PropellerParameters = nested(PropellerParameters)
    motor: MotorParameters = nested(MotorParameters)
    esc: EscParameters = nested(EscParameters)
    battery: BatteryParameters = nested(BatteryParameters)
    thrust_variation: FloatArray = quantity("dimensionless", shape=(4,), default=[1, 1, 1, 1])
    torque_variation: FloatArray = quantity("dimensionless", shape=(4,), default=[1, 1, 1, 1])

    @property
    def rotor_inertia(self) -> float:
        """Spinning inertia per unit: motor rotor plus propeller."""
        return float(self.motor.rotor_inertia) + float(self.propeller.inertia)

    def thrust_coefficients(self, air_density_ratio: float = 1.0) -> FloatArray:
        return float(self.propeller.thrust_coefficient) * self.thrust_variation * air_density_ratio

    def torque_coefficients(self, air_density_ratio: float = 1.0) -> FloatArray:
        return float(self.propeller.torque_coefficient) * self.torque_variation * air_density_ratio

    def steady_state_speed(
        self, duty: FloatArray | float, bus_voltage: float, air_density_ratio: float = 1.0
    ) -> FloatArray:
        'Rotor speed at which motor torque balances propeller drag + friction.'
        motor = self.motor
        duty_array = np.broadcast_to(np.asarray(duty, dtype=np.float64), (4,))
        k_q = self.torque_coefficients(air_density_ratio)
        electrical = motor.torque_constant * motor.back_emf_constant / motor.winding_resistance
        drive = motor.torque_constant * duty_array * float(bus_voltage) / motor.winding_resistance
        constant = motor.friction_torque - drive
        discriminant = electrical**2 - 4.0 * k_q * constant
        speed = np.where(
            constant < 0.0,
            (-electrical + np.sqrt(np.maximum(discriminant, 0.0))) / (2.0 * k_q),
            0.0,
        )
        current = (duty_array * bus_voltage - motor.back_emf_constant * speed) / motor.winding_resistance
        limit = float(self.esc.current_limit)
        limited = np.sqrt(
            np.maximum(motor.torque_constant * limit - motor.friction_torque, 0.0) / k_q
        )
        return np.where(current > limit, np.minimum(speed, limited), speed)

    def maximum_static_thrust(self, air_density_ratio: float = 1.0) -> float:
        """Total full-throttle static thrust including battery sag."""
        battery = self.battery
        voltage = float(battery.open_circuit_voltage)
        speed = np.zeros(4)
        for _ in range(8):
            speed = self.steady_state_speed(1.0, voltage, air_density_ratio)
            current = np.clip(
                (voltage - self.motor.back_emf_constant * speed) / self.motor.winding_resistance,
                0.0,
                float(self.esc.current_limit),
            )
            voltage = max(
                float(battery.open_circuit_voltage)
                - float(battery.internal_resistance) * float(np.sum(current)),
                0.0,
            )
        return float(np.sum(self.thrust_coefficients(air_density_ratio) * speed**2))

    def validate(self) -> None:
        self.rotor_positions = np.asarray(self.rotor_positions, dtype=np.float64).reshape(4, 3)
        self.spin_directions = _vector(self.spin_directions, 4, "propulsion.spin_directions")
        if not np.all(np.isin(self.spin_directions, (-1.0, 1.0))):
            raise ValueError("propulsion.spin_directions entries must be +1 or -1")
        if abs(float(np.sum(self.spin_directions))) > 0.0:
            raise ValueError("propulsion.spin_directions must be balanced (two +1, two -1)")
        for name in ("thrust_variation", "torque_variation"):
            setattr(self, name, _vector(getattr(self, name), 4, f"propulsion.{name}"))
            _positive(f"propulsion.{name}", getattr(self, name))
        self.propeller.validate()
        self.motor.validate()
        self.esc.validate()
        self.battery.validate()

@dataclass(kw_only=True)
class ServoParameters:
    'A geared smart servo driving one joint, in *output-shaft* units.'

    model: str = text(default="unspecified")
    control_mode: str = text(choices=("position", "current"))
    supply_voltage: float = quantity("voltage")
    gear_ratio: float = quantity("dimensionless")
    stall_torque: float = quantity("torque")
    no_load_speed: float = quantity("angular_velocity")
    stall_current: float = quantity("current")
    current_limit: float = quantity("current")
    motor_rotor_inertia: float = quantity("inertia_scalar", doc="motor side, before the gearbox")
    viscous_friction: float = quantity("rotational_damping")
    coulomb_friction: float = quantity("torque")
    friction_smoothing_velocity: float = quantity("angular_velocity", default=0.05)
    position_p_gain: float = quantity("rotational_stiffness")
    position_d_gain: float = quantity("rotational_damping")
    position_i_gain: float = quantity("rotational_integral_gain", default=0.0)
    profile_velocity: float = quantity("angular_velocity", default=0.0)
    profile_acceleration: float = quantity("angular_acceleration", default=0.0)
    encoder_counts_per_revolution: float = quantity("count")
    bus_rate: float = quantity("frequency")
    command_latency: float = quantity("time", default=0.0)

    @property
    def torque_constant(self) -> float:
        """Output torque per ampere of motor current."""
        return float(self.stall_torque) / float(self.stall_current)

    @property
    def speed_torque_slope(self) -> float:
        """Torque lost per unit output speed (back-EMF), N*m*s/rad."""
        return float(self.stall_torque) / float(self.no_load_speed)

    @property
    def reflected_inertia(self) -> float:
        """Motor rotor inertia seen at the output shaft, ``N^2 J_m``."""
        return float(self.gear_ratio) ** 2 * float(self.motor_rotor_inertia)

    @property
    def maximum_torque(self) -> float:
        return min(float(self.stall_torque), self.torque_constant * float(self.current_limit))

    @property
    def encoder_resolution(self) -> float:
        return 2.0 * math.pi / float(self.encoder_counts_per_revolution)

    def validate(self) -> None:
        if self.control_mode not in ("position", "current"):
            raise ValueError("servo.control_mode must be 'position' or 'current'")
        for name in ("supply_voltage", "gear_ratio", "stall_torque", "no_load_speed",
                     "stall_current", "current_limit", "motor_rotor_inertia",
                     "friction_smoothing_velocity", "encoder_counts_per_revolution",
                     "bus_rate"):
            _positive(f"servo.{name}", getattr(self, name))
        for name in ("viscous_friction", "coulomb_friction", "position_p_gain",
                     "position_d_gain", "position_i_gain", "profile_velocity",
                     "profile_acceleration", "command_latency"):
            _non_negative(f"servo.{name}", getattr(self, name))

@dataclass(kw_only=True)
class JointParameters:
    'A revolute joint between a parent body and a child link.'

    name: str = text()
    parent_position: FloatArray = quantity("length", shape=(3,))
    parent_orientation: FloatArray = quantity("orientation", shape=(4,))
    axis: FloatArray = quantity("dimensionless", shape=(3,))
    zero_offset: float = quantity("angle", default=0.0)
    lower_limit: float = quantity("angle")
    upper_limit: float = quantity("angle")
    velocity_limit: float = quantity("angular_velocity")
    end_stop_stiffness: float = quantity("rotational_stiffness")
    end_stop_damping: float = quantity("rotational_damping")
    end_stop_transition: float = quantity("angle", default=0.005)
    servo: ServoParameters = nested(ServoParameters)

    @property
    def parent_rotation(self) -> FloatArray:
        return quaternion_to_matrix(self.parent_orientation)

    def validate(self) -> None:
        self.parent_position = _vector(self.parent_position, 3, f"joint {self.name} parent_position")
        self.parent_orientation = _unit_quaternion(
            self.parent_orientation, f"joint {self.name} parent_orientation"
        )
        axis = _vector(self.axis, 3, f"joint {self.name} axis")
        norm = float(np.linalg.norm(axis))
        if norm < 1.0e-9:
            raise ValueError(f"joint {self.name} axis must be non-zero")
        self.axis = axis / norm
        if float(self.lower_limit) >= float(self.upper_limit):
            raise ValueError(f"joint {self.name} lower_limit must be below upper_limit")
        _positive(f"joint {self.name} velocity_limit", self.velocity_limit)
        _non_negative(f"joint {self.name} end_stop_stiffness", self.end_stop_stiffness)
        _non_negative(f"joint {self.name} end_stop_damping", self.end_stop_damping)
        _positive(f"joint {self.name} end_stop_transition", self.end_stop_transition)
        self.servo.validate()

@dataclass(kw_only=True)
class LinkParameters:
    """One rigid link.  ``center_of_mass`` and ``inertia`` are in link axes;
    the mass includes anything the link carries, such as the next servo."""

    name: str = text()
    mass: float = quantity("mass")
    center_of_mass: FloatArray = quantity("length", shape=(3,))
    inertia: FloatArray = quantity("inertia", shape=(3, 3))
    drag_coefficient: float = quantity("linear_damping", default=0.0)

    def validate(self) -> None:
        _positive(f"link {self.name} mass", self.mass)
        self.center_of_mass = _vector(self.center_of_mass, 3, f"link {self.name} center_of_mass")
        self.inertia = _matrix(self.inertia, f"link {self.name} inertia")
        _non_negative(f"link {self.name} drag_coefficient", self.drag_coefficient)

@dataclass(kw_only=True)
class ArmParameters:
    'Serial chain: airframe -> joint 1 -> link 1 -> joint 2 -> link 2.'

    enabled: bool = flag(default=True)
    joints: tuple[JointParameters, JointParameters] = sequence(JointParameters, length=2)
    links: tuple[LinkParameters, LinkParameters] = sequence(LinkParameters, length=2)
    contact_radius: float = quantity("length", default=0.012)
    home_position: FloatArray = quantity("angle", shape=(2,), default=[0, 0])
    end_effector_position: FloatArray = quantity("length", shape=(3,))
    end_effector_orientation: FloatArray = quantity("orientation", shape=(4,))

    @property
    def end_effector_rotation(self) -> FloatArray:
        return quaternion_to_matrix(self.end_effector_orientation)

    @property
    def lower_limits(self) -> FloatArray:
        return np.asarray([float(joint.lower_limit) for joint in self.joints])

    @property
    def upper_limits(self) -> FloatArray:
        return np.asarray([float(joint.upper_limit) for joint in self.joints])

    @property
    def velocity_limits(self) -> FloatArray:
        return np.asarray([float(joint.velocity_limit) for joint in self.joints])

    def validate(self) -> None:
        if len(self.joints) != 2 or len(self.links) != 2:
            raise ValueError("arm must have exactly two joints and two links")
        for joint in self.joints:
            joint.validate()
        for link in self.links:
            link.validate()
        _non_negative("arm.contact_radius", self.contact_radius)
        self.home_position = _vector(self.home_position, 2, "arm.home_position")
        if np.any(self.home_position < self.lower_limits) or np.any(self.home_position > self.upper_limits):
            raise ValueError("arm.home_position must lie inside the joint limits")
        self.end_effector_position = _vector(
            self.end_effector_position, 3, "arm.end_effector_position"
        )
        self.end_effector_orientation = _unit_quaternion(
            self.end_effector_orientation, "arm.end_effector_orientation"
        )

@dataclass(kw_only=True)
class GripperParameters:
    'Gripper body, its lumped finger actuator, and the grasp decision model.'

    mass: float = quantity("mass")
    center_of_mass: FloatArray = quantity("length", shape=(3,), doc="end-effector frame")
    inertia: FloatArray = quantity("inertia", shape=(3, 3))
    drag_coefficient: float = quantity("linear_damping", default=0.0)
    contact_radius: float = quantity("length")

    minimum_opening: float = quantity("length")
    maximum_opening: float = quantity("length")
    time_constant: float = quantity("time")
    damping_ratio: float = quantity("dimensionless")

    close_target_threshold: float = quantity("dimensionless", default=0.05)
    open_target_threshold: float = quantity("dimensionless", default=-0.05)
    capture_command_threshold: float = quantity("dimensionless", default=0.20)
    release_command_threshold: float = quantity("dimensionless", default=-0.25)

    capture_opening: float = quantity("length")
    capture_distance: float = quantity("length")
    capture_relative_speed: float = quantity("velocity")
    capture_orientation_tolerance: float = quantity("angle")

    maximum_holding_force: float = quantity("force")
    maximum_holding_torque: float = quantity("torque")
    slip_enabled: bool = flag(default=True)

    def validate(self) -> None:
        _positive("gripper.mass", self.mass)
        self.center_of_mass = _vector(self.center_of_mass, 3, "gripper.center_of_mass")
        self.inertia = _matrix(self.inertia, "gripper.inertia")
        _non_negative("gripper.drag_coefficient", self.drag_coefficient)
        _non_negative("gripper.contact_radius", self.contact_radius)
        if not 0.0 <= float(self.minimum_opening) < float(self.maximum_opening):
            raise ValueError("gripper opening interval is invalid")
        _positive("gripper.time_constant", self.time_constant)
        _positive("gripper.damping_ratio", self.damping_ratio)
        _positive("gripper.capture_distance", self.capture_distance)
        _non_negative("gripper.capture_relative_speed", self.capture_relative_speed)
        _positive("gripper.maximum_holding_force", self.maximum_holding_force)
        _positive("gripper.maximum_holding_torque", self.maximum_holding_torque)
        if not 0.0 < float(self.capture_orientation_tolerance) <= math.pi:
            raise ValueError("gripper.capture_orientation_tolerance must lie in (0, pi]")
        if not float(self.open_target_threshold) < float(self.close_target_threshold):
            raise ValueError("gripper.open_target_threshold must be below close_target_threshold")
        if float(self.capture_command_threshold) <= float(self.close_target_threshold):
            raise ValueError("gripper.capture_command_threshold must exceed close_target_threshold")
        if float(self.release_command_threshold) >= float(self.open_target_threshold):
            raise ValueError("gripper.release_command_threshold must be below open_target_threshold")
        if not float(self.minimum_opening) <= float(self.capture_opening) <= float(self.maximum_opening):
            raise ValueError("gripper.capture_opening must lie inside the opening interval")

@dataclass(kw_only=True)
class SensorParameters:
    'Observation corruption: white noise, per-episode bias, latency.'

    enabled: bool = flag(default=True)
    imu_position: FloatArray = quantity("length", shape=(3,))
    imu_orientation: FloatArray = quantity("orientation", shape=(4,))
    gravity_channel: str = text(default="specific_force",
                                choices=("gravity_direction", "specific_force"))
    quantize_joint_position: bool = flag(default=True)

    gravity_noise_std: float = quantity("acceleration")
    velocity_noise_std: float = quantity("velocity")
    angular_velocity_noise_std: float = quantity("angular_velocity")
    joint_position_noise_std: float = quantity("angle")
    joint_velocity_noise_std: float = quantity("angular_velocity")
    rotor_speed_noise_std: float = quantity("angular_velocity")
    joint_torque_noise_std: float = quantity("torque")
    gripper_noise_std: float = quantity("length")
    payload_relative_noise_std: float = quantity("length")
    gripper_velocity_noise_std: float = quantity("velocity", default=0.001)
    payload_relative_velocity_noise_std: float = quantity("velocity", default=0.01)

    accelerometer_bias_std: float = quantity("acceleration", default=0.0)
    gyroscope_bias_std: float = quantity("angular_velocity", default=0.0)
    velocity_bias_std: float = quantity("velocity", default=0.0)
    joint_position_bias_std: float = quantity("angle", default=0.0)
    joint_torque_bias_std: float = quantity("torque", default=0.0)
    position_noise_std: float = quantity("length", default=0.005)
    attitude_noise_std: float = quantity("angle", default=0.002)
    observation_delay: float = quantity("time", default=0.0)

    def validate(self) -> None:
        self.imu_position = _vector(self.imu_position, 3, "sensor.imu_position")
        self.imu_orientation = _unit_quaternion(self.imu_orientation, "sensor.imu_orientation")
        for name, value in vars(self).items():
            if name.endswith("_std"):
                _non_negative(f"sensor.{name}", value)
        _non_negative("sensor.observation_delay", self.observation_delay)
        if self.gravity_channel not in ("gravity_direction", "specific_force"):
            raise ValueError("sensor.gravity_channel is invalid")
