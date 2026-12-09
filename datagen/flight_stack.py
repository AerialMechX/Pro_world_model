'Configurable PX4-style rate loop for collection, independent of the plant.'
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

from phy_simulator.models import PropulsionModel
from phy_simulator.state import Action

RATE_ACTION_NAMES = ("body_rate_command_x", "body_rate_command_y", "body_rate_command_z",
                     "collective_thrust_command", "joint_1_command", "joint_2_command", "gripper_command")

@dataclass(frozen=True)
class FlightStackConfig:

    rate_p: tuple = (0.15, 0.15, 0.20)
    rate_i: tuple = (0.20, 0.20, 0.10)
    rate_d: tuple = (0.003, 0.003, 0.0)
    rate_ff: tuple = (0.0, 0.0, 0.0)
    integral_limit: tuple = (0.30, 0.30, 0.30)
    rate_limit_radps: tuple = (3.84, 3.84, 3.49)
    gyro_cutoff_hz: float = 30.0
    derivative_cutoff_hz: float = 15.0
    command_delay_s: float = 0.006

    gain_scale_range: tuple = (0.85, 1.15)
    rate_exploration_radps: float = 0.30
    thrust_exploration_fraction: float = 0.06  # fraction of nominal weight

    sensor_rates_hz: tuple = (500, 50, 20, 100, 20, 20)
    sensor_delays_s: tuple = (0.002, 0.020, 0.004, 0.010, 0.010, 0.060)
    sensor_dropout_probability: tuple = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    gyro_bias_walk_std: float = 0.0002  # (rad/s)/sqrt(s), provisional
    accel_bias_walk_std: float = 0.002  # (m/s^2)/sqrt(s), provisional
    odometry_position_walk_std: float = 0.002  # m/sqrt(s), provisional

    yaw_torque_cutoff_hz: float = 0.0

    yaw_gain_scale_range: tuple = (1.0, 1.0)

    thrust_calibration: str = "open_circuit"

    sensor_rate_choices_hz: tuple = ()

    def __post_init__(self):
        for name in ("rate_p", "rate_i", "rate_d", "rate_ff", "integral_limit", "rate_limit_radps"):
            values = np.asarray(getattr(self, name), dtype=float)
            if values.shape != (3,) or not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"flight_stack.{name} must contain three finite nonnegative values")
        if np.any(np.asarray(self.rate_limit_radps) <= 0):
            raise ValueError("rate limits must be positive")
        for name in ("gyro_cutoff_hz", "derivative_cutoff_hz", "command_delay_s", "rate_exploration_radps",
                     "thrust_exploration_fraction", "gyro_bias_walk_std", "accel_bias_walk_std",
                     "odometry_position_walk_std"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"flight_stack.{name} must be finite and nonnegative")
        lo_hi = np.asarray(self.gain_scale_range, dtype=float)
        if lo_hi.shape != (2,) or not np.isfinite(lo_hi).all() or not 0 < lo_hi[0] <= lo_hi[1]:
            raise ValueError("gain_scale_range must be ordered and positive")
        for name in ("sensor_rates_hz", "sensor_delays_s", "sensor_dropout_probability"):
            values = np.asarray(getattr(self, name), dtype=float)
            if values.shape != (6,) or not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"flight_stack.{name} must contain six finite nonnegative values")
        if np.any(np.asarray(self.sensor_rates_hz) <= 0):
            raise ValueError("sensor rates must be positive")
        if np.any(np.asarray(self.sensor_dropout_probability) >= 1):
            raise ValueError("sensor dropout probabilities must be below one")
        yaw_scale = np.asarray(self.yaw_gain_scale_range, dtype=float)
        if yaw_scale.shape != (2,) or not np.isfinite(yaw_scale).all() or not 0 < yaw_scale[0] <= yaw_scale[1]:
            raise ValueError("yaw_gain_scale_range must be ordered and positive")
        if not np.isfinite(self.yaw_torque_cutoff_hz) or self.yaw_torque_cutoff_hz < 0:
            raise ValueError("flight_stack.yaw_torque_cutoff_hz must be finite and nonnegative")
        if self.thrust_calibration not in ("open_circuit", "hover_load"):
            raise ValueError("flight_stack.thrust_calibration must be open_circuit or hover_load")
        choices = tuple(self.sensor_rate_choices_hz or ())
        if choices and (len(choices) != 6 or any(c is not None and (not len(c) or min(c) <= 0) for c in choices)):
            raise ValueError("flight_stack.sensor_rate_choices_hz must be six entries: null or a list of positive rates")

    def check_rates(self, physics_hz):
        choices = [c for c in (self.sensor_rate_choices_hz or ()) if c is not None]
        for rate in [*self.sensor_rates_hz, *(r for c in choices for r in c)]:
            if rate > physics_hz or not np.isclose(physics_hz / rate, round(physics_hz / rate)):
                raise ValueError("each sensor rate must divide physics_hz")
        if max(self.gyro_cutoff_hz, self.derivative_cutoff_hz) >= min(physics_hz, self.sensor_rates_hz[0]) / 2:
            raise ValueError("rate-loop filter cutoffs must be below the IMU Nyquist frequency")

@dataclass
class RateThrustCommand:
    values: np.ndarray

    def __post_init__(self):
        self.values = np.asarray(self.values, dtype=float).copy()
        if self.values.shape != (7,) or not np.isfinite(self.values).all():
            raise ValueError("rate/thrust command must be a finite seven-vector")

    def as_vector(self):
        return self.values.copy()

def px4_rates_setpoint(command, normalized_thrust):
    'FLU rad/s and calibrated normalized thrust -> PX4 FRD message fields.'
    values = np.asarray(command, dtype=float)
    if values.shape not in ((4,), (7,)) or not np.isfinite(values).all():
        raise ValueError("command must contain four or seven finite values")
    if not np.isfinite(normalized_thrust) or not 0 <= normalized_thrust <= 1:
        raise ValueError("normalized thrust must be in [0,1]")
    return {"roll": float(values[0]), "pitch": float(-values[1]), "yaw": float(-values[2]),
            "thrust_body": [0.0, 0.0, -float(normalized_thrust)]}

class RateController:
    def __init__(self, nominal, config: FlightStackConfig, dt: float, seed: int = 0):
        self.config, self.dt = config, float(dt)
        self.propulsion = PropulsionModel(nominal)
        prop = nominal.propulsion
        self.k_thrust = prop.thrust_coefficients(nominal.air_density_ratio)
        self.voltage = (self.hover_voltage(nominal, self.k_thrust) if config.thrust_calibration == "hover_load"
                        else float(prop.battery.open_circuit_voltage))
        self.max_thrust = self.k_thrust * prop.steady_state_speed(1., self.voltage, nominal.air_density_ratio)**2
        self.min_thrust = self.k_thrust * prop.steady_state_speed(
            float(prop.esc.idle_duty), self.voltage, nominal.air_density_ratio)**2
        self.total_max_thrust = float(self.max_thrust.sum())
        position = np.asarray(prop.rotor_positions)
        allocation = np.vstack((np.ones(4), position[:, 1], -position[:, 0],
                               -np.asarray(prop.spin_directions) * prop.torque_coefficients(nominal.air_density_ratio)
                               / self.k_thrust))
        inverse = np.linalg.inv(allocation)

        scale = max(np.linalg.norm(inverse[:, 1]) / np.sqrt(2),
                    np.linalg.norm(inverse[:, 2]) / np.sqrt(2))
        self.mix = inverse.copy()
        self.mix[:, 0] /= np.mean(np.abs(inverse[:, 0]))
        self.mix[:, 1:3] /= scale
        self.mix[:, 3] /= np.max(np.abs(inverse[:, 3]))
        self.unmix = np.linalg.inv(self.mix)
        self.gain_scale = float(np.random.default_rng(seed).uniform(*config.gain_scale_range))

        yaw = float(np.random.default_rng([seed, 811]).uniform(*config.yaw_gain_scale_range))
        self.axis_scale = np.array([1., 1., yaw])
        self.reset(np.zeros(3), np.r_[np.zeros(3), nominal.dry_mass * float(nominal.simulation.gravity),
                                           nominal.arm.home_position, 0.])

    @staticmethod
    def hover_voltage(nominal, k_thrust):
        """Bus voltage of the nominal vehicle in hover: open-circuit voltage less the battery's IR drop at the
        hover current (motor power balance V I_bus = sum V_motor I_motor, lossless ESC)."""
        prop, motor, battery = nominal.propulsion, nominal.propulsion.motor, nominal.propulsion.battery
        weight = nominal.dry_mass * float(nominal.simulation.gravity)
        speed = np.sqrt(weight / 4. / np.asarray(k_thrust))
        torque = prop.torque_coefficients(nominal.air_density_ratio) * speed ** 2 + motor.friction_torque
        current = torque / motor.torque_constant
        power = float(np.sum((motor.back_emf_constant * speed + motor.winding_resistance * current) * current))
        voltage = float(battery.open_circuit_voltage)
        for _ in range(20):
            voltage = float(battery.open_circuit_voltage) - float(battery.internal_resistance) * power / voltage
        return voltage

    def reset(self, measured_rate, initial_command):
        self.integral = np.zeros(3)
        self.yaw_torque = 0.
        self.filtered_rate = np.asarray(measured_rate, dtype=float).copy()
        self.derivative = np.zeros(3)
        self.applied_command = self.bound(initial_command)
        self.queue = deque()
        self.last_torque = np.zeros(3)
        self.last_achieved_torque = np.zeros(3)

    def bound(self, command):
        result = RateThrustCommand(command).as_vector()
        result[:3] = np.clip(result[:3], -np.asarray(self.config.rate_limit_radps), self.config.rate_limit_radps)
        result[3] = np.clip(result[3], 0., self.total_max_thrust)
        result[6] = np.clip(result[6], -1., 1.)
        return result

    def submit(self, command, time):
        self.queue.append((float(time) + self.config.command_delay_s, self.bound(command)))

    @staticmethod
    def _filter(previous, value, cutoff, dt):
        alpha = 1. - np.exp(-2. * np.pi * cutoff * dt) if cutoff > 0 else 1.
        return previous + alpha * (value - previous)

    def update(self, measured_rate, time):
        while self.queue and self.queue[0][0] <= time + 1e-10:
            self.applied_command = self.queue.popleft()[1]
        c, dt = self.config, self.dt
        previous = self.filtered_rate.copy()
        self.filtered_rate = self._filter(previous, np.asarray(measured_rate), c.gyro_cutoff_hz, dt)
        self.derivative = self._filter(self.derivative, (self.filtered_rate - previous) / dt,
                                       c.derivative_cutoff_hz, dt)
        error = self.applied_command[:3] - self.filtered_rate
        torque = (self.gain_scale * self.axis_scale * np.asarray(c.rate_p) * error + self.integral
                  - self.gain_scale * self.axis_scale * np.asarray(c.rate_d) * self.derivative
                  + np.asarray(c.rate_ff) * self.applied_command[:3])
        if c.yaw_torque_cutoff_hz > 0:

            self.yaw_torque = self._filter(self.yaw_torque, torque[2], c.yaw_torque_cutoff_hz, dt)
            torque[2] = self.yaw_torque
        collective = self.applied_command[3] / self.total_max_thrust

        from .controllers import GeometricController
        lower = self.min_thrust / self.max_thrust
        upper = np.ones(4)
        mixed = np.clip(self.mix[:, 0] * collective, lower, upper)
        rp = self.mix[:, 1:3] @ torque[:2]
        mixed += GeometricController._largest_scale(mixed, rp, lower, upper) * rp
        yaw = self.mix[:, 3] * torque[2]
        mixed += GeometricController._largest_scale(mixed, yaw, lower, upper) * yaw
        mixed = np.clip(mixed, lower, upper)
        achieved = (self.unmix @ mixed)[1:]

        blocked = (torque - achieved) * error > 1e-10
        integral_error = np.where(blocked, 0., error)
        attenuation = np.maximum(0., 1. - (integral_error / np.deg2rad(400.))**2)
        self.integral = np.clip(self.integral + self.gain_scale * self.axis_scale * np.asarray(c.rate_i) * integral_error
                                * attenuation * dt,
                                -np.asarray(c.integral_limit), c.integral_limit)
        self.last_torque, self.last_achieved_torque = torque, achieved
        speed = np.sqrt(mixed * self.max_thrust / self.k_thrust)
        throttle = self.propulsion.throttle_for_speed(speed, self.voltage)
        return Action(throttle, self.applied_command[4:6], self.applied_command[6])

    def metadata(self):
        return {"model": "px4_style_pid_v1", "firmware_equivalent": False,
                "pid_reference": "PX4 v1.16 RateControl", "gain_scale": self.gain_scale,
                "yaw_gain_scale": float(self.axis_scale[2]),
                "settings": asdict(self.config), "allocation": "normalized prioritized approximation",
                "motor_calibration": f"nominal steady-state electrical inverse at {self.voltage:.3f} V "
                                     f"({self.config.thrust_calibration})",
                "thrust_unit": "N in dataset; hardware PX4 message requires calibrated normalized thrust"}
