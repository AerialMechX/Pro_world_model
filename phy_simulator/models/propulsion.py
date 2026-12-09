'Propulsion: battery, ESC, brushless motor, propeller, and rotor wrench.'

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config.system import SystemParameters
from ..math3d import FloatArray, clip, cross3, smoothstep

__all__ = ["ElectricalState", "PropulsionModel", "RotorWrench"]

_ROTOR_AXIS = np.asarray([0.0, 0.0, 1.0])

@dataclass(frozen=True)
class ElectricalState:
    duty: FloatArray
    bus_voltage: float
    motor_current: FloatArray
    battery_current: float
    shaft_torque: FloatArray

@dataclass(frozen=True)
class RotorWrench:
    thrusts: FloatArray
    force_body: FloatArray
    torque_body: FloatArray
    ground_effect_gain: FloatArray

class PropulsionModel:
    """Stateless propulsion physics bound to one parameter set."""

    def __init__(self, parameters: SystemParameters) -> None:
        self.parameters = parameters
        propulsion = parameters.propulsion
        motor = propulsion.motor
        self._k_e = motor.back_emf_constant
        self._k_t = motor.torque_constant
        self._resistance = float(motor.winding_resistance)
        self._friction = motor.friction_torque
        self._friction_speed = float(motor.friction_smoothing_speed)
        self._inertia = propulsion.rotor_inertia
        ratio = parameters.air_density_ratio
        self._k_thrust = propulsion.thrust_coefficients(ratio)
        self._k_torque = propulsion.torque_coefficients(ratio)
        self._positions = np.asarray(propulsion.rotor_positions, dtype=np.float64)
        self._directions = np.asarray(propulsion.spin_directions, dtype=np.float64)
        self._drag = float(propulsion.propeller.rotor_drag_coefficient)

    def duty_from_throttle(self, throttle: FloatArray) -> FloatArray:
        idle = float(self.parameters.propulsion.esc.idle_duty)
        return idle + (1.0 - idle) * clip(np.asarray(throttle, dtype=np.float64), 0.0, 1.0)

    def _clamp(self, current: FloatArray) -> FloatArray:
        esc = self.parameters.propulsion.esc
        limit = float(esc.current_limit)
        lower = -limit if esc.active_braking else 0.0
        return clip(current, lower, limit)

    def electrical(self, duty: FloatArray, rotor_speed: FloatArray) -> ElectricalState:
        """Solve motor currents and bus voltage for the given duty and speeds."""
        battery = self.parameters.propulsion.battery
        open_circuit = float(battery.open_circuit_voltage)
        battery_resistance = float(battery.internal_resistance)
        duty = np.asarray(duty, dtype=np.float64)
        speed = np.asarray(rotor_speed, dtype=np.float64)
        back_emf = self._k_e * speed

        denominator = 1.0 + battery_resistance * float(duty @ duty) / self._resistance
        voltage = (
            open_circuit + battery_resistance * float(duty @ back_emf) / self._resistance
        ) / denominator
        voltage = max(voltage, 0.0)
        raw = (duty * voltage - back_emf) / self._resistance
        current = self._clamp(raw)
        if not np.array_equal(current, raw):

            limit = float(self.parameters.propulsion.esc.current_limit)
            lower_current = -limit if self.parameters.propulsion.esc.active_braking else 0.0
            for _ in range(8):
                raw = (duty * voltage - back_emf) / self._resistance
                free = (raw > lower_current) & (raw < limit)
                bounded = np.where(free, 0.0, clip(raw, lower_current, limit))
                voltage = max(0.0, (open_circuit - battery_resistance * float(duty @ bounded)
                    + battery_resistance / self._resistance * float(duty[free] @ back_emf[free])) /
                    (1 + battery_resistance / self._resistance * float(duty[free] @ duty[free])))
                current = self._clamp((duty * voltage - back_emf) / self._resistance)
                if abs(voltage + battery_resistance * float(duty @ current) - open_circuit) < 1e-11:
                    break
            else:

                low, high = 0.0, open_circuit + battery_resistance * float(np.sum(duty)) * limit
                for _ in range(44):
                    voltage = (low + high) / 2
                    current = self._clamp((duty * voltage - back_emf) / self._resistance)
                    if voltage + battery_resistance * float(duty @ current) > open_circuit:
                        high = voltage
                    else:
                        low = voltage
        friction = self._friction * np.tanh(speed / self._friction_speed)
        shaft = self._k_t * current - friction
        return ElectricalState(duty, voltage, current, float(duty @ current), shaft)

    def rotor_acceleration(self, electrical: ElectricalState, rotor_speed: FloatArray) -> FloatArray:
        speed = np.asarray(rotor_speed, dtype=np.float64)
        acceleration = (electrical.shaft_torque - self._k_torque * speed * speed) / self._inertia

        return np.where((speed <= 0.0) & (acceleration < 0.0), 0.0, acceleration)

    def ground_effect_gain(self, rotor_heights: FloatArray) -> FloatArray:
        """``1 / (1 - (R / 4h)^2)``, clamped and tapered to exactly 1 at altitude."""
        ground = self.parameters.ground
        if not (ground.enabled and ground.ground_effect_enabled):
            return np.ones(4, dtype=np.float64)
        radius = self.parameters.propulsion.propeller.radius
        cutoff = float(ground.ground_effect_cutoff_radii) * radius
        height = np.asarray(rotor_heights, dtype=np.float64) - float(ground.height)

        safe = np.maximum(height, 0.30 * radius)
        taper = (safe - 2.0 * radius) / max(cutoff - 2.0 * radius, 1.0e-9)
        if (taper >= 1.0).all():

            return np.ones(4, dtype=np.float64)
        ratio = radius / (4.0 * safe)
        raw = clip(1.0 / np.maximum(1.0 - ratio * ratio, 1.0e-3), 1.0,
                   float(ground.maximum_ground_effect_gain))
        window = 1.0 - smoothstep(taper)
        return 1.0 + (raw - 1.0) * window

    def wrench(
        self,
        *,
        rotor_speed: FloatArray,
        shaft_torque: FloatArray,
        angular_velocity_body: FloatArray,
        air_velocity_body: FloatArray,
        rotor_heights: FloatArray,
    ) -> RotorWrench:
        """Rotor-group force and torque on the airframe, in body axes."""
        speed = np.asarray(rotor_speed, dtype=np.float64)
        gain = self.ground_effect_gain(rotor_heights)
        thrusts = self._k_thrust * speed * speed * gain
        forces = np.zeros((4, 3), dtype=np.float64)
        forces[:, 2] = thrusts
        if self._drag > 0.0:
            in_plane = air_velocity_body - _ROTOR_AXIS * float(air_velocity_body[2])
            forces -= np.outer(self._drag * speed, in_plane)
        force_body = forces.sum(axis=0)

        positions = self._positions
        moments = np.empty((4, 3), dtype=np.float64)
        moments[:, 0] = positions[:, 1] * forces[:, 2] - positions[:, 2] * forces[:, 1]
        moments[:, 1] = positions[:, 2] * forces[:, 0] - positions[:, 0] * forces[:, 2]
        moments[:, 2] = positions[:, 0] * forces[:, 1] - positions[:, 1] * forces[:, 0]
        torque_body = moments.sum(axis=0)
        torque_body[2] -= float(self._directions @ shaft_torque)
        momentum = self._inertia * float(self._directions @ speed)
        if momentum != 0.0:
            torque_body = torque_body - cross3(angular_velocity_body, _ROTOR_AXIS * momentum)
        return RotorWrench(thrusts, force_body, torque_body, gain)

    def speed_for_thrust(self, thrust: FloatArray) -> FloatArray:
        return np.sqrt(np.maximum(np.asarray(thrust, dtype=np.float64), 0.0) / self._k_thrust)

    def throttle_for_speed(self, speed: FloatArray, bus_voltage: float) -> FloatArray:
        'Steady-state throttle that holds each rotor at ``speed``.'
        speed = np.maximum(np.asarray(speed, dtype=np.float64), 0.0)
        torque = self._k_torque * speed * speed + self._friction * np.tanh(speed / self._friction_speed)
        current = torque / self._k_t
        motor_voltage = self._k_e * speed + self._resistance * current
        duty = motor_voltage / max(float(bus_voltage), 1.0e-6)
        idle = float(self.parameters.propulsion.esc.idle_duty)
        return clip((duty - idle) / (1.0 - idle), 0.0, 1.0)

    def hover_state(self, mass: float) -> tuple[FloatArray, FloatArray, float]:
        """Rotor speed, throttle, and bus voltage that hold ``mass`` in level hover."""
        gravity = float(self.parameters.simulation.gravity)

        speed = self.speed_for_thrust(np.full(4, mass * gravity / 4.0))
        voltage = float(self.parameters.propulsion.battery.open_circuit_voltage)
        throttle = np.zeros(4)

        for _ in range(200):
            throttle = self.throttle_for_speed(speed, voltage)
            updated = self.electrical(self.duty_from_throttle(throttle), speed).bus_voltage
            if abs(updated - voltage) < 1.0e-12:
                break
            voltage = updated
        return speed, throttle, voltage

    def time_constant(self, speed: float) -> float:
        """Linearized spin-up time constant at ``speed``."""
        damping = self._k_t * self._k_e / self._resistance + 2.0 * float(np.mean(self._k_torque)) * float(speed)
        return self._inertia / damping
