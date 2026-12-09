'Geared smart-servo model for the arm joints (Dynamixel-class).'

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from ..config.hardware import ArmParameters
from ..math3d import FloatArray, clip

__all__ = ["ServoBus", "ServoModel", "ServoOutput"]

@dataclass(frozen=True)
class ServoOutput:
    joint_torque: FloatArray
    motor_torque: FloatArray
    friction_torque: FloatArray
    end_stop_torque: FloatArray
    current: FloatArray
    pwm: FloatArray

class ServoModel:
    """Stateless per-joint servo physics for both joints."""

    def __init__(self, arm: ArmParameters) -> None:
        servos = [joint.servo for joint in arm.joints]
        self.modes = tuple(servo.control_mode for servo in servos)

        def values(name: str) -> FloatArray:
            return np.asarray([float(getattr(servo, name)) for servo in servos])

        self.stall_torque = values("stall_torque")
        self.slope = np.asarray([servo.speed_torque_slope for servo in servos])
        self.torque_constant = np.asarray([servo.torque_constant for servo in servos])
        self.current_limit = values("current_limit")
        self.kp = values("position_p_gain")
        self.kd = values("position_d_gain")
        self.ki = values("position_i_gain")
        self.viscous = values("viscous_friction")
        self.coulomb = values("coulomb_friction")
        self.smoothing = values("friction_smoothing_velocity")
        self.profile_velocity = values("profile_velocity")
        self.profile_acceleration = values("profile_acceleration")
        self.reflected_inertia = np.asarray([servo.reflected_inertia for servo in servos])
        self.lower = arm.lower_limits
        self.upper = arm.upper_limits
        self.stop_stiffness = np.asarray([float(joint.end_stop_stiffness) for joint in arm.joints])
        self.stop_damping = np.asarray([float(joint.end_stop_damping) for joint in arm.joints])
        self.stop_transition = np.asarray([float(joint.end_stop_transition) for joint in arm.joints])
        self.position_mask = np.asarray([mode == "position" for mode in self.modes])

    def clamp_goal(self, goal: FloatArray) -> FloatArray:
        """Clamp goals the way firmware does: positions to limits, currents to the limit."""
        goal = np.asarray(goal, dtype=np.float64)
        return np.where(
            self.position_mask,
            clip(goal, self.lower, self.upper),
            clip(goal, -self.current_limit, self.current_limit),
        )

    def output(
        self,
        joint_position: FloatArray,
        joint_velocity: FloatArray,
        goal: FloatArray,
        reference: FloatArray,
        integral: FloatArray,
    ) -> ServoOutput:
        """Joint torque for the current state; evaluated inside every integrator stage."""
        q = np.asarray(joint_position, dtype=np.float64)
        qd = np.asarray(joint_velocity, dtype=np.float64)

        demand = self.kp * (reference - q) - self.kd * qd + self.ki * integral
        pwm_position = clip(demand / self.stall_torque, -1.0, 1.0)
        torque_position = self.stall_torque * pwm_position - self.slope * qd

        requested_current = clip(goal, -self.current_limit, self.current_limit)
        torque_current = clip(
            self.torque_constant * requested_current,
            -self.stall_torque - self.slope * qd,
            self.stall_torque - self.slope * qd,
        )
        motor = np.where(self.position_mask, torque_position, torque_current)
        torque_limit = self.torque_constant * self.current_limit
        motor = clip(motor, -torque_limit, torque_limit)
        pwm = (motor + self.slope * qd) / self.stall_torque

        friction = -self.viscous * qd - self.coulomb * np.tanh(qd / self.smoothing)

        penetration_low = np.maximum(self.lower - q, 0.0)
        penetration_high = np.maximum(q - self.upper, 0.0)
        def engagement(penetration):
            fraction = clip(penetration / self.stop_transition, 0.0, 1.0)
            return fraction**2 * (3.0 - 2.0 * fraction)
        stop = (np.maximum(0.0, self.stop_stiffness * penetration_low - self.stop_damping * qd * engagement(penetration_low))
                - np.maximum(0.0, self.stop_stiffness * penetration_high + self.stop_damping * qd * engagement(penetration_high)))
        return ServoOutput(
            motor + friction + stop, motor, friction, stop, motor / self.torque_constant, pwm
        )

    def advance_reference(
        self, reference: FloatArray, velocity: FloatArray, goal: FloatArray, dt: float
    ) -> tuple[FloatArray, FloatArray]:
        """Move the profile reference toward the goal under velocity/acceleration limits."""
        reference = np.array(reference, dtype=np.float64, copy=True)
        velocity = np.array(velocity, dtype=np.float64, copy=True)
        for joint in range(2):
            if not self.position_mask[joint]:
                reference[joint], velocity[joint] = goal[joint], 0.0
                continue
            limit_v = self.profile_velocity[joint]
            limit_a = self.profile_acceleration[joint]
            if limit_v <= 0.0 and limit_a <= 0.0:
                reference[joint], velocity[joint] = goal[joint], 0.0
                continue
            error = float(goal[joint] - reference[joint])
            wanted = abs(error) / dt
            if limit_v > 0.0:
                wanted = min(wanted, limit_v)
            if limit_a > 0.0:
                wanted = min(wanted, float(np.sqrt(2.0 * limit_a * abs(error))))
            wanted *= np.sign(error)
            change = wanted - velocity[joint]
            if limit_a > 0.0:
                change = float(clip(change, -limit_a * dt, limit_a * dt))
            velocity[joint] += change
            step = velocity[joint] * dt
            if abs(step) >= abs(error):
                reference[joint], velocity[joint] = goal[joint], 0.0
            else:
                reference[joint] += step
        return reference, velocity

    def advance_integral(
        self, integral: FloatArray, reference: FloatArray, joint_position: FloatArray, dt: float
    ) -> FloatArray:
        updated = np.asarray(integral, dtype=np.float64) + (reference - joint_position) * dt
        with np.errstate(divide="ignore", invalid="ignore"):
            bound = np.where(self.ki > 0.0, self.stall_torque / self.ki, 0.0)
        return np.where(self.position_mask, clip(updated, -bound, bound), 0.0)

class ServoBus:
    """Sample-and-hold of servo goals at the bus rate, with transport latency."""

    def __init__(self, arm: ArmParameters) -> None:
        self.periods = np.asarray([1.0 / float(joint.servo.bus_rate) for joint in arm.joints])
        self.latencies = np.asarray([float(joint.servo.command_latency) for joint in arm.joints])
        self._next = np.zeros(2)
        self._pending: list[deque] = [deque(), deque()]
        self._latched = np.zeros(2)

    def reset(self, goal: FloatArray, time: float = 0.0) -> None:
        self._next = np.full(2, float(time))
        self._pending = [deque(), deque()]
        self._latched = np.array(goal, dtype=np.float64, copy=True)

    def update(self, requested: FloatArray, time: float) -> FloatArray:
        """Return the goal the servo is acting on at ``time``."""
        tolerance = 1.0e-9
        for joint in range(2):
            if time + tolerance >= self._next[joint]:
                self._pending[joint].append((time + self.latencies[joint], float(requested[joint])))
                while self._next[joint] <= time + tolerance:
                    self._next[joint] += self.periods[joint]
            queue = self._pending[joint]
            while queue and queue[0][0] <= time + tolerance:
                self._latched[joint] = queue.popleft()[1]
        return self._latched.copy()
