'Continuous-state integrators.'

from __future__ import annotations

import copy
from typing import Protocol

import numpy as np

from ..math3d import FloatArray, integrate_body_quaternion, quaternion_multiply, normalize_quaternion
from ..models.multibody import CoupledDynamics, DynamicsResult
from ..state import AerialManipulatorState

__all__ = ["Integrator", "RungeKutta4", "SemiImplicitEuler", "make_integrator"]

class Integrator(Protocol):
    name: str

    def step(
        self,
        state: AerialManipulatorState,
        dynamics: CoupledDynamics,
        dt: float,
        *,
        duty: FloatArray,
        check_condition: bool = True,
    ) -> DynamicsResult:
        ...

class SemiImplicitEuler:
    """Velocity first, then position; one dynamics evaluation per step."""

    name = "semi_implicit"

    def step(self, state, dynamics, dt, *, duty, check_condition=True):
        result = dynamics.evaluate(state, duty, check_condition=check_condition)
        acceleration = result.generalized_acceleration
        previous_omega = state.angular_velocity_body
        state.linear_velocity_world = state.linear_velocity_world + acceleration[:3] * dt
        state.angular_velocity_body = state.angular_velocity_body + acceleration[3:6] * dt
        if dynamics.parameters.arm.enabled:
            state.joint_velocity = state.joint_velocity + acceleration[6:8] * dt
            state.joint_position = state.joint_position + state.joint_velocity * dt
        state.rotor_speed = np.maximum(state.rotor_speed + result.rotor_acceleration * dt, 0.0)
        state.position_world = state.position_world + state.linear_velocity_world * dt
        state.quaternion_wxyz = integrate_body_quaternion(
            state.quaternion_wxyz, 0.5 * (previous_omega + state.angular_velocity_body), dt
        )
        return result

class RungeKutta4:
    'Classical RK4 on position, quaternion, velocity, joints, and rotors.'

    name = "rk4"

    @staticmethod
    def _shifted(base: AerialManipulatorState, rates: tuple, duration: float) -> AerialManipulatorState:
        velocity, quaternion_rate, joint_rate, acceleration, rotor_acceleration = rates

        work = copy.copy(base)
        work.position_world = base.position_world + velocity * duration
        work.quaternion_wxyz = normalize_quaternion(base.quaternion_wxyz + quaternion_rate * duration)
        work.linear_velocity_world = base.linear_velocity_world + acceleration[:3] * duration
        work.angular_velocity_body = base.angular_velocity_body + acceleration[3:6] * duration
        work.joint_position = base.joint_position + joint_rate * duration
        work.joint_velocity = base.joint_velocity + acceleration[6:8] * duration
        work.rotor_speed = np.maximum(base.rotor_speed + rotor_acceleration * duration, 0.0)
        return work

    def step(self, state, dynamics, dt, *, duty, check_condition=True):
        base = copy.copy(state)
        stages: list[tuple] = []
        first: DynamicsResult | None = None
        for index, fraction in enumerate((0.0, 0.5, 0.5, 1.0)):
            work = base if index == 0 else self._shifted(base, stages[-1], fraction * dt)
            result = dynamics.evaluate(work, duty, check_condition=check_condition and index == 0)
            if first is None:
                first = result
            stages.append((
                work.linear_velocity_world,
                .5 * quaternion_multiply(work.quaternion_wxyz, np.r_[0., work.angular_velocity_body]),
                work.joint_velocity,
                result.generalized_acceleration, result.rotor_acceleration,
            ))

        def combine(position: int) -> FloatArray:
            return (stages[0][position] + 2.0 * stages[1][position]
                    + 2.0 * stages[2][position] + stages[3][position]) / 6.0

        acceleration = combine(3)
        state.position_world = base.position_world + combine(0) * dt
        state.quaternion_wxyz = normalize_quaternion(base.quaternion_wxyz + combine(1) * dt)
        state.linear_velocity_world = base.linear_velocity_world + acceleration[:3] * dt
        state.angular_velocity_body = base.angular_velocity_body + acceleration[3:6] * dt
        if dynamics.parameters.arm.enabled:
            state.joint_position = base.joint_position + combine(2) * dt
            state.joint_velocity = base.joint_velocity + acceleration[6:8] * dt
        state.rotor_speed = np.maximum(base.rotor_speed + combine(4) * dt, 0.0)
        assert first is not None
        return first

_INTEGRATORS = {SemiImplicitEuler.name: SemiImplicitEuler, RungeKutta4.name: RungeKutta4}

def make_integrator(name: str) -> Integrator:
    try:
        return _INTEGRATORS[name]()
    except KeyError as error:
        raise ValueError(f"unknown integrator {name!r}; choose from {sorted(_INTEGRATORS)}") from error
