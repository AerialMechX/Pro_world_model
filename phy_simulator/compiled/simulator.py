"``CompiledAerialManipulatorSimulator``: the reference's public API on the kernels."

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..config.system import SystemParameters
from ..math3d import FloatArray
from ..models.multibody import AttachmentImpulseResult
from ..sim.simulator import AerialManipulatorSimulator
from ..state import Action, StepInfo
from . import layout as L
from .errors import raise_for
from .kernels.integrators import RATE_SIZE
from .kernels.multibody import W_NATIVE, make_workspace
from .normals import NormalBuffer
from .pack import make_memory, pack_parameters, state_from_vector, state_to_vector
from .step import MAX_SENSOR_DRAWS, raw_observation, sample_observation, step as step_kernel

__all__ = ["CompiledAerialManipulatorSimulator", "info_to_step_info", "make_scratch"]

_SENSOR_INDEX, _GUST_INDEX, _LOG_INDEX = 7, 8, 10

def make_scratch() -> tuple:
    """``(ws, work, rates, first, other, end)`` for :func:`step.step`."""
    return (make_workspace(), np.zeros(L.S_SIZE), np.zeros((4, RATE_SIZE)), np.zeros(L.R_SIZE),
            np.zeros(L.R_SIZE), np.zeros(L.R_SIZE))

def info_to_step_info(info: np.ndarray) -> StepInfo:
    """A ``StepInfo`` with the reference's field types from a packed info vector."""
    def take(offset: int, size: int) -> FloatArray:
        return np.array(info[offset:offset + size], dtype=np.float64)

    def action(offset: int) -> Action:
        result = Action.__new__(Action)
        result.throttle = take(offset, 4)
        result.joint_commands = take(offset + 4, 2)
        result.gripper_command = float(info[offset + 6])
        return result

    return StepInfo(
        requested_action=action(L.I_REQUESTED), applied_action=action(L.I_APPLIED),
        generalized_acceleration=take(L.I_GEN_ACC, 8),
        payload_linear_acceleration_world=take(L.I_PL_LIN_ACC, 3),
        payload_angular_acceleration_world=take(L.I_PL_ANG_ACC, 3),
        rotor_acceleration=take(L.I_ROTOR_ACC, 4), rotor_thrusts=take(L.I_THRUSTS, 4),
        force_world=take(L.I_FORCE_WORLD, 3), torque_body=take(L.I_TORQUE_BODY, 3),
        esc_duty=take(L.I_DUTY, 4), motor_current=take(L.I_MOTOR_CURRENT, 4),
        bus_voltage=float(info[L.I_BUS_VOLTAGE]), battery_current=float(info[L.I_BATTERY_CURRENT]),
        servo_current=take(L.I_SERVO_CURRENT, 2), servo_pwm=take(L.I_SERVO_PWM, 2),
        servo_motor_torque=take(L.I_SERVO_MOTOR_TORQUE, 2), joint_friction_torque=take(L.I_FRICTION, 2),
        joint_end_stop_torque=take(L.I_END_STOP, 2), gripper_acceleration=float(info[L.I_GRIP_ACC]),
        grasp_event=bool(info[L.I_GRASP_EVENT]), release_event=bool(info[L.I_RELEASE_EVENT]),
        slip_event=bool(info[L.I_SLIP_EVENT]), vehicle_contact_force=float(info[L.I_VEHICLE_FORCE]),
        gripper_contact_force=float(info[L.I_GRIPPER_FORCE]), holding_force=float(info[L.I_HOLD_FORCE]),
        holding_torque=float(info[L.I_HOLD_TORQUE]), mass_matrix_condition=float(info[L.I_CONDITION]),
    )

class CompiledAerialManipulatorSimulator(AerialManipulatorSimulator):
    """Coupled quadrotor / arm / gripper / payload simulator on compiled kernels."""

    backend = "numba"

    def __init__(self, parameters: SystemParameters | None = None, *, seed: int = 0) -> None:
        self._scratch = make_scratch()
        self._info = np.zeros(L.I_SIZE)
        self._vector = np.zeros(L.S_SIZE)
        self._sensor_buffer: NormalBuffer | None = None
        self._gust_buffer: NormalBuffer | None = None
        super().__init__(parameters, seed=seed)

    def _new_streams(self) -> None:
        self._sensor_buffer = NormalBuffer(self.sensor_rng)
        self._gust_buffer = NormalBuffer(self.rng)
        self._sensor_cursor = 0
        self._gust_cursor = 0

    def reset(self, state=None, *, seed: int | None = None) -> FloatArray:
        """Mirrors the reference ``reset``; draws biases and the first sample from the streams."""
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
            self.sensor_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1]))
            self._new_streams()
        elif self._sensor_buffer is None or self._sensor_buffer.generator is not self.sensor_rng \
                or self._gust_buffer.generator is not self.rng:
            self._new_streams()
        parameters = self.parameters
        self.state = state.copy() if state is not None else self.initial_state()
        self.state.time = 0.0
        self.state.gust_velocity_world = np.zeros(3)
        self._substep_index = 0
        if not parameters.arm.enabled:
            self.state.joint_position = np.zeros(2)
            self.state.joint_velocity = np.zeros(2)
            self.state.joint_torque = np.zeros(2)
            self.state.payload_attached = False
        if not parameters.payload.enabled:
            self.state.payload_present = False
            self.state.payload_attached = False
            self.state.gripper_contact = False
            self.state.payload_ground_contact = False
        if self.state.payload_attached:
            self._slave_attached_payload(self.state)

        self._p, self._pi = pack_parameters(parameters)
        self._memory = list(make_memory(self._p, self._pi))
        aux, iaux = self._memory[0], self._memory[1]
        steps = int(self._pi[L.PI_ESC_DELAY_STEPS])
        _, trim = self.static_hover_trim(self.state)
        if steps > 0:
            self._memory[2][:] = trim.throttle
        aux[L.A_BUS_NEXT:L.A_BUS_NEXT + 2] = 0.0
        aux[L.A_BUS_LATCHED:L.A_BUS_LATCHED + 2] = self.state.servo_goal
        self._draw_sensor_biases()
        self.last_attachment_impulse = None
        self._info[:] = 0.0
        self.last_info = self._zero_step_info()
        self._sample_observation()
        return self.observe(noisy=False)

    def _draw_sensor_biases(self) -> None:
        """Mirrors the reference: ``normal(0, sd, size)`` per channel, from the sensor stream."""
        sensor = self.parameters.sensor
        aux = self._memory[0]
        biases = {}
        for name, offset, size, deviation in (
                ("accelerometer", L.A_BIAS_ACCELEROMETER, 3, sensor.accelerometer_bias_std),
                ("gyroscope", L.A_BIAS_GYROSCOPE, 3, sensor.gyroscope_bias_std),
                ("velocity", L.A_BIAS_VELOCITY, 3, sensor.velocity_bias_std),
                ("joint_position", L.A_BIAS_JOINT_POSITION, 2, sensor.joint_position_bias_std),
                ("joint_torque", L.A_BIAS_JOINT_TORQUE, 2, sensor.joint_torque_bias_std)):
            if not sensor.enabled or float(deviation) <= 0.0:
                values = np.zeros(size)
            else:
                values, self._sensor_cursor = self._sensor_buffer.normal(self._sensor_cursor, deviation, size)
            aux[offset:offset + size] = values
            biases[name] = values
        self._sensor_bias = biases

    def _sync_streams(self, sensor_needed: int, gust_needed: int) -> tuple:
        """Refill the buffers if needed and hand the kernels their cursors."""
        iaux = self._memory[1]
        self._sensor_cursor = self._sensor_buffer.ensure(self._sensor_cursor, sensor_needed)
        self._gust_cursor = self._gust_buffer.ensure(self._gust_cursor, gust_needed)
        self._memory[_SENSOR_INDEX] = self._sensor_buffer.values
        self._memory[_GUST_INDEX] = self._gust_buffer.values
        iaux[L.IA_SENSOR_CURSOR] = self._sensor_cursor
        iaux[L.IA_GUST_CURSOR] = self._gust_cursor
        return tuple(self._memory)

    def _store_cursors(self) -> None:
        iaux = self._memory[1]
        self._sensor_cursor = int(iaux[L.IA_SENSOR_CURSOR])
        self._gust_cursor = int(iaux[L.IA_GUST_CURSOR])

    @property
    def random_positions(self) -> tuple[int, int]:
        """Standard normals consumed from ``(sensor_rng, rng)`` since they were seeded."""
        return (self._sensor_buffer.consumed(self._sensor_cursor), self._gust_buffer.consumed(self._gust_cursor))

    def set_random_positions(self, sensor: int, gust: int) -> None:
        """Move both streams to the given positions (forward only); used by lockstep checks."""
        self._sensor_cursor = self._sensor_buffer.cursor_for(int(sensor))
        self._gust_cursor = self._gust_buffer.cursor_for(int(gust))

    def enable_noise_log(self, capacity: int = 1 << 16) -> None:
        """Record every sensor-noise value drawn from now on (see :meth:`noise_log`)."""
        self._memory[_LOG_INDEX] = np.zeros(int(capacity))
        self._memory[1][L.IA_NOISE_LOG_COUNT] = 0

    def noise_log(self, start: int = 0) -> np.ndarray:
        """Sensor-noise values drawn since logging began, from index ``start``."""
        log = self._memory[_LOG_INDEX]
        count = int(self._memory[1][L.IA_NOISE_LOG_COUNT])
        if count - start > log.size:
            raise RuntimeError("noise log overflowed; enable it with a larger capacity")
        return log[np.arange(start, count) % log.size].copy()

    @property
    def noise_log_count(self) -> int:
        return int(self._memory[1][L.IA_NOISE_LOG_COUNT])

    def sync_from(self, reference: AerialManipulatorSimulator, sensor_position: int, gust_position: int) -> None:
        "Copy the reference simulator's complete memory into this one (lockstep checks)."
        self.state = reference.state.copy()
        aux, iaux = self._memory[0], self._memory[1]
        queue = list(reference._throttle_queue)
        if len(queue) != int(self._pi[L.PI_ESC_DELAY_STEPS]) and int(self._pi[L.PI_ESC_DELAY_STEPS]) > 0:
            raise RuntimeError("throttle delay lines differ in length")
        for index, value in enumerate(queue):
            self._memory[2][index] = value
        iaux[L.IA_THROTTLE_HEAD] = 0
        bus = reference.servo_bus
        aux[L.A_BUS_NEXT:L.A_BUS_NEXT + 2] = bus._next
        aux[L.A_BUS_LATCHED:L.A_BUS_LATCHED + 2] = bus._latched
        for joint in range(2):
            pending = list(bus._pending[joint])
            iaux[L.IA_BUS_HEAD + joint] = 0
            iaux[L.IA_BUS_LENGTH + joint] = len(pending)
            for index, (time, value) in enumerate(pending):
                self._memory[3][joint, index] = time
                self._memory[4][joint, index] = value
        samples = list(reference._observation_queue)
        iaux[L.IA_OBS_HEAD] = 0
        iaux[L.IA_OBS_LENGTH] = len(samples)
        for index, (time, values) in enumerate(samples):
            self._memory[5][index] = time
            self._memory[6][index] = values
        info = reference.last_info
        packed = self._info
        packed[L.I_GEN_ACC:L.I_GEN_ACC + 8] = info.generalized_acceleration
        iaux[L.IA_SUBSTEP] = int(reference._substep_index)
        self._substep_index = int(reference._substep_index)
        for name, offset, size in (("accelerometer", L.A_BIAS_ACCELEROMETER, 3), ("gyroscope", L.A_BIAS_GYROSCOPE, 3),
                                   ("velocity", L.A_BIAS_VELOCITY, 3), ("joint_position", L.A_BIAS_JOINT_POSITION, 2),
                                   ("joint_torque", L.A_BIAS_JOINT_TORQUE, 2)):
            aux[offset:offset + size] = reference._sensor_bias.get(name, np.zeros(size))
        self.set_random_positions(sensor_position, gust_position)

    def step(self, action: Action | Sequence[float] | FloatArray) -> StepInfo:
        """Advance one physics step on the kernels; same contract as the reference."""
        requested = action if isinstance(action, Action) else Action.from_vector(action)
        memory = self._sync_streams(MAX_SENSOR_DRAWS, 3)
        vector = state_to_vector(self.state, self._vector)
        status = step_kernel(self._p, self._pi, vector, requested.as_vector(), memory, self._scratch, self._info)
        self._store_cursors()
        state_from_vector(vector, self.state)
        self._substep_index = int(self._memory[1][L.IA_SUBSTEP])
        if status != L.OK:
            raise_for(status, self._memory[0])
        self.last_info = info_to_step_info(self._info)
        if self.last_info.grasp_event:
            report = self._memory[9]
            self.last_attachment_impulse = AttachmentImpulseResult(
                float(report[0]), float(report[1]), float(report[2]), float(report[3]), report[4:10].copy())
        return self.last_info

    def _sample_observation(self) -> None:
        memory = self._sync_streams(MAX_SENSOR_DRAWS, 0)
        vector = state_to_vector(self.state, self._vector)
        status = sample_observation(self._p, self._pi, self._scratch[0][W_NATIVE], vector, self._info, memory)
        self._store_cursors()
        raise_for(status, self._memory[0])

    def _raw_observation(self, *, noisy: bool) -> FloatArray:
        if noisy:
            raise NotImplementedError("noisy samples are drawn by _sample_observation")
        out = np.zeros(L.N_OBS)
        memory = self._memory
        vector = state_to_vector(self.state, self._vector)
        status = raw_observation(self._p, self._pi, self._scratch[0][W_NATIVE], vector, self._info, memory[0],
                                 memory[1], memory[_SENSOR_INDEX], memory[_LOG_INDEX], False, out)
        raise_for(status, memory[0])
        return out

    @property
    def observation_time(self) -> float:
        iaux = self._memory[1]
        return float(self._memory[5][iaux[L.IA_OBS_HEAD]])

    def observe(self, *, noisy: bool = True) -> FloatArray:
        if not noisy:
            return self._raw_observation(noisy=False)
        iaux = self._memory[1]
        return self._memory[6][iaux[L.IA_OBS_HEAD]].copy()
