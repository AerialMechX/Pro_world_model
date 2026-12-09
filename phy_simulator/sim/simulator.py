'Fixed-step simulation of the coupled aerial manipulator.'

from __future__ import annotations

from collections import deque
from typing import Deque, Sequence

import numpy as np

from ..config.system import SystemParameters
from ..math3d import FloatArray, cross3, integrate_body_quaternion, quaternion_to_matrix_fast
from ..models.contacts import PayloadGroundContact
from ..models.gripper import GraspModel, GraspTransform, GripperActuator
from ..models.multibody import AttachmentImpulseResult, CoupledDynamics, EndEffectorKinematics
from ..models.servo import ServoBus
from ..state import OBSERVATION_NAMES, Action, AerialManipulatorState, StepInfo
from .integrators import make_integrator

__all__ = ["AerialManipulatorSimulator"]

class AerialManipulatorSimulator:
    """Coupled quadrotor / 2-DOF arm / gripper / payload simulator."""

    def __init__(self, parameters: SystemParameters | None = None, *, seed: int = 0) -> None:
        self.parameters = (parameters if parameters is not None else SystemParameters.nominal()).copy()
        self.parameters.validate()
        self.dynamics = CoupledDynamics(self.parameters)
        self.propulsion = self.dynamics.propulsion
        self.servos = self.dynamics.servos
        self.servo_bus = ServoBus(self.parameters.arm)
        self.gripper_actuator = GripperActuator(self.parameters)
        self.grasp = GraspModel(self.parameters)
        self.payload_contact = PayloadGroundContact(self.parameters)
        self.integrator = make_integrator(self.parameters.simulation.integrator)
        self.rng = np.random.default_rng(int(seed))
        self.sensor_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1]))
        self._throttle_queue: Deque[FloatArray] = deque()
        self._observation_queue: Deque[FloatArray] = deque()
        self._sensor_bias: dict[str, FloatArray] = {}
        self._substep_index = 0
        self.last_attachment_impulse: AttachmentImpulseResult | None = None
        self.state = self.initial_state()
        self.last_info = self._zero_step_info()
        self.reset(self.state, seed=seed)

    @property
    def dt(self) -> float:
        return float(self.parameters.simulation.physics_dt)

    @property
    def inner_dt(self) -> float:
        return self.parameters.simulation.inner_dt

    def _mass(self, attached_payload: bool) -> float:
        extra = float(self.parameters.payload.mass) if attached_payload and self.parameters.payload.enabled else 0.0
        return self.parameters.dry_mass + extra

    def _holding_goal(self, joint_position: FloatArray) -> FloatArray:
        """Goal that holds the arm where it is: angles in position mode, zero current otherwise."""
        return np.where(self.servos.position_mask, np.asarray(joint_position, dtype=np.float64), 0.0)

    def hover_command(
        self, *, attached_payload: bool = False, joint_goal: FloatArray | None = None
    ) -> Action:
        """Static level-hover trim for the current arm pose (no wind/contact)."""
        probe = self.state.copy()
        probe.payload_present = probe.payload_attached = bool(attached_payload)
        if joint_goal is not None:
            probe.joint_position = np.asarray(joint_goal, dtype=float)
        _, action = self.static_hover_trim(probe)
        return action

    def static_hover_trim(self, state: AerialManipulatorState) -> tuple[FloatArray, Action]:
        """Balance gravity moments and servo loads, including an offset arm."""
        p = self.parameters
        _, gravity = self.dynamics.control_terms(state)
        prop = p.propulsion
        k_t = prop.thrust_coefficients(p.air_density_ratio)
        k_q = prop.torque_coefficients(p.air_density_ratio)
        gain = self.propulsion.ground_effect_gain(self.dynamics.rotor_heights(state, quaternion_to_matrix_fast(state.quaternion_wxyz)))
        positions = prop.rotor_positions
        allocation = np.vstack([np.ones(4), positions[:, 1], -positions[:, 0],
                                -prop.spin_directions * k_q / (k_t * gain)])
        thrust = np.linalg.solve(allocation, np.r_[-gravity[2], -gravity[3:6]])
        speed = np.sqrt(np.maximum(thrust, 0.0) / (k_t * gain))
        voltage = float(prop.battery.open_circuit_voltage)
        for _ in range(100):
            throttle = self.propulsion.throttle_for_speed(speed, voltage)
            updated = self.propulsion.electrical(self.propulsion.duty_from_throttle(throttle), speed).bus_voltage
            if abs(updated - voltage) < 1e-12:
                break
            voltage = updated
        goal = np.where(self.servos.position_mask,
                        state.joint_position - gravity[6:8] / np.maximum(self.servos.kp, 1e-12),
                        -gravity[6:8] / self.servos.torque_constant)
        if not p.arm.enabled:
            goal = np.zeros(2)
        return speed, Action(throttle, self.servos.clamp_goal(goal), 0.0)

    def initial_state(
        self,
        *,
        position: Sequence[float] | FloatArray = (0.0, 0.0, 1.5),
        joint_position: Sequence[float] | FloatArray | None = None,
        payload_present: bool = True,
        payload_attached: bool = False,
        payload_position: Sequence[float] | FloatArray | None = None,
    ) -> AerialManipulatorState:
        parameters = self.parameters
        joints = np.asarray(parameters.arm.home_position if joint_position is None else joint_position, dtype=np.float64) if parameters.arm.enabled else np.zeros(2)
        present = bool(payload_present and parameters.payload.enabled)
        attached = bool(present and payload_attached and parameters.arm.enabled)
        speed, _, _ = self.propulsion.hover_state(self._mass(attached))
        gripper = parameters.gripper
        opening = float(max(gripper.minimum_opening, parameters.payload.dimensions[1]) if attached else gripper.maximum_opening)
        goal = self._holding_goal(joints)
        state = AerialManipulatorState(
            position_world=np.asarray(position, dtype=np.float64),
            joint_position=joints,
            rotor_speed=speed,
            servo_goal=goal,
            servo_reference=goal,
            gripper_opening=opening,
            gripper_target=opening,
            payload_position_world=(
                np.asarray(payload_position, dtype=np.float64)
                if payload_position is not None
                else np.asarray([0.45, 0.0, parameters.payload.resting_height])
            ),
            payload_present=present,
            payload_attached=attached,
            gripper_contact=attached,
            payload_ground_contact=bool(present and not attached),
        )
        if attached:
            effector = self.dynamics.end_effector(state)
            from ..math3d import quaternion_conjugate
            state.grasp_quaternion_ee = quaternion_conjugate(effector.quaternion_wxyz)
            state.grasp_offset_ee = -quaternion_to_matrix_fast(effector.quaternion_wxyz).T @ parameters.payload.grasp_position
            self._slave_attached_payload(state)
        state.rotor_speed, trim = self.static_hover_trim(state)
        state.servo_goal = trim.joint_commands.copy()
        state.servo_reference = trim.joint_commands.copy()
        return state

    def _draw_sensor_biases(self) -> None:
        sensor = self.parameters.sensor

        def draw(size: int, deviation: float) -> FloatArray:
            if not sensor.enabled or float(deviation) <= 0.0:
                return np.zeros(size)
            return self.sensor_rng.normal(0.0, float(deviation), size=size)

        self._sensor_bias = {
            "accelerometer": draw(3, sensor.accelerometer_bias_std),
            "gyroscope": draw(3, sensor.gyroscope_bias_std),
            "velocity": draw(3, sensor.velocity_bias_std),
            "joint_position": draw(2, sensor.joint_position_bias_std),
            "joint_torque": draw(2, sensor.joint_torque_bias_std),
        }

    def reset(self, state: AerialManipulatorState | None = None, *, seed: int | None = None) -> FloatArray:
        """Reset every continuous, hybrid, stochastic, and buffered state."""
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
            self.sensor_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1]))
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

        steps = int(round(float(parameters.propulsion.esc.command_latency) / self.dt))
        _, trim = self.static_hover_trim(self.state)
        throttle = trim.throttle
        self._throttle_queue = deque((throttle.copy() for _ in range(steps)), maxlen=steps + 1)
        self.servo_bus.reset(self.state.servo_goal, 0.0)
        self._draw_sensor_biases()
        self._observation_queue = deque()
        self.last_attachment_impulse = None
        self.last_info = self._zero_step_info()
        self._sample_observation()
        return self.observe(noisy=False)

    def _zero_step_info(self) -> StepInfo:
        zeros2, zeros3, zeros4 = np.zeros(2), np.zeros(3), np.zeros(4)
        return StepInfo(
            requested_action=Action(), applied_action=Action(),
            generalized_acceleration=np.zeros(8),
            payload_linear_acceleration_world=zeros3, payload_angular_acceleration_world=zeros3,
            rotor_acceleration=zeros4, rotor_thrusts=zeros4, force_world=zeros3, torque_body=zeros3,
            esc_duty=zeros4, motor_current=zeros4, bus_voltage=0.0, battery_current=0.0,
            servo_current=zeros2, servo_pwm=zeros2, servo_motor_torque=zeros2,
            joint_friction_torque=zeros2, joint_end_stop_torque=zeros2,
        )

    def _delayed_throttle(self, requested: FloatArray) -> FloatArray:
        if self._throttle_queue.maxlen is None or self._throttle_queue.maxlen <= 1:
            return requested
        self._throttle_queue.append(np.array(requested, dtype=np.float64, copy=True))
        return self._throttle_queue.popleft()

    def _update_gust(self) -> None:
        disturbance = self.parameters.disturbance
        deviation = float(disturbance.gust_standard_deviation)
        if deviation <= 0.0:
            self.state.gust_velocity_world = np.zeros(3)
            return
        decay = np.exp(-self.dt / float(disturbance.gust_time_constant))
        innovation = deviation * np.sqrt(max(1.0 - decay**2, 0.0))
        self.state.gust_velocity_world = decay * self.state.gust_velocity_world + innovation * self.rng.normal(size=3)

    def _slave_attached_payload(self, state: AerialManipulatorState | None = None) -> None:
        target = state if state is not None else self.state
        effector = self.dynamics.end_effector(target)
        transform = GraspTransform(target.grasp_offset_ee, target.grasp_quaternion_ee)
        position, orientation = self.grasp.payload_pose(
            transform, effector.position_world, effector.quaternion_wxyz
        )
        _, jv, jw = self.dynamics.grasp_point(target)
        velocity = self.dynamics.generalized_velocity(target)
        target.payload_position_world = position
        target.payload_quaternion_wxyz = orientation
        target.payload_linear_velocity_world = jv @ velocity
        target.payload_angular_velocity_world = jw @ velocity
        target.payload_ground_contact = False
        target.gripper_contact = True

    def release_payload(self) -> bool:
        """Release without an artificial impulse, preserving the held twist."""
        if not self.state.payload_attached:
            return False
        self._slave_attached_payload()
        self.state.payload_attached = False
        self.state.gripper_contact = False
        self.state.grasp_offset_ee = np.zeros(3)
        self.state.grasp_quaternion_ee = np.asarray([1.0, 0.0, 0.0, 0.0])
        self.state.payload_ground_contact = (
            float(self.state.payload_position_world[2]) <= self.parameters.payload.resting_height
        )
        return True

    def _gates(self):
        effector = self.dynamics.end_effector(self.state)
        return effector, self.grasp.gates(
            self.state, effector.position_world, effector.quaternion_wxyz, effector.linear_velocity_world
        )

    def attach_payload(self, *, impulse: bool = True, force: bool = False) -> bool:
        """Capture a present payload, recording the relative grasp pose."""
        state = self.state
        if not state.payload_present or state.payload_attached or not self.parameters.arm.enabled:
            return False
        effector, report = self._gates()
        if not force and not report.satisfied:
            return False
        transform = self.grasp.capture_transform(state, effector.position_world, effector.quaternion_wxyz)
        state.grasp_offset_ee = transform.offset_ee
        state.grasp_quaternion_ee = transform.quaternion_ee
        self.last_attachment_impulse = (
            self.dynamics.apply_attachment_impulse(state) if impulse else None
        )
        state.payload_attached = True
        state.gripper_opening = max(state.gripper_opening, self.grasp.object_width(state, effector.quaternion_wxyz))
        state.gripper_velocity = max(0.0, state.gripper_velocity)
        state.gripper_contact = True
        state.payload_ground_contact = False
        self._slave_attached_payload()
        return True

    def _integrate_free_payload(self, dt: float) -> None:
        state = self.state
        payload = self.parameters.payload
        air = self.parameters.disturbance.wind_velocity_world + state.gust_velocity_world
        gravity = np.array([0., 0., -self.parameters.simulation.gravity])
        decay_rate = payload.linear_drag / payload.mass
        velocity = state.payload_linear_velocity_world
        if decay_rate > 1e-8:
            decay = np.exp(-decay_rate * dt)
            equilibrium = air + gravity / decay_rate
            state.payload_position_world += equilibrium * dt + (velocity - equilibrium) * (-np.expm1(-decay_rate * dt)) / decay_rate
            state.payload_linear_velocity_world = equilibrium + (velocity - equilibrium) * decay
        else:
            state.payload_position_world += velocity * dt + .5 * gravity * dt**2
            state.payload_linear_velocity_world = velocity + gravity * dt

        if np.any(state.payload_angular_velocity_world):
            from ..math3d import quaternion_multiply, normalize_quaternion
            rotation = quaternion_to_matrix_fast(state.payload_quaternion_wxyz)
            momentum = rotation @ payload.inertia @ rotation.T @ state.payload_angular_velocity_world
            inertia_inverse = np.linalg.inv(payload.inertia)
            start = np.r_[state.payload_quaternion_wxyz, momentum]

            def derivative(value):
                q = normalize_quaternion(value[:4])
                r = quaternion_to_matrix_fast(q)
                omega = r @ inertia_inverse @ r.T @ value[4:]
                return np.r_[.5 * quaternion_multiply(np.r_[0., omega], q), -payload.angular_drag * omega]

            k1 = derivative(start)
            k2 = derivative(start + dt / 2 * k1)
            k3 = derivative(start + dt / 2 * k2)
            k4 = derivative(start + dt * k3)
            result = start + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            state.payload_quaternion_wxyz = normalize_quaternion(result[:4])
            rotation = quaternion_to_matrix_fast(state.payload_quaternion_wxyz)
            state.payload_angular_velocity_world = rotation @ inertia_inverse @ rotation.T @ result[4:]
        (
            state.payload_position_world,
            state.payload_linear_velocity_world,
            state.payload_angular_velocity_world,
            state.payload_ground_contact,
        ) = self.payload_contact.resolve(
            position_world=state.payload_position_world,
            quaternion_wxyz=state.payload_quaternion_wxyz,
            linear_velocity_world=state.payload_linear_velocity_world,
            angular_velocity_world=state.payload_angular_velocity_world,
        )

    def step(self, action: Action | Sequence[float] | FloatArray) -> StepInfo:
        """Advance exactly one configured physics step."""
        self._assert_bounded()
        parameters = self.parameters
        state = self.state
        dt = self.dt
        requested = (action if isinstance(action, Action) else Action.from_vector(action)).clipped()

        throttle = self._delayed_throttle(requested.throttle)
        duty = self.propulsion.duty_from_throttle(throttle)
        if parameters.arm.enabled:
            goal = self.servos.clamp_goal(self.servo_bus.update(requested.joint_commands, state.time))
            state.servo_goal = goal
            state.servo_reference, state.servo_reference_velocity = self.servos.advance_reference(
                state.servo_reference, state.servo_reference_velocity, goal, dt
            )
        else:
            goal = np.zeros(2)
        applied = Action(throttle, goal, requested.gripper_command)
        state.gripper_target = self.gripper_actuator.target(requested.gripper_command, state.gripper_target)
        state.gripper_opening, state.gripper_velocity, gripper_acceleration = self.gripper_actuator.step(
            state.gripper_opening, state.gripper_velocity, state.gripper_target, dt
        )

        if state.payload_attached:
            width = self.grasp.object_width(state, self.dynamics.end_effector(state).quaternion_wxyz)
            if state.gripper_opening < width:
                state.gripper_opening = width
                state.gripper_velocity = max(0.0, state.gripper_velocity)

        self._update_gust()

        gripper = parameters.gripper
        release_event = False
        width = self.grasp.object_width(state, self.dynamics.end_effector(state).quaternion_wxyz) if state.payload_attached else 0.0
        if (state.payload_attached and requested.gripper_command < float(gripper.release_command_threshold)
                and state.gripper_opening > width + 0.002):
            release_event = self.release_payload()

        payload_velocity_before = state.payload_linear_velocity_world.copy()
        payload_rate_before = state.payload_angular_velocity_world.copy()
        velocity_before = self.dynamics.generalized_velocity(state)

        stride = int(parameters.simulation.condition_check_stride)
        first = None
        for _ in range(int(parameters.simulation.substeps)):

            arm = parameters.arm
            margin = parameters.simulation.joint_stop_margin + 2 * np.abs(state.joint_velocity) * self.inner_dt
            near_stop = (state.joint_position < arm.lower_limits + margin) | (state.joint_position > arm.upper_limits - margin)
            moving = np.abs(state.joint_velocity) > 0.02
            refinement = parameters.simulation.joint_stop_substeps if arm.enabled and np.any(near_stop & moving) else 1
            for _ in range(refinement):
                check = (self._substep_index % stride) == 0
                self._substep_index += 1
                interval = self.inner_dt / refinement
                result = self.integrator.step(state, self.dynamics, interval, duty=duty, check_condition=check)
                if first is None:
                    first = result
                if state.payload_present and not state.payload_attached:
                    self._integrate_free_payload(interval)
        assert first is not None
        state.vehicle_ground_contact = bool(first.vehicle_contact.active)

        if parameters.arm.enabled:
            state.servo_integral = self.servos.advance_integral(
                state.servo_integral, state.servo_reference, state.joint_position, dt
            )

        if state.payload_present and state.payload_attached:
            self._slave_attached_payload()

        def finite_difference() -> tuple[FloatArray, FloatArray, FloatArray]:

            return (
                (self.dynamics.generalized_velocity(state) - velocity_before) / dt,
                (state.payload_linear_velocity_world - payload_velocity_before) / dt,
                (state.payload_angular_velocity_world - payload_rate_before) / dt,
            )

        acceleration, payload_linear, payload_angular = finite_difference()

        holding_force = holding_torque = 0.0
        slip_event = False
        if state.payload_attached:

            end_dynamics = self.dynamics.evaluate(state, duty, check_condition=False)
            hold_linear, hold_angular = self.dynamics.attached_payload_acceleration(state, end_dynamics.generalized_acceleration)
            holding_force, holding_torque = self.grasp.holding_wrench(state, hold_linear, hold_angular)
            if self.grasp.slips(holding_force, holding_torque):
                slip_event = self.release_payload()
        grasp_event = False
        if (
            state.payload_present and not state.payload_attached and not slip_event
            and requested.gripper_command > float(gripper.capture_command_threshold)
        ):
            grasp_event = self.attach_payload(impulse=True, force=False)
            if grasp_event:
                acceleration, payload_linear, payload_angular = finite_difference()
        if state.payload_present and not state.payload_attached and parameters.arm.enabled:
            state.gripper_contact = self._gates()[1].satisfied

        if parameters.arm.enabled:
            end_servo = self.servos.output(
                state.joint_position, state.joint_velocity, state.servo_goal,
                state.servo_reference, state.servo_integral,
            )
            state.joint_torque = end_servo.joint_torque
        state.time += dt

        servo = first.servo
        zeros2 = np.zeros(2)
        self.last_info = StepInfo(
            requested_action=requested,
            applied_action=applied,
            generalized_acceleration=acceleration,
            payload_linear_acceleration_world=payload_linear,
            payload_angular_acceleration_world=payload_angular,
            rotor_acceleration=first.rotor_acceleration.copy(),
            rotor_thrusts=first.rotor.thrusts.copy(),
            force_world=first.force_world.copy(),
            torque_body=first.torque_body.copy(),
            esc_duty=duty.copy(),
            motor_current=first.electrical.motor_current.copy(),
            bus_voltage=float(first.electrical.bus_voltage),
            battery_current=float(first.electrical.battery_current),
            servo_current=servo.current.copy() if servo is not None else zeros2,
            servo_pwm=servo.pwm.copy() if servo is not None else zeros2,
            servo_motor_torque=servo.motor_torque.copy() if servo is not None else zeros2,
            joint_friction_torque=servo.friction_torque.copy() if servo is not None else zeros2,
            joint_end_stop_torque=servo.end_stop_torque.copy() if servo is not None else zeros2,
            gripper_acceleration=gripper_acceleration,
            grasp_event=grasp_event,
            release_event=release_event,
            slip_event=slip_event,
            vehicle_contact_force=float(first.vehicle_contact.normal_force),
            gripper_contact_force=float(first.gripper_contact.normal_force),
            holding_force=holding_force,
            holding_torque=holding_torque,
            mass_matrix_condition=first.condition_number,
        )
        self._assert_bounded()
        self._sample_observation()
        return self.last_info

    def _assert_bounded(self) -> None:
        state = self.state
        if not np.all(np.isfinite(state.full_vector())):
            raise FloatingPointError("simulator state became non-finite")
        limits = self.parameters.simulation
        if float(np.linalg.norm(state.linear_velocity_world)) > float(limits.maximum_linear_speed):
            raise FloatingPointError("linear speed exceeds the divergence guard")
        if float(np.linalg.norm(state.angular_velocity_body)) > float(limits.maximum_angular_speed):
            raise FloatingPointError("angular rate exceeds the divergence guard")
        if state.payload_present and float(np.linalg.norm(state.payload_linear_velocity_world)) > float(limits.maximum_linear_speed):
            raise FloatingPointError("payload speed exceeds the divergence guard")

    def _raw_observation(self, *, noisy: bool) -> FloatArray:
        parameters = self.parameters
        state = self.state
        sensor = parameters.sensor
        rotation = quaternion_to_matrix_fast(state.quaternion_wxyz)
        imu_rotation = quaternion_to_matrix_fast(sensor.imu_orientation)
        use_noise = bool(noisy and sensor.enabled)

        def noise(size: int, deviation: float) -> FloatArray:
            return self.sensor_rng.normal(0.0, float(deviation), size=size) if use_noise and float(deviation) > 0.0 else np.zeros(size)

        def bias(name: str, size: int) -> FloatArray:
            return self._sensor_bias.get(name, np.zeros(size)) if use_noise else np.zeros(size)

        gravity_world = np.asarray([0.0, 0.0, -float(parameters.simulation.gravity)])
        if sensor.gravity_channel == "specific_force":
            acceleration = self.last_info.generalized_acceleration
            lever = np.asarray(sensor.imu_position)
            omega = state.angular_velocity_body
            imu_acceleration = acceleration[:3] + rotation @ (
                cross3(acceleration[3:6], lever) + cross3(omega, cross3(omega, lever))
            )
            accelerometer = rotation.T @ (imu_acceleration - gravity_world)
        else:
            accelerometer = rotation.T @ gravity_world
        accelerometer = imu_rotation.T @ accelerometer + noise(3, sensor.gravity_noise_std) + bias("accelerometer", 3)
        gyroscope = imu_rotation.T @ state.angular_velocity_body + noise(3, sensor.angular_velocity_noise_std) + bias("gyroscope", 3)
        velocity_body = rotation.T @ state.linear_velocity_world + noise(3, sensor.velocity_noise_std) + bias("velocity", 3)

        joint_position = state.joint_position + noise(2, sensor.joint_position_noise_std) + bias("joint_position", 2)
        if sensor.quantize_joint_position and parameters.arm.enabled:
            resolution = np.asarray([joint.servo.encoder_resolution for joint in parameters.arm.joints])
            joint_position = np.round(joint_position / resolution) * resolution
        encoding = np.asarray([np.sin(joint_position[0]), np.cos(joint_position[0]),
                               np.sin(joint_position[1]), np.cos(joint_position[1])])
        joint_velocity = state.joint_velocity + noise(2, sensor.joint_velocity_noise_std)
        rotor_speed = state.rotor_speed + noise(4, sensor.rotor_speed_noise_std)

        if parameters.arm.enabled:
            output = self.servos.output(state.joint_position, state.joint_velocity, state.servo_goal,
                                        state.servo_reference, state.servo_integral)
            torque_constant = self.servos.torque_constant
            current = output.current + (noise(2, sensor.joint_torque_noise_std) + bias("joint_torque", 2)) / torque_constant
        else:
            current = np.zeros(2)
        gripper_values = np.asarray([state.gripper_opening + noise(1, sensor.gripper_noise_std)[0],
                                     state.gripper_velocity + noise(1, sensor.gripper_velocity_noise_std)[0]])
        if state.payload_present:
            relative_position = rotation.T @ (state.payload_position_world - state.position_world) + noise(3, sensor.payload_relative_noise_std)
            relative_velocity = (rotation.T @ (state.payload_linear_velocity_world - state.linear_velocity_world)
                                 - cross3(state.angular_velocity_body, rotation.T @ (state.payload_position_world - state.position_world))
                                 + noise(3, sensor.payload_relative_velocity_noise_std))
        else:
            relative_position = relative_velocity = np.zeros(3)
        observation = np.concatenate((
            accelerometer, velocity_body, gyroscope, encoding, joint_velocity, rotor_speed, current,
            gripper_values, relative_position, relative_velocity, [float(state.payload_present)],
            state.position_world + noise(3, sensor.position_noise_std),
            integrate_body_quaternion(state.quaternion_wxyz, noise(3, sensor.attitude_noise_std), 1.0),
        )).astype(np.float64)
        if observation.size != len(OBSERVATION_NAMES):
            raise RuntimeError("observation schema and implementation differ")
        return observation

    def _sample_observation(self) -> None:
        """Advance sensor sampling on the physics clock, independently of reads."""
        time = float(self.state.time)
        self._observation_queue.append((time, self._raw_observation(noisy=True)))
        delay = float(self.parameters.sensor.observation_delay) if self.parameters.sensor.enabled else 0.0
        cutoff = time - delay
        while len(self._observation_queue) > 1 and self._observation_queue[1][0] <= cutoff + 1e-10:
            self._observation_queue.popleft()

    @property
    def observation_time(self) -> float:
        """Acquisition timestamp of the delivered sample (startup holds time 0)."""
        return float(self._observation_queue[0][0])

    def observe(self, *, noisy: bool = True) -> FloatArray:
        """Read the last available delayed sample; repeated reads are identical.

        ``noisy=False`` is instantaneous simulator truth, for diagnostics only.
        """
        if not noisy:
            return self._raw_observation(noisy=False)
        return self._observation_queue[0][1].copy()

    def full_state_vector(self) -> FloatArray:
        return self.state.full_vector()

    def mass_matrix(self) -> FloatArray:
        return self.dynamics.mass_matrix(self.state)

    def end_effector(self) -> EndEffectorKinematics:
        return self.dynamics.end_effector(self.state)

    def total_momentum(self) -> tuple[FloatArray, FloatArray]:
        return self.dynamics.total_momentum(self.state)

    def kinetic_energy(self) -> float:
        return self.dynamics.kinetic_energy(self.state)

    def system_center_of_mass(self) -> FloatArray:
        return self.dynamics.system_center_of_mass(self.state)
