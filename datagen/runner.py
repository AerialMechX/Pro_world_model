'Closed-loop trajectory generation and the parallel run driver.'

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
import hashlib
import platform
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
from numpy.typing import NDArray

from phy_simulator.config import SystemParameters
from phy_simulator.sim import AerialManipulatorSimulator
from phy_simulator.state import (
    ACCELERATION_NAMES,
    ACTION_NAMES,
    ACTUATOR_OUTPUT_NAMES,
    EVENT_LABEL_NAMES,
    FULL_STATE_NAMES,
    OBSERVATION_NAMES,
    PAYLOAD_PROPERTY_NAMES,
)

from .config import FeasibilityLimits, GenerationConfig, Rates, SeedBundle, reference_seed_for, seeds_for
from .controllers import ControlReference, GeometricController
from .flight_stack import FlightStackConfig, RATE_ACTION_NAMES, RateController, RateThrustCommand
from .sensor_streams import SensorStreams, FLIGHT_OBSERVATION_NAMES
from phy_simulator.math3d import quaternion_to_matrix
from .collection import CollectionConfig, EpisodeCollection, envelope_scaled_reference, oscillation_rms
from .envelope import state_report
from .exploration import CommandExploration, ExplorationConfig, gripper_event_windows
from .export import SCHEMA_VERSION, TrajectoryRecord, append_manifest, save_trajectory, load_trajectory
from .randomization import DomainRandomizer, RandomizationSample, flatten_numeric
from .references import ReferenceSample
from .scenarios import Scenario, make_scenario, scenario_schedule

FloatArray = NDArray[np.float64]

__all__ = ["action_units", "generate_dataset", "generate_trajectory", "trajectory_id_for"]

def trajectory_id_for(index: int, scenario: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{index}:{scenario}".encode("utf-8")).hexdigest()[:10]
    return f"traj-{index:06d}-{scenario}-{digest}"

def action_units(parameters: SystemParameters, interface="motor_throttle") -> tuple[str, ...]:
    joint_units = tuple("rad" if joint.servo.control_mode == "position" else "A" for joint in parameters.arm.joints)
    return (("rad/s", "rad/s", "rad/s", "N") if interface == "body_rate_thrust"
            else ("1", "1", "1", "1")) + joint_units + ("1",)

def _apply_rates(parameters: SystemParameters, rates: Rates) -> SystemParameters:
    resolved = parameters.copy()
    resolved.simulation.physics_dt = rates.physics_dt
    resolved.validate()
    return resolved

class _Episode:
    def __init__(self, parameters: SystemParameters, *, simulator_seed: int, rates: Rates, controller_seed: int = 0,
                 exploration: ExplorationConfig | None = None, event_times=None,
                 simulator_class: type = AerialManipulatorSimulator, action_interface="motor_throttle",
                 flight_stack: FlightStackConfig | None = None, nominal_parameters=None) -> None:
        self.parameters = _apply_rates(parameters, rates)

        self.collection = None
        self.control_step = 0
        self.action_interface = action_interface
        self.flight_stack_config = flight_stack or FlightStackConfig()
        self.rate_controller = None
        self.sensors = None
        self.feedback_row = None
        if action_interface == "body_rate_thrust":
            if nominal_parameters is None:
                raise ValueError("body_rate_thrust requires separate nominal controller parameters")
            self.flight_stack_config.check_rates(rates.physics_hz)
            self.sensors = SensorStreams(self.flight_stack_config, rates.physics_dt, simulator_seed + 19,
                                         extra_odometry_delay=float(self.parameters.sensor.observation_delay))

            self.parameters.sensor.observation_delay = 0.
            self.rate_controller = RateController(nominal_parameters, self.flight_stack_config,
                                                  rates.physics_dt, controller_seed)
            self.imu_rotation = quaternion_to_matrix(nominal_parameters.sensor.imu_orientation)
        self.simulator = simulator_class(self.parameters, seed=int(simulator_seed))
        self.controller = GeometricController(
            nominal_parameters if self.rate_controller else self.parameters,
            dynamics=None if self.rate_controller else self.simulator.dynamics,
            control_period=1.0 / rates.control_hz, compensate_servo_sag=True
        )

        exploration = exploration or ExplorationConfig()
        self.exploration = CommandExploration(
            self.parameters, exploration, controller_seed, rates.control_hz,
            quiet_windows=gripper_event_windows(event_times or {}, exploration.event_margin_s),
            motor_amplitudes=([self.flight_stack_config.rate_exploration_radps] * 3 +
                [nominal_parameters.dry_mass * float(nominal_parameters.simulation.gravity)
                 * self.flight_stack_config.thrust_exploration_fraction]) if self.rate_controller else None)
        self.baseline_action = None

    def reset(self, scenario: Scenario, seed: int) -> None:
        simulator = self.simulator
        self.parameters.ground.table_enabled = scenario.name.startswith("table_")
        simulator.parameters.ground.table_enabled = self.parameters.ground.table_enabled
        state = simulator.initial_state(
            position=scenario.initial_position,
            joint_position=scenario.initial_joint_position,
            payload_present=scenario.payload_present,
            payload_attached=scenario.payload_attached,
            payload_position=scenario.payload_position_hint,
        )
        initial_reference = scenario.reference.sample(0.)
        yaw = initial_reference.yaw
        state.quaternion_wxyz = np.array([np.cos(yaw/2),0.,0.,np.sin(yaw/2)])
        state.linear_velocity_world = initial_reference.velocity.copy()
        state.angular_velocity_body = np.array([0.,0.,initial_reference.yaw_rate])
        state.joint_velocity = initial_reference.joint_velocity.copy()
        if state.payload_attached:
            simulator._slave_attached_payload(state)
        simulator.reset(state, seed=int(seed))
        self.controller.reset()
        if self.sensors:
            self.sensors.reset()
            self.sensors.advance(0., simulator.observe())
            feedback = self.sensors.estimated_state(0., self.imu_rotation)
            initial = np.r_[np.zeros(3), self.controller.parameters.dry_mass * float(self.parameters.simulation.gravity),
                            state.servo_goal, initial_reference.gripper]
            self.rate_controller.reset(feedback.angular_velocity_body, initial)

    @property
    def observation_names(self):
        return FLIGHT_OBSERVATION_NAMES if self.sensors else OBSERVATION_NAMES

    def observe(self):
        return self.sensors.observe(self.simulator.state.time) if self.sensors else self.simulator.observe()

    @property
    def observation_time(self):
        return float(self.sensors.sample_times.min()) if self.sensors else self.simulator.observation_time

    def step(self, action):
        if self.rate_controller:
            gyro = self.imu_rotation @ self.sensors.values[6:9]
            motor_action = self.rate_controller.update(gyro, self.simulator.state.time)
            self.last_motor_request = motor_action.as_vector()
            info = self.simulator.step(motor_action)
            self.sensors.advance(self.simulator.state.time, self.simulator.observe())
            return info
        return self.simulator.step(action)

    def applied_vector(self, info):
        if self.rate_controller:
            return np.r_[self.rate_controller.applied_command[:4], info.applied_action.joint_commands,
                         info.applied_action.gripper_command]
        return info.applied_action.as_vector()

    def action(self, sample: ReferenceSample):

        control = (self.collection.geometric_reference(sample, self.simulator.state.time)
                   if self.collection is not None else sample)
        reference = ControlReference(
            position=control.position, velocity=control.velocity, acceleration=control.acceleration,
            yaw=control.yaw, yaw_rate=control.yaw_rate, joint_position=control.joint_position,
            joint_velocity=control.joint_velocity, joint_acceleration=control.joint_acceleration,
            gripper=control.gripper,
        )
        if self.rate_controller:
            feedback = self.sensors.estimated_state(self.simulator.state.time, self.imu_rotation)
            servo_action = self.controller.compute(feedback, reference)
            baseline = self.rate_controller.bound(np.r_[self.controller.last_targets,
                self.controller.servos.clamp_goal(servo_action.joint_commands), servo_action.gripper_command])
            self.controller.last_targets = baseline[:4].copy()
            self.feedback_row = np.r_[feedback.position_world, feedback.linear_velocity_world,
                                      feedback.quaternion_wxyz]
            values = self.rate_controller.bound(baseline + self.exploration.offset(feedback.time))
            values[4:6] = self.controller.servos.clamp_goal(values[4:6])
            if self.collection is not None:
                baseline, values = self.collection.command(self, sample, baseline, values, self.control_step)
                values[4:6] = self.controller.servos.clamp_goal(values[4:6])
            self.control_step += 1
            self.baseline_action = RateThrustCommand(baseline)
            self.rate_controller.submit(values, feedback.time)
            return RateThrustCommand(values)
        voltage = self.simulator.last_info.bus_voltage
        baseline = self.controller.compute(self.simulator.state, reference, bus_voltage=voltage if voltage > 0.0 else None)
        self.baseline_action, action = self.exploration.apply(baseline, self.simulator.state.time, self.controller.servos)
        return action

def _payload_properties(parameters: SystemParameters) -> FloatArray:
    payload = parameters.payload
    return np.concatenate(([float(payload.mass)], np.asarray(payload.dimensions, dtype=np.float64),
                           np.diag(payload.inertia))).astype(np.float64)

class EnvelopeViolation(FloatingPointError):
    """Finite physical trajectory left the collection envelope."""

def _check_envelope(simulator: AerialManipulatorSimulator, limits: FeasibilityLimits) -> None:
    state = simulator.state
    altitude = float(state.position_world[2])
    if not limits.min_altitude_m <= altitude <= limits.max_altitude_m:
        raise EnvelopeViolation(f"vehicle altitude {altitude:.3f} m left the envelope")
    if float(np.max(np.abs(state.linear_velocity_world))) > limits.max_linear_speed_mps:
        raise EnvelopeViolation("vehicle linear speed left the envelope")
    if float(np.max(np.abs(state.angular_velocity_body))) > limits.max_angular_speed_radps:
        raise EnvelopeViolation("vehicle angular rate left the envelope")
    if float(np.max(np.abs(state.joint_velocity))) > limits.max_joint_speed_radps:
        raise EnvelopeViolation("joint speed left the envelope")
    if limits.max_tilt_deg < 180.0:
        q = state.quaternion_wxyz
        if 1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]) < np.cos(np.radians(limits.max_tilt_deg)):
            raise EnvelopeViolation("vehicle tilt left the firmware envelope")
    vertical = float(state.linear_velocity_world[2])
    if vertical > limits.max_up_speed_mps or -vertical > limits.max_down_speed_mps:
        raise EnvelopeViolation("vertical speed left the firmware envelope")
    arm = simulator.parameters.arm
    tolerance = limits.joint_limit_tolerance_rad
    if np.any(state.joint_position < arm.lower_limits - tolerance) or np.any(state.joint_position > arm.upper_limits + tolerance):
        raise EnvelopeViolation("joint position exceeded the configured limits plus tolerance")

def _check_command_quality(commands: FloatArray, control_hz: int, limit: float) -> float:
    """Reject sustained motor chatter; evaluate every command, not log means."""
    motor = np.asarray(commands).reshape(-1, 7)[:, :4]
    derivative = np.diff(motor, axis=0) * control_hz
    slew = float(np.max(np.sqrt(np.mean(derivative ** 2, axis=0)))) if len(derivative) else 0.0
    if not np.isfinite(slew) or slew > limit:
        raise ValueError(f"motor command slew RMS {slew:.3f} /s exceeds {limit:.3f} /s; controller oscillation or overly sharp reference")
    return slew

@dataclass
class EpisodeLog:
    'What one episode logged, per kept log interval and before any aggregation.'

    states: list
    observations: list
    observation_times: list
    labels: list
    target_rows: list
    reference_rows: list
    requested_sequences: list
    applied_sequences: list
    baseline_sequences: list
    output_sequences: list
    acceleration_sequences: list
    event_times: list
    all_events: list
    maximum_condition: float = 0.0
    termination_reason: str | None = None
    termination_kind: str | None = None
    termination_time: float | None = None
    motor_requested_sequences: list = field(default_factory=list)
    motor_applied_sequences: list = field(default_factory=list)
    feedback_sequences: list = field(default_factory=list)
    integral_sequences: list = field(default_factory=list)

    branches: list = field(default_factory=list)

def _run_branches(episode: _Episode, row: int, rates: Rates, limits: FeasibilityLimits) -> list:
    """Alternative command sequences from the state at ``row``, each on a complete copy."""
    from .collection import run_branch

    collection = episode.collection
    current = collection.executed.copy()

    episode.collection = None
    try:
        results = [(row, kind, run_branch(episode, sequence, rates, limits, _check_envelope))
                   for kind, sequence in collection.branch_commands(current)]
    finally:
        episode.collection = collection
    return [item for item in results if item[2] is not None]

def _run_loop(episode: _Episode, scenario: Scenario, rates: Rates, limits: FeasibilityLimits) -> EpisodeLog:
    """The closed loop in Python: controller, exploration and simulator step by step."""
    simulator = episode.simulator
    physics_steps = int(round(scenario.duration_s * rates.physics_hz))
    log_stride, control_stride = rates.physics_per_log, rates.physics_per_control
    transitions = physics_steps // log_stride

    states = [simulator.full_state_vector()]
    observations = [episode.observe()]
    observation_times = [episode.observation_time]
    target_rows, reference_rows, all_events = [], [], []
    labels = [simulator.state.event_labels()]
    requested_sequences, applied_sequences = [], []
    output_sequences, acceleration_sequences, event_times = [], [], []
    maximum_condition = 0.0
    action = None
    baseline_sequences = []
    termination_reason = None
    termination_kind = None
    termination_time = None
    motor_requested_sequences, motor_applied_sequences, feedback_sequences, integral_sequences = [], [], [], []
    branches = []

    for transition in range(transitions):
        requested, applied, outputs, accelerations = [], [], [], []
        events: dict[str, float] = {}
        targets, references, baselines = [], [], []
        motor_requested, motor_applied, feedbacks, integrals = [], [], [], []
        event_count_before = len(all_events)
        for local in range(log_stride):
            step = transition * log_stride + local
            if step % control_stride == 0 or action is None:
                reference = scenario.reference.sample(step / rates.physics_hz)
                action = episode.action(reference)
                targets.append(episode.controller.last_targets.copy())
                references.append(np.r_[reference.position, reference.velocity, reference.acceleration,
                                        reference.yaw, reference.yaw_rate, reference.joint_position,
                                        reference.joint_velocity, reference.joint_acceleration, reference.gripper])
                requested.append(action.as_vector())
                baselines.append(episode.baseline_action.as_vector())
                if episode.rate_controller:
                    feedbacks.append(episode.feedback_row.copy())
                    integrals.append(episode.controller._position_integral.copy())
            try:
                info = episode.step(action)
                applied.append(episode.applied_vector(info))
                if episode.rate_controller:
                    motor_requested.append(episode.last_motor_request.copy())
                    motor_applied.append(info.applied_action.as_vector())
                if info.mass_matrix_condition > 0.0:
                    maximum_condition = max(maximum_condition, float(info.mass_matrix_condition))
                outputs.append(info.actuator_output_vector())
                accelerations.append(info.acceleration_vector())
                for name, fired in (("grasp", info.grasp_event), ("release", info.release_event), ("slip", info.slip_event)):
                    if fired:
                        stamp = step / rates.physics_hz if name == "release" else (step + 1) / rates.physics_hz
                        events[name] = stamp
                        all_events.append({"type": name, "time_s": stamp})
                _check_envelope(simulator, limits)
            except (FloatingPointError, np.linalg.LinAlgError, OverflowError) as error:
                termination_reason = str(error)
                termination_kind = "envelope_violation" if isinstance(error, EnvelopeViolation) else "numerical_error"
                termination_time = (step+1)/rates.physics_hz
                break

        if len(outputs) != log_stride or termination_kind == "numerical_error":
            del all_events[event_count_before:]
            break
        baseline_sequences.append(np.stack(baselines))
        if episode.rate_controller:
            motor_requested_sequences.append(np.stack(motor_requested))
            motor_applied_sequences.append(np.stack(motor_applied))
            feedback_sequences.append(np.stack(feedbacks))
            integral_sequences.append(np.stack(integrals))
        target_rows.append(np.stack(targets))
        reference_rows.append(np.stack(references))
        requested_sequences.append(np.stack(requested))
        applied_sequences.append(np.stack(applied))
        output_sequences.append(np.stack(outputs))
        acceleration_sequences.append(np.stack(accelerations))
        event_times.append(events)
        states.append(simulator.full_state_vector())
        observations.append(episode.observe())
        observation_times.append(episode.observation_time)
        labels.append(simulator.state.event_labels("grasp" in events, "release" in events, "slip" in events))
        if termination_reason is not None:
            break
        if episode.collection is not None and len(states) - 1 in episode.collection.branch_rows:
            branches.extend(_run_branches(episode, len(states) - 1, rates, limits))
    return EpisodeLog(states, observations, observation_times, labels, target_rows, reference_rows,
                      requested_sequences, applied_sequences, baseline_sequences, output_sequences,
                      acceleration_sequences, event_times, all_events, maximum_condition,
                      termination_reason, termination_kind, termination_time,
                      motor_requested_sequences, motor_applied_sequences, feedback_sequences, integral_sequences,
                      branches)

def _make_episode(scenario: Scenario, domain: RandomizationSample, seeds: SeedBundle, rates: Rates,
                  exploration: ExplorationConfig | None, backend: str, action_interface="motor_throttle",
                  flight_stack=None, nominal_parameters=None) -> _Episode:
    if backend == "numpy":
        simulator_class = AerialManipulatorSimulator
    elif backend == "numba":
        from phy_simulator.compiled import require_numba

        require_numba()
        from phy_simulator.compiled.simulator import CompiledAerialManipulatorSimulator

        simulator_class = CompiledAerialManipulatorSimulator
    else:
        raise ValueError(f"unknown backend {backend!r}")
    episode = _Episode(domain.parameters, simulator_seed=seeds.simulator, rates=rates, controller_seed=seeds.controller,
                       exploration=exploration, event_times=scenario.event_times, simulator_class=simulator_class,
                       action_interface=action_interface, flight_stack=flight_stack, nominal_parameters=nominal_parameters)
    episode.reset(scenario, seeds.simulator)
    return episode

def generate_trajectory(
    *,
    trajectory_id: str,
    scenario: Scenario,
    domain: RandomizationSample,
    seeds: SeedBundle,
    rates: Rates,
    limits: FeasibilityLimits | None = None,
    exploration: ExplorationConfig | None = None,
    backend: str = "numpy",
    action_interface: str = "motor_throttle",
    flight_stack: FlightStackConfig | None = None,
    nominal_parameters: SystemParameters | None = None,
    collection: CollectionConfig | None = None,
) -> TrajectoryRecord:
    """Run one closed-loop episode and return a validated record."""
    rates.validate()
    if not np.isclose(scenario.duration_s * rates.log_hz, round(scenario.duration_s * rates.log_hz)):
        raise ValueError("duration must contain whole log intervals")
    limits = limits or FeasibilityLimits()
    if action_interface not in ("motor_throttle", "body_rate_thrust"):
        raise ValueError("unknown action interface")
    planner_mix = collection is not None and collection.planner_mix()
    if planner_mix:
        if action_interface != "body_rate_thrust" or rates.control_hz != rates.log_hz:
            raise ValueError("planner_mix collection needs body_rate_thrust commands logged at the control rate")
        envelope = collection.load_envelope()

        firmware = envelope.firmware
        limits = replace(limits, max_tilt_deg=min(limits.max_tilt_deg, firmware.max_tilt_deg),
                         max_up_speed_mps=min(limits.max_up_speed_mps, firmware.max_up_speed_mps),
                         max_down_speed_mps=min(limits.max_down_speed_mps, firmware.max_down_speed_mps),
                         max_joint_speed_radps=min(limits.max_joint_speed_radps, max(firmware.joint_speed_max_radps)))
        scaled, reference_scale = envelope_scaled_reference(scenario.reference, envelope, scenario.duration_s,
                                                            collection.reference_envelope_fraction,
                                                            collection.joint_goal_speed_fraction)
        scenario = replace(scenario, reference=scaled)
    episode = _make_episode(scenario, domain, seeds, rates, exploration, backend,
                            action_interface, flight_stack, nominal_parameters)
    if planner_mix:
        episode.collection = EpisodeCollection(collection, envelope, scenario, nominal_parameters, seeds.controller,
                                               rates.control_hz)
        episode.collection.reference_scale = reference_scale
    if backend == "numba" and action_interface == "motor_throttle":
        from .compiled_episode import run_compiled_episode

        log = run_compiled_episode(episode, scenario, rates, limits)
    else:
        log = _run_loop(episode, scenario, rates, limits)
    return _build_record(trajectory_id=trajectory_id, scenario=scenario, domain=domain, seeds=seeds, rates=rates,
                         limits=limits, episode=episode, log=log, backend=backend)

def _build_record(*, trajectory_id: str, scenario: Scenario, domain: RandomizationSample, seeds: SeedBundle,
                  rates: Rates, limits: FeasibilityLimits, episode: _Episode, log: EpisodeLog,
                  backend: str) -> TrajectoryRecord:
    """Aggregate an episode log, check the task outcome and build the record (shared by both backends)."""
    physics_steps = int(round(scenario.duration_s * rates.physics_hz))
    transitions = physics_steps // rates.physics_per_log
    time = np.arange(transitions + 1, dtype=np.float64) / rates.log_hz
    states, observations, observation_times, labels = log.states, log.observations, log.observation_times, log.labels
    target_rows, reference_rows, all_events = log.target_rows, log.reference_rows, log.all_events
    requested_sequences, applied_sequences = log.requested_sequences, log.applied_sequences
    baseline_sequences, event_times = log.baseline_sequences, log.event_times
    maximum_condition = log.maximum_condition
    termination_reason, termination_kind, termination_time = (log.termination_reason, log.termination_kind,
                                                              log.termination_time)

    perturbation_sequences = [requested - baseline for requested, baseline in zip(requested_sequences,
                                                                                  baseline_sequences)]
    requested_rows = [sequence.mean(axis=0) for sequence in requested_sequences]
    applied_rows = [sequence.mean(axis=0) for sequence in applied_sequences]
    output_rows = [np.mean(sequence, axis=0) for sequence in log.output_sequences]
    acceleration_rows = [np.mean(sequence, axis=0) for sequence in log.acceleration_sequences]

    if not requested_sequences:
        raise FloatingPointError(f"episode ended before one complete log interval: {termination_reason}")
    time = time[:len(states)]
    quality_error = None
    motor_sequences = log.motor_requested_sequences if episode.rate_controller else requested_sequences
    quality_hz = rates.physics_hz if episode.rate_controller else rates.control_hz
    command_slew = _check_command_quality(np.stack(motor_sequences), quality_hz, float("inf"))
    if command_slew > limits.max_motor_command_slew_rms_per_s:
        quality_error = f"motor command slew RMS {command_slew:.3f} /s exceeds {limits.max_motor_command_slew_rms_per_s:.3f} /s"

    parameters = episode.parameters
    provenance = parameters.provenance.counts() if parameters.provenance is not None else {}
    metadata: dict[str, Any] = {
        "seed_master": None,
        "seed_domain": int(domain.seed),
        "seed_reference": int(seeds.reference),
        "seed_simulator": int(seeds.simulator),
        "seed_controller": int(seeds.controller),
        "physics_hz": rates.physics_hz, "control_hz": rates.control_hz, "log_hz": rates.log_hz,
        "commands_per_transition": rates.actions_per_log,
        "applied_samples_per_transition": rates.physics_per_log,
        "requested_sequence_dt_s": 1 / rates.control_hz,
        "applied_sequence_dt_s": 1 / rates.physics_hz,
        "body_frame": "FLU: x forward, y left, z up",
        "world_frame": "local z-up; no geodetic reference",
        "px4_body_conversion": "FRD = diag(1,-1,-1) @ FLU",
        "logical_motor_order": ["PX4 1 front-right CCW", "PX4 2 rear-left CCW", "PX4 3 front-left CW", "PX4 4 rear-right CW"],
        "action_interface": "motor_throttle",
        "action_interface_description": "four logical PX4 motor throttle requests, two servo goals, one gripper command",
        "controller_targets_role": "baseline controller diagnostics before actuator exploration; not actions sent to a rate loop",
        "exploration": episode.exploration.metadata(),
        "exploration_realized_rms": {
            "motor_throttle": float(np.sqrt(np.mean(np.stack(perturbation_sequences)[..., :4] ** 2))),
            "servo_goal": float(np.sqrt(np.mean(np.stack(perturbation_sequences)[..., 4:6] ** 2)))},
        "controller_feedback": "simulator state; ideal estimator; custom controller, not PX4",
        "controller_target_units": ["rad/s", "rad/s", "rad/s", "N"],
        "observation_sampling": "physics clock, causal transport delay; startup holds sample at time zero",
        "observation_availability": "synthetic sensor channels only; attachment and capture-gate state are labels in event_labels; payload pose, payload_detected and joint feedback were not present in supplied flight log",
        "payload_shape": parameters.payload.shape,
        "table_enabled": parameters.ground.table_enabled,
        "physics_inner_dt_s": parameters.simulation.inner_dt,
        "events": all_events,
        "integrator": parameters.simulation.integrator,
        "servo_control_modes": [joint.servo.control_mode for joint in parameters.arm.joints],
        "joint_names": [joint.name for joint in parameters.arm.joints],
        "action_aggregation": "time_mean_over_transition; full sequence in actions_*_sequence",
        "actuator_output_aggregation": "time_mean_over_transition",
        "max_mass_matrix_condition": maximum_condition,
        "motor_command_slew_rms_per_s": command_slew,
        "motor_command_slew_limit_per_s": limits.max_motor_command_slew_rms_per_s,
        "grasp_event_times_s": [entry.get("grasp") for entry in event_times],
        "release_event_times_s": [entry.get("release") for entry in event_times],
        "slip_event_times_s": [entry.get("slip") for entry in event_times],
        "num_grasp_events": sum(entry["type"] == "grasp" for entry in all_events),
        "num_release_events": sum(entry["type"] == "release" for entry in all_events),
        "num_slip_events": sum(entry["type"] == "slip" for entry in all_events),
        "provenance_counts": provenance,
        **{key: value for key, value in parameters.config_sources.items()},
        "backend": backend,
    }
    metadata.update(domain.metadata())
    metadata.update(scenario.metadata())
    failure_reasons = []
    if scenario.grasp_time_s is not None:
        if metadata["num_grasp_events"] == 0:
            failure_reasons.append("no_grasp")
        else:
            payload_z = FULL_STATE_NAMES.index("payload_position_world_z")
            attached_column = FULL_STATE_NAMES.index("payload_attached")
            lifted = any(row[attached_column] and row[payload_z] > states[0][payload_z] + .05 for row in states)
            if not lifted:
                failure_reasons.append("payload_not_lifted")
    if (scenario.name.endswith("pick_and_place") or scenario.name == "release") and metadata["num_release_events"] == 0:
        failure_reasons.append("no_release")
    if scenario.name != "aggressive_coupled_manoeuvres" and metadata["num_slip_events"]:
        failure_reasons.append("payload_slipped")
    outcome_checks = {}
    if scenario.name.endswith("pick_and_place"):
        target = scenario.payload_position_hint[:2] + (
            scenario.reference.sample(scenario.duration_s).position[:2]
            - scenario.reference.sample(scenario.grasp_time_s).position[:2])
        final_row = states[-1]
        payload_xy = final_row[FULL_STATE_NAMES.index("payload_position_world_x"):FULL_STATE_NAMES.index("payload_position_world_y")+1]
        placement_error = float(np.linalg.norm(payload_xy-target))
        settled = bool(final_row[FULL_STATE_NAMES.index("payload_ground_contact")]) and not bool(final_row[FULL_STATE_NAMES.index("payload_attached")])
        outcome_checks = {"placement_target_xy_m": target.tolist(), "placement_error_xy_m": placement_error,
                          "placement_tolerance_m": .15, "payload_on_surface_at_end": settled}
        if placement_error > .15:
            failure_reasons.append("placement_outside_tolerance")
        if not settled:
            failure_reasons.append("payload_not_settled")
    elif scenario.name in ("grasping", "table_grasping", "payload_transport"):
        if not bool(states[-1][FULL_STATE_NAMES.index("payload_attached")]):
            failure_reasons.append("payload_not_held_at_end")
    if termination_kind:
        failure_reasons.append(termination_kind)
    if quality_error:
        failure_reasons.append("controller_quality")
    status = "controller_quality_failed" if quality_error else ("task_failed" if failure_reasons else "success")
    if episode.collection is not None:

        status = _label_collection(episode, log, metadata, failure_reasons, rates) or status
    metadata.update({"task_success": not failure_reasons, "failure_reasons": failure_reasons,
        "outcome_checks": outcome_checks,
        "episode_status": termination_kind or status,
        "terminated_early": len(time)-1 < transitions,
        "termination_reason": termination_reason, "termination_time_s": termination_time,
        "controller_quality_passed": quality_error is None, "controller_quality_error": quality_error,
        "planned_duration_s": scenario.duration_s, "duration_s": float(time[-1]),
        "valid_transitions": len(time)-1,
        "discarded_tail_duration_s": max(0., (termination_time or float(time[-1]))-float(time[-1]))})
    if episode.rate_controller:
        metadata.update({
            "action_interface": "body_rate_thrust",
            "action_interface_description": "FLU body rates (rad/s), collective thrust (N), two servo goals, gripper",
            "controller_targets_role": "bounded teacher rate/thrust requests before exploration; sent through inner rate loop",
            "controller_feedback": "delivered noisy multirate measurements; nominal model; no payload attachment oracle",
            "flight_stack": episode.rate_controller.metadata(),
            "controller_model_parameters": flatten_numeric(episode.controller.parameters)[1].tolist(),
            "controller_model_parameter_names": list(flatten_numeric(episode.controller.parameters)[0]),
            "observation_sampling": "independent sensor clocks; acquisition age per group; initial sample held at startup",
            "sensor_delays_s": episode.sensors.delays.tolist(),
            "sensor_rates_hz": episode.sensors.rates_hz.tolist(),
            "estimator_model": "delayed noisy odometry surrogate, not PX4 EKF2",
            "motor_command_quality_hz": quality_hz,
            "actions_applied_role": "delayed rate/thrust setpoint and servo-bus goals; motor commands stored separately",
            "exploration_realized_rms": {
                "body_rate_radps": float(np.sqrt(np.mean(np.stack(perturbation_sequences)[..., :3] ** 2))),
                "collective_thrust_N": float(np.sqrt(np.mean(np.stack(perturbation_sequences)[..., 3] ** 2))),
                "servo_goal": float(np.sqrt(np.mean(np.stack(perturbation_sequences)[..., 4:6] ** 2)))},
        })
        metadata["exploration"]["units"] = "first three channels rad/s, fourth N; servo rad or A"
    parameter_names, parameter_values = flatten_numeric(parameters)
    record = TrajectoryRecord(
        trajectory_id=trajectory_id, scenario=scenario.name, time=time,
        states=np.stack(states), observations=np.stack(observations), event_labels=np.stack(labels),
        observation_time=np.asarray(observation_times), controller_targets=np.stack(target_rows), references=np.stack(reference_rows),
        controller_target_names=("body_rate_x", "body_rate_y", "body_rate_z", "collective_thrust"),
        reference_names=("position_x", "position_y", "position_z", "velocity_x", "velocity_y", "velocity_z",
                         "acceleration_x", "acceleration_y", "acceleration_z", "yaw", "yaw_rate",
                         "joint_1", "joint_2", "joint_velocity_1", "joint_velocity_2",
                         "joint_acceleration_1", "joint_acceleration_2", "gripper"),
        actions_requested=np.stack(requested_rows), actions_applied=np.stack(applied_rows),
        actions_requested_sequence=np.stack(requested_sequences), actions_applied_sequence=np.stack(applied_sequences),
        actuator_outputs=np.stack(output_rows), accelerations=np.stack(acceleration_rows),
        payload_properties=_payload_properties(parameters), physical_parameters=parameter_values,
        state_names=FULL_STATE_NAMES, observation_names=episode.observation_names, event_label_names=EVENT_LABEL_NAMES,
        action_names=RATE_ACTION_NAMES if episode.rate_controller else ACTION_NAMES,
        action_units=action_units(parameters, episode.action_interface),
        actuator_output_names=ACTUATOR_OUTPUT_NAMES, acceleration_names=ACCELERATION_NAMES,
        payload_property_names=PAYLOAD_PROPERTY_NAMES, physical_parameter_names=parameter_names,
        metadata=metadata, actions_baseline_sequence=np.stack(baseline_sequences),
        action_perturbations_sequence=np.stack(perturbation_sequences),
        motor_commands_requested_sequence=np.stack(log.motor_requested_sequences) if episode.rate_controller else None,
        motor_commands_applied_sequence=np.stack(log.motor_applied_sequences) if episode.rate_controller else None,
        controller_feedback_states=np.stack(log.feedback_sequences) if episode.rate_controller else None,
        controller_position_integrals=np.stack(log.integral_sequences) if episode.rate_controller else None,
        **_branch_arrays(log, len(time) - 1),
    )
    record.validate()
    return record

def _label_collection(episode: _Episode, log: EpisodeLog, metadata: dict, failure_reasons: list,
                      rates: Rates) -> str | None:
    """Planner-mix labels: teacher, inner-loop oscillation and envelope excursions."""
    collection = episode.collection
    config = collection.config
    states = np.stack(log.states)
    rate_columns = [FULL_STATE_NAMES.index(f"angular_velocity_body_{axis}") for axis in "xyz"]
    commanded = np.stack(log.requested_sequences).mean(axis=1)[:, :3]
    oscillation = oscillation_rms(states[1:, rate_columns], commanded, rates.log_hz, config.oscillation_band_hz)
    thrust_columns = [ACTUATOR_OUTPUT_NAMES.index(f"rotor_thrust_{rotor}") for rotor in range(4)]
    thrust = np.stack(log.output_sequences).mean(axis=1)[:, thrust_columns].sum(1) if log.output_sequences else None
    report = state_report(states, FULL_STATE_NAMES, thrust, collection.envelope, 1. / rates.log_hz)
    metadata.update({
        "collection_mode": "planner_mix", "collection": {**collection.metadata(),
                                                         "reference_scale": collection.reference_scale,
                                                         "settings": config.serializable()},
        "teacher": collection.teacher, "ee_task": collection.ee_task,
        "arm_excitation_active": collection.arm is not None,
        "oscillation_rms_radps": oscillation.tolist(), "envelope": report,
        "flight_envelope": collection.envelope.serializable(),
        "num_branches": len(log.branches), "branch_steps": collection.branch_steps,
    })
    status = None
    if report["operating_exceeded"]:
        failure_reasons.append("operating_envelope_exceeded")
        status = "envelope_exceeded"
    if float(oscillation.max()) > config.oscillation_threshold_radps:
        failure_reasons.append("rate_oscillation")
        status = "oscillation"
    return status

def _branch_arrays(log: EpisodeLog, transitions: int) -> dict[str, np.ndarray]:
    """Branched segments as fixed-length arrays; only segments starting inside the kept log."""
    kept = [item for item in log.branches if item[0] <= transitions]
    if not kept:
        return {}
    stack = lambda key, dtype=np.float32: np.stack([item[2][key] for item in kept]).astype(dtype)
    return {"branch_start_row": np.asarray([item[0] for item in kept], np.int32),
            "branch_kind": np.asarray([item[1] for item in kept], np.int8),
            "branch_states": stack("states"), "branch_observations": stack("observations"),
            "branch_observation_time": stack("observation_time", np.float64),
            "branch_actions_requested": stack("actions"), "branch_actuator_outputs": stack("actuator_outputs"),
            "branch_accelerations": stack("accelerations")}

@dataclass(frozen=True)
class _Task:
    index: int
    scenario_name: str
    domain_index: int
    reference_index: int
    reference_copy: int
    trajectory_id: str

def _plan_tasks(config: GenerationConfig) -> list[_Task]:
    'Assign scenarios, domains, and reference groups to every planned episode.'
    schedule = scenario_schedule(config.scenarios, config.num_trajectories, config.seed)
    copies: Counter[tuple[int, int, str]] = Counter()
    tasks = []
    for index, name in enumerate(schedule):
        domain_index = index // config.domain_group_size
        reference_index = index // config.reference_group_size
        key = (domain_index, reference_index, name)
        tasks.append(_Task(index, name, domain_index, reference_index, copies[key],
                           trajectory_id_for(index, name, config.seed)))
        copies[key] += 1
    return tasks

_WORKER: dict[str, Any] = {}

def _domain_groups(config: GenerationConfig) -> list[str]:
    count = (config.num_trajectories + config.domain_group_size - 1) // config.domain_group_size
    mixture = DomainRandomizer(mode=config.randomization_profile, mixture=config.randomization_mixture).mixture
    if mixture["exact_nominal"] >= 1.0:
        return ["exact_nominal"] * count
    labels = ("exact_nominal", "id", "boundary")
    raw = np.asarray([mixture[label] for label in labels]) * count
    counts = np.floor(raw).astype(int)
    if count >= int(np.count_nonzero(raw)):
        counts[(raw > 0.0) & (counts == 0)] = 1
    while counts.sum() > count:
        candidates = np.flatnonzero(counts > 1) if np.any(counts > 1) else np.flatnonzero(counts > 0)
        counts[int(candidates[np.argmin(raw[candidates] - counts[candidates])])] -= 1
    while counts.sum() < count:
        counts[int(np.argmax(raw - counts))] += 1
    schedule = [label for label, number in zip(labels, counts) for _ in range(int(number))]
    np.random.default_rng(config.seed + 991).shuffle(schedule)
    return schedule

def _worker_initializer(config: GenerationConfig) -> None:
    _WORKER["config"] = config
    _WORKER["nominal"] = SystemParameters.nominal(config.hardware_config, config.simulation_config)
    _WORKER["randomizer"] = DomainRandomizer(mode=config.randomization_profile, mixture=config.randomization_mixture)
    _WORKER["domains"] = {}
    _WORKER["groups"] = _domain_groups(config)
    _WORKER["run_fingerprint"] = json.loads((config.output_dir / "run_config.json").read_text())["run_fingerprint"]

def _domain_for(index: int) -> RandomizationSample:
    domains = _WORKER["domains"]
    if index not in domains:
        config: GenerationConfig = _WORKER["config"]
        domains[index] = _WORKER["randomizer"].sample(
            _WORKER["nominal"], seeds_for(config.seed, index, 0, 0).domain, group=_WORKER["groups"][index]
        )
    return domains[index]

def _run_task(task: _Task) -> tuple[int, str, dict[str, Any] | None, str | None]:
    config: GenerationConfig = _WORKER["config"]
    last_error: str | None = None
    for attempt in range(config.max_attempts):
        seeds = seeds_for(config.seed, task.domain_index, task.index, attempt)
        reference_seed = reference_seed_for(config.seed, task.scenario_name, task.reference_index,
                                            task.reference_copy, attempt)
        seeds = replace(seeds, reference=reference_seed)
        try:
            domain = _domain_for(task.domain_index)
            scenario = make_scenario(
                task.scenario_name, seed=seeds.reference, duration_s=config.duration_s,
                reference_group=(f"{task.scenario_name}-group-{task.reference_index:06d}"
                                 f"-copy-{task.reference_copy}-attempt-{attempt}"),
                model_parameters=domain.parameters, pickup=config.pickup,
                heading_range_rad=config.heading_range_rad,
                reference_generator=config.reference_generator,
                hover_altitude=config.hover_altitude_m,
            )
            record = generate_trajectory(trajectory_id=task.trajectory_id, scenario=scenario, domain=domain,
                                         seeds=seeds, rates=config.rates, limits=config.limits,
                                         exploration=config.exploration, backend=config.backend,
                                         action_interface=config.action_interface, flight_stack=config.flight_stack,
                                         nominal_parameters=_WORKER["nominal"], collection=config.collection)
            if not record.metadata["task_success"] and not config.keep_failed_episodes:
                raise ValueError(f"task incomplete: grasps={record.metadata['num_grasp_events']}, releases={record.metadata['num_release_events']}, slips={record.metadata['num_slip_events']}")
            record.metadata = {**record.metadata, "seed_master": int(config.seed),
                               "reference_generator": config.reference_generator,
                               "trajectory_index": task.index, "generation_attempt": attempt,
                               "run_fingerprint": _WORKER["run_fingerprint"]}
            _, entry = save_trajectory(record, config.output_dir)
            return task.index, task.trajectory_id, entry, None
        except (FloatingPointError, ValueError) as error:
            last_error = f"attempt {attempt + 1}/{config.max_attempts}: {error}"
    return task.index, task.trajectory_id, None, last_error

def _resolved_run(config: GenerationConfig) -> dict[str, Any]:
    nominal = SystemParameters.nominal(config.hardware_config, config.simulation_config)

    config.exploration.check_rates(config.rates.control_hz,
                                   min(float(joint.servo.bus_rate) for joint in nominal.arm.joints))
    randomizer = DomainRandomizer(mode=config.randomization_profile, mixture=config.randomization_mixture)
    resolved = config.serializable()
    resolved["schema_version"] = SCHEMA_VERSION
    resolved["randomization"]["resolved_profile"] = randomizer.profile.serializable()
    resolved["config_sources"] = nominal.config_sources
    root = Path(__file__).resolve().parents[1]
    sources = sorted(path for directory in ("datagen", "phy_simulator") for path in (root / directory).rglob("*.py"))
    resolved["source_sha256"] = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    if config.collection.planner_mix():

        resolved["collection_sha256"] = config.collection.config_digests()
    import yaml
    resolved["software"] = {"python": platform.python_version(), "numpy": np.__version__, "pyyaml": yaml.__version__}
    semantic = {key: value for key, value in resolved.items() if key not in ("output_dir", "workers", "resume")}
    resolved["run_fingerprint"] = hashlib.sha256(json.dumps(semantic, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return resolved

def _write_run_files(config: GenerationConfig, resolved: dict[str, Any]) -> None:
    output = config.output_dir
    nominal = SystemParameters.nominal(config.hardware_config, config.simulation_config)
    (output / "run_config.json").write_text(json.dumps(resolved, indent=2, sort_keys=True, allow_nan=False) + "\n")
    shutil.copyfile(config.hardware_config, output / "hardware_config.yaml")
    shutil.copyfile(config.simulation_config, output / "simulation_config.yaml")
    provenance = {"counts": nominal.provenance.counts(), "parameters": nominal.provenance.as_rows()}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    root = Path(__file__).resolve().parents[1]
    for source in resolved["source_sha256"]:
        destination = output / "source" / source
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / source, destination)
    if config.collection.planner_mix():
        c = config.collection
        for source in (c.planner_config, c.task_config, c.envelope, "mpc.py", "datagen/task_mpc.py",
                       *([c.sampled_planner_config] if c.sampled_planner_config else [])):
            destination = output / "source" / "collection" / Path(source).name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / source, destination)

def _manifest_entry(data: dict[str, np.ndarray], path: Path) -> dict[str, Any]:
    metadata = json.loads(str(data["metadata_json"]))
    entry = {"schema_version": SCHEMA_VERSION, "trajectory_id": str(data["trajectory_id"]),
             "scenario": str(data["scenario"]), "path": path.name,
             "num_transitions": len(data["time"]) - 1,
             "duration_s": float(data["time"][-1] - data["time"][0])}
    entry.update({key: value for key, value in metadata.items() if not isinstance(value, (list, dict))})
    return entry

def _load_terminal_errors(output: Path, expected: set[str], fingerprint: str) -> dict[str, dict]:
    """Terminal attempts without an archive are completed outcomes on resume."""
    path = output / "failures.jsonl"
    errors = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            identifier = entry["trajectory_id"]
            if identifier not in expected or entry.get("run_fingerprint") != fingerprint or entry.get("outcome") != "not_saved":
                raise ValueError("invalid or foreign terminal failure record")
            if not isinstance(entry.get("error"), str) or not entry["error"]:
                raise ValueError("terminal failure record needs an error reason")
            errors[identifier] = entry
    return errors

def prepare_backend(config: GenerationConfig) -> float | None:
    'Make the backend ready in this process; returns the numba compile/load time in seconds.'
    if config.backend != "numba":
        return None
    from phy_simulator.compiled import require_numba

    require_numba()
    import time

    started = time.perf_counter()
    from phy_simulator.compiled.selfcheck import require_exact_arithmetic

    require_exact_arithmetic()

    nominal = SystemParameters.nominal(config.hardware_config, config.simulation_config)
    domain = DomainRandomizer(mode="nominal").sample(nominal, 0)
    scenario = make_scenario("payload_transport", seed=0, duration_s=1.0, model_parameters=domain.parameters,
                             pickup=config.pickup)
    generate_trajectory(trajectory_id="warm-up", scenario=scenario, domain=domain, seeds=SeedBundle(0, 0, 0, 0),
                        rates=config.rates, limits=config.limits, exploration=config.exploration, backend="numba",
                        action_interface=config.action_interface, flight_stack=config.flight_stack, nominal_parameters=nominal)
    return time.perf_counter() - started

def _worker_environment(config: GenerationConfig) -> None:
    """Environment the spawned workers inherit; must be set before the pool starts."""

    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"
    if config.backend == "numba":
        from phy_simulator.compiled._jit import CACHE_ROOT

        os.environ["NUMBA_NUM_THREADS"] = "1"
        os.environ.setdefault("NUMBA_CACHE_DIR", CACHE_ROOT)

def generate_dataset(config: GenerationConfig) -> list[Path]:
    """Single writer per run; failed processes release the OS lock automatically."""
    config.validate()

    compile_seconds = prepare_backend(config)
    if compile_seconds is not None:
        print(f"numba backend: kernels ready in {compile_seconds:.1f} s (compile or cache load, before any episode)",
              flush=True)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with (config.output_dir / ".writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another process is writing this run directory") from error
        return _generate_dataset_locked(config)

def _generate_dataset_locked(config: GenerationConfig) -> list[Path]:
    """Generate a deterministic run; trajectories run in a process pool."""
    config.validate()
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / config.manifest_name
    completed: set[str] = set()
    resolved = _resolved_run(config)
    existing = output / "run_config.json"
    if existing.exists():
        if not config.resume:
            raise FileExistsError(f"output run already exists in {output}; pass resume to continue it")
        previous = json.loads(existing.read_text())
        if previous.get("run_fingerprint") != resolved["run_fingerprint"]:
            raise ValueError("resume refused: configuration, simulator source, schema, or software changed; use a new output directory")
    elif manifest.exists() or any(output.glob("traj-*.npz")):
        raise ValueError("run has data but no run_config.json; cannot verify provenance")
    else:
        _write_run_files(config, resolved)

    tasks = _plan_tasks(config)
    expected = {task.trajectory_id: task for task in tasks}
    archived_entries = {}
    terminal_errors = _load_terminal_errors(output, set(expected), resolved["run_fingerprint"])
    if config.resume:

        entries = []
        for path in sorted(output.glob("traj-*.npz")):
            if path.stem not in expected:
                raise ValueError(f"unexpected trajectory in run: {path.name}")
            data = load_trajectory(path)
            if str(data["trajectory_id"]) != path.stem or str(data["scenario"]) != expected[path.stem].scenario_name:
                raise ValueError(f"archive identity mismatch: {path.name}")
            metadata = json.loads(str(data["metadata_json"]))
            if metadata.get("run_fingerprint") != resolved["run_fingerprint"]:
                raise ValueError(f"archive belongs to a different run: {path.name}")
            entries.append(_manifest_entry(data, path))
            archived_entries[path.stem] = entries[-1]
            completed.add(path.stem)
        temporary = output / ".manifest.recovered"
        temporary.write_text("".join(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n" for entry in entries))
        os.replace(temporary, manifest)
    for identifier in completed:
        terminal_errors.pop(identifier, None)
    completed.update(terminal_errors)
    pending = [task for task in tasks if task.trajectory_id not in completed]
    if completed:
        print(f"resuming: {len(archived_entries)} archives and {len(terminal_errors)} terminal errors already recorded", flush=True)
    workers = min(config.resolved_workers, max(1, len(pending)))
    paths: list[Path] = []
    failures: list[str] = []
    done = 0

    def record_result(result: tuple[int, str, dict[str, Any] | None, str | None]) -> None:
        nonlocal done
        index, identifier, entry, error = result
        done += 1
        if entry is None:
            failure = {"trajectory_id": identifier, "index": index, "error": error,
                       "outcome": "not_saved", "run_fingerprint": resolved["run_fingerprint"]}
            append_manifest(failure, output / "failures.jsonl")
            terminal_errors[identifier] = failure
            failures.append(f"trajectory {index} ({identifier}): {error}")
            print(f"[{done}/{len(pending)}] FAILED {identifier}: {error}", file=sys.stderr, flush=True)
            return
        append_manifest(entry, manifest)
        archived_entries[identifier] = entry
        if not entry.get("task_success", False):
            failures.append(f"trajectory {index}: {entry.get('episode_status')}")
        paths.append(output / f"{identifier}.npz")
        print(f"[{done}/{len(pending)}] {entry['scenario']}: {identifier}.npz ({entry.get('domain_group', '?')}, {entry.get('episode_status', '?')})", flush=True)

    if workers <= 1:
        _worker_initializer(config)
        for task in pending:
            record_result(_run_task(task))
    else:
        import multiprocessing as mp

        _worker_environment(config)
        with mp.get_context("spawn").Pool(processes=workers, initializer=_worker_initializer, initargs=(config,)) as pool:
            for result in pool.imap_unordered(_run_task, pending, chunksize=1):
                record_result(result)
    successful = sum(bool(row["task_success"]) for row in archived_entries.values())
    summary = {"run_fingerprint": resolved["run_fingerprint"], "planned_episodes": len(tasks),
               "archived_episodes": len(archived_entries), "successful_episodes": successful,
               "failed_episodes_saved": len(archived_entries)-successful,
               "episodes_without_archive": len(terminal_errors),
               "complete": len(archived_entries)+len(terminal_errors)==len(tasks),
               "all_tasks_successful": successful==len(tasks)}
    temporary = output / ".run_summary.tmp"
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    os.replace(temporary, output / "run_summary.json")
    print(f"outcomes: {successful} successful, {summary['failed_episodes_saved']} failed saved, "
          f"{len(terminal_errors)} without a valid archive", flush=True)
    if config.fail_on_episode_error and not summary["all_tasks_successful"]:
        raise RuntimeError("run completed with failed episodes; see run_summary.json and episode labels")
    return sorted(paths)
