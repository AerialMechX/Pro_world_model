"Packing between the reference's Python objects and the kernels' arrays."

from __future__ import annotations

import math

import numpy as np

from ..config.system import SystemParameters
from ..math3d import quaternion_to_matrix_fast
from ..models.kinematics import _configured_rotation
from ..models.propulsion import PropulsionModel
from ..models.servo import ServoBus, ServoModel
from ..state import FULL_STATE_NAMES, OBSERVATION_NAMES, AerialManipulatorState
from . import layout as L

__all__ = ["make_memory", "pack_arm", "pack_parameters", "payload_candidates", "state_from_vector", "state_to_vector"]

def payload_candidates(parameters: SystemParameters) -> list[np.ndarray]:
    """The fixed contact candidates of ``PayloadGroundContact.resolve`` (without the support point)."""
    payload = parameters.payload
    if payload.shape == "cylinder":
        angles = np.arange(8) * (np.pi / 4)
        rim = np.c_[np.cos(angles), np.sin(angles)] * payload.dimensions[0] / 2
        return [np.r_[xy, z] for z in (-payload.half_height, payload.half_height) for xy in rim]
    return [payload.dimensions / 2 * [x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]

def _putter(p: np.ndarray):
    def put(offset: int, value) -> None:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
        p[offset:offset + array.size] = array
    return put

def pack_arm(arm, p: np.ndarray, pi: np.ndarray) -> None:
    """Arm geometry, joint limits, links and servos (all ``ArmKinematics``/``ServoModel``/``ServoBus`` use)."""
    put = _putter(p)
    pi[L.PI_ARM_ENABLED] = int(bool(arm.enabled))
    first, second = arm.joints
    parent_1 = _configured_rotation(first.parent_orientation)
    parent_2 = _configured_rotation(second.parent_orientation)
    for index, (joint, parent) in enumerate(((first, parent_1), (second, parent_2))):
        put(L.P_J_PARENT_POS + 3 * index, np.asarray(joint.parent_position, dtype=np.float64))
        put(L.P_J_PARENT_ROT + 9 * index, parent)
        put(L.P_J_AXIS + 3 * index, joint.axis)
        put(L.P_J_PARENT_AXIS + 3 * index, parent @ joint.axis)
        put(L.P_J_ZERO_OFFSET + index, float(joint.zero_offset))
    put(L.P_LOWER, arm.lower_limits)
    put(L.P_UPPER, arm.upper_limits)
    for index, link in enumerate(arm.links):
        put(L.P_LINK_MASS + index, float(link.mass))
        put(L.P_LINK_COM + 3 * index, link.center_of_mass)
        put(L.P_LINK_INERTIA + 9 * index, link.inertia)
        put(L.P_LINK_DRAG + index, float(link.drag_coefficient))
    put(L.P_EE_POS, np.asarray(arm.end_effector_position, dtype=np.float64))
    put(L.P_EE_ROT, _configured_rotation(arm.end_effector_orientation))
    put(L.P_ARM_CONTACT_RADIUS, arm.contact_radius)

    servos = ServoModel(arm)
    put(L.P_SV_STALL, servos.stall_torque)
    put(L.P_SV_SLOPE, servos.slope)
    put(L.P_SV_KT, servos.torque_constant)
    put(L.P_SV_CURRENT_LIMIT, servos.current_limit)
    put(L.P_SV_KP, servos.kp)
    put(L.P_SV_KD, servos.kd)
    put(L.P_SV_KI, servos.ki)
    put(L.P_SV_VISCOUS, servos.viscous)
    put(L.P_SV_COULOMB, servos.coulomb)
    put(L.P_SV_SMOOTHING, servos.smoothing)
    put(L.P_SV_PROFILE_V, servos.profile_velocity)
    put(L.P_SV_PROFILE_A, servos.profile_acceleration)
    put(L.P_SV_REFLECTED, servos.reflected_inertia)
    put(L.P_SV_STOP_K, servos.stop_stiffness)
    put(L.P_SV_STOP_D, servos.stop_damping)
    put(L.P_SV_STOP_TRANSITION, servos.stop_transition)
    with np.errstate(divide="ignore", invalid="ignore"):
        put(L.P_SV_INTEGRAL_BOUND, np.where(servos.ki > 0.0, servos.stall_torque / servos.ki, 0.0))
    pi[L.PI_SV_POSITION_MODE:L.PI_SV_POSITION_MODE + 2] = servos.position_mask.astype(np.int64)
    bus = ServoBus(arm)
    put(L.P_SV_BUS_PERIOD, bus.periods)
    put(L.P_SV_LATENCY, bus.latencies)
    put(L.P_SV_ENCODER_RESOLUTION, [joint.servo.encoder_resolution for joint in arm.joints])

def pack_parameters(parameters: SystemParameters) -> tuple[np.ndarray, np.ndarray]:
    """``(p, pi)`` for one parameter set, after randomization, rates and table setting."""
    p = np.zeros(L.P_SIZE)
    pi = np.zeros(L.PI_SIZE, dtype=np.int64)
    put = _putter(p)

    simulation = parameters.simulation
    dt = float(simulation.physics_dt)
    inner_dt = simulation.inner_dt
    put(L.P_DT, dt)
    put(L.P_INNER_DT, inner_dt)
    put(L.P_JOINT_STOP_MARGIN, simulation.joint_stop_margin)
    put(L.P_GRAVITY, float(simulation.gravity))
    put(L.P_REGULARIZATION, float(simulation.mass_matrix_regularization))
    put(L.P_CONDITION_LIMIT, float(simulation.condition_number_limit))
    put(L.P_MAX_LINEAR_SPEED, float(simulation.maximum_linear_speed))
    put(L.P_MAX_ANGULAR_SPEED, float(simulation.maximum_angular_speed))
    pi[L.PI_SUBSTEPS] = int(simulation.substeps)
    pi[L.PI_JOINT_STOP_SUBSTEPS] = int(simulation.joint_stop_substeps)
    pi[L.PI_INTEGRATOR] = L.INTEGRATOR_RK4 if simulation.integrator == "rk4" else L.INTEGRATOR_SEMI_IMPLICIT
    pi[L.PI_CONDITION_STRIDE] = int(simulation.condition_check_stride)
    put(L.P_DRY_MASS, parameters.dry_mass)
    put(L.P_AIR_DENSITY_RATIO, parameters.air_density_ratio)

    airframe = parameters.airframe
    put(L.P_AF_MASS, float(airframe.mass))
    put(L.P_AF_COM, np.asarray(airframe.center_of_mass))
    put(L.P_AF_INERTIA, np.asarray(airframe.inertia))
    put(L.P_AF_LINEAR_DRAG, airframe.linear_drag)
    put(L.P_AF_QUADRATIC_DRAG, airframe.quadratic_drag)
    put(L.P_AF_ANGULAR_DRAG, airframe.angular_drag)
    points = np.asarray(airframe.landing_contact_points, dtype=np.float64).reshape(-1, 3)
    if len(points) > L.MAX_LANDING_POINTS:
        raise ValueError(f"the numba backend supports at most {L.MAX_LANDING_POINTS} landing contact points")
    put(L.P_LANDING, points)
    pi[L.PI_N_LANDING] = len(points)

    model = PropulsionModel(parameters)
    propulsion = parameters.propulsion
    put(L.P_ROTOR_POS, model._positions)
    put(L.P_SPIN, model._directions)
    put(L.P_K_THRUST, model._k_thrust)
    put(L.P_K_TORQUE, model._k_torque)
    put(L.P_ROTOR_INERTIA, model._inertia)
    put(L.P_ROTOR_DRAG, model._drag)
    put(L.P_PROP_RADIUS, propulsion.propeller.radius)
    put(L.P_K_E, model._k_e)
    put(L.P_K_T, model._k_t)
    put(L.P_RESISTANCE, model._resistance)
    put(L.P_MOTOR_FRICTION, model._friction)
    put(L.P_MOTOR_FRICTION_SPEED, model._friction_speed)
    put(L.P_ESC_CURRENT_LIMIT, float(propulsion.esc.current_limit))
    put(L.P_ESC_IDLE, float(propulsion.esc.idle_duty))
    pi[L.PI_ESC_BRAKING] = int(bool(propulsion.esc.active_braking))
    pi[L.PI_ESC_DELAY_STEPS] = int(round(float(propulsion.esc.command_latency) / dt))
    put(L.P_V_OPEN_CIRCUIT, float(propulsion.battery.open_circuit_voltage))
    put(L.P_R_BATTERY, float(propulsion.battery.internal_resistance))

    pack_arm(parameters.arm, p, pi)

    gripper = parameters.gripper
    put(L.P_GR_MASS, float(gripper.mass))
    put(L.P_GR_COM, gripper.center_of_mass)
    put(L.P_GR_INERTIA, gripper.inertia)
    put(L.P_GR_DRAG, float(gripper.drag_coefficient))
    put(L.P_GR_CONTACT_RADIUS, float(gripper.contact_radius))
    put(L.P_GR_MIN_OPENING, float(gripper.minimum_opening))
    put(L.P_GR_MAX_OPENING, float(gripper.maximum_opening))
    put(L.P_GR_TIME_CONSTANT, float(gripper.time_constant))
    put(L.P_GR_DAMPING, float(gripper.damping_ratio))
    put(L.P_GR_CLOSE_THRESHOLD, float(gripper.close_target_threshold))
    put(L.P_GR_OPEN_THRESHOLD, float(gripper.open_target_threshold))
    put(L.P_GR_CAPTURE_THRESHOLD, float(gripper.capture_command_threshold))
    put(L.P_GR_RELEASE_THRESHOLD, float(gripper.release_command_threshold))
    put(L.P_GR_CAPTURE_OPENING, float(gripper.capture_opening))
    put(L.P_GR_CAPTURE_DISTANCE, float(gripper.capture_distance))
    put(L.P_GR_CAPTURE_SPEED, float(gripper.capture_relative_speed))
    put(L.P_GR_CAPTURE_ORIENTATION, float(gripper.capture_orientation_tolerance))
    put(L.P_GR_MAX_FORCE, float(gripper.maximum_holding_force))
    put(L.P_GR_MAX_TORQUE, float(gripper.maximum_holding_torque))
    pi[L.PI_GR_SLIP_ENABLED] = int(bool(gripper.slip_enabled))
    frequency = 1.0 / float(gripper.time_constant)
    put(L.P_GR_FREQUENCY, frequency)
    put(L.P_GR_FREQUENCY_SQUARED, frequency**2)

    sensor = parameters.sensor
    pi[L.PI_SENSOR_ENABLED] = int(bool(sensor.enabled))
    pi[L.PI_SPECIFIC_FORCE] = int(sensor.gravity_channel == "specific_force")
    pi[L.PI_QUANTIZE] = int(bool(sensor.quantize_joint_position))
    put(L.P_IMU_POS, np.asarray(sensor.imu_position))
    put(L.P_IMU_ROT, quaternion_to_matrix_fast(sensor.imu_orientation))
    for offset, name in ((L.P_N_GRAVITY, "gravity_noise_std"), (L.P_N_VELOCITY, "velocity_noise_std"),
                         (L.P_N_ANGULAR, "angular_velocity_noise_std"),
                         (L.P_N_JOINT_POSITION, "joint_position_noise_std"),
                         (L.P_N_JOINT_VELOCITY, "joint_velocity_noise_std"),
                         (L.P_N_ROTOR, "rotor_speed_noise_std"), (L.P_N_JOINT_TORQUE, "joint_torque_noise_std"),
                         (L.P_N_GRIPPER, "gripper_noise_std"), (L.P_N_PAYLOAD_RELATIVE, "payload_relative_noise_std"),
                         (L.P_N_GRIPPER_VELOCITY, "gripper_velocity_noise_std"),
                         (L.P_N_PAYLOAD_RELATIVE_VELOCITY, "payload_relative_velocity_noise_std"),
                         (L.P_N_POSITION, "position_noise_std"), (L.P_N_ATTITUDE, "attitude_noise_std"),
                         (L.P_B_ACCELEROMETER, "accelerometer_bias_std"), (L.P_B_GYROSCOPE, "gyroscope_bias_std"),
                         (L.P_B_VELOCITY, "velocity_bias_std"), (L.P_B_JOINT_POSITION, "joint_position_bias_std"),
                         (L.P_B_JOINT_TORQUE, "joint_torque_bias_std")):
        put(offset, float(getattr(sensor, name)))
    put(L.P_OBSERVATION_DELAY, float(sensor.observation_delay))

    payload = parameters.payload
    pi[L.PI_PL_ENABLED] = int(bool(payload.enabled))
    pi[L.PI_PL_CYLINDER] = int(payload.shape == "cylinder")
    put(L.P_PL_GRASP_POS, payload.grasp_position)
    put(L.P_PL_MASS, float(payload.mass))
    put(L.P_PL_DIMS, payload.dimensions)
    put(L.P_PL_LINEAR_DRAG, float(payload.linear_drag))
    put(L.P_PL_ANGULAR_DRAG, float(payload.angular_drag))
    put(L.P_PL_RESTITUTION, float(payload.restitution))
    put(L.P_PL_GROUND_FRICTION, float(payload.ground_friction))
    put(L.P_PL_REST_SPEED, float(payload.resting_speed_threshold))
    put(L.P_PL_INERTIA, payload.inertia)
    put(L.P_PL_INERTIA_INV, np.linalg.inv(payload.inertia))
    put(L.P_PL_HALF_HEIGHT, payload.half_height)
    put(L.P_PL_RESTING_HEIGHT, payload.resting_height)
    candidates = payload_candidates(parameters)
    put(L.P_PL_CANDIDATES, np.asarray(candidates, dtype=np.float64))
    pi[L.PI_N_CANDIDATES] = len(candidates)
    decay_rate = payload.linear_drag / payload.mass
    put(L.P_FP_DECAY_RATE, decay_rate)
    for index, refinement in enumerate((1, int(simulation.joint_stop_substeps))):
        interval = simulation.inner_dt / refinement
        put(L.P_FP_INTERVAL + index, interval)
        put(L.P_FP_DECAY + index, np.exp(-decay_rate * interval))
        put(L.P_FP_GROWTH + index, -np.expm1(-decay_rate * interval))
        put(L.P_FP_DT_SQUARED + index, interval**2)

    ground = parameters.ground
    pi[L.PI_GROUND_ENABLED] = int(bool(ground.enabled))
    pi[L.PI_TABLE_ENABLED] = int(bool(ground.table_enabled))
    pi[L.PI_VEHICLE_CONTACT] = int(bool(ground.vehicle_contact_enabled))
    pi[L.PI_GRIPPER_CONTACT] = int(bool(ground.gripper_contact_enabled))
    pi[L.PI_GROUND_EFFECT] = int(bool(ground.ground_effect_enabled))
    put(L.P_GROUND_HEIGHT, float(ground.height))
    put(L.P_TABLE_CENTER, ground.table_center)
    put(L.P_TABLE_HALF_SIZE, ground.table_size / 2)
    put(L.P_TABLE_HEIGHT, float(ground.table_height))
    put(L.P_NORMAL_STIFFNESS, ground.normal_stiffness)
    put(L.P_NORMAL_DAMPING, ground.normal_damping)
    put(L.P_FRICTION, ground.friction_coefficient)
    put(L.P_FRICTION_SMOOTHING, ground.friction_smoothing_velocity)
    put(L.P_GE_CUTOFF_RADII, float(ground.ground_effect_cutoff_radii))
    put(L.P_GE_MAX_GAIN, float(ground.maximum_ground_effect_gain))

    disturbance = parameters.disturbance
    put(L.P_WIND, disturbance.wind_velocity_world)
    put(L.P_CONSTANT_FORCE, disturbance.constant_force_world)
    put(L.P_CONSTANT_TORQUE, disturbance.constant_torque_body)
    deviation = float(disturbance.gust_standard_deviation)
    put(L.P_GUST_STD, deviation)
    if deviation > 0.0:
        decay = np.exp(-dt / float(disturbance.gust_time_constant))
        put(L.P_GUST_DECAY, decay)
        put(L.P_GUST_INNOVATION, deviation * np.sqrt(max(1.0 - decay**2, 0.0)))
    return p, pi

def make_memory(p: np.ndarray, pi: np.ndarray) -> tuple:
    """The simulator memory tuple ``step.step`` expects, sized for these parameters."""
    delay_steps = int(pi[L.PI_ESC_DELAY_STEPS])
    bus_capacity = 4 + max(int(math.ceil(p[L.P_SV_LATENCY + j] / p[L.P_SV_BUS_PERIOD + j])) for j in range(2))
    observation_capacity = 4 + int(math.ceil(p[L.P_OBSERVATION_DELAY] / p[L.P_DT]))
    return (
        np.zeros(L.A_SIZE),
        np.zeros(L.IA_SIZE, dtype=np.int64),
        np.zeros((max(delay_steps, 1), 4)),
        np.zeros((2, bus_capacity)),
        np.zeros((2, bus_capacity)),
        np.zeros(observation_capacity),
        np.zeros((observation_capacity, len(OBSERVATION_NAMES))),
        np.zeros(0),
        np.zeros(0),
        np.zeros(10),
        np.zeros(0),
    )

def state_to_vector(state: AerialManipulatorState, out: np.ndarray | None = None) -> np.ndarray:
    """The exported full state vector, which is also the kernels' state layout."""
    vector = state.full_vector()
    if out is None:
        return vector
    out[:] = vector
    return out

def state_from_vector(vector: np.ndarray, state: AerialManipulatorState) -> AerialManipulatorState:
    """Write a kernel state vector back into ``state``'s fields (new arrays, Python scalars, bools)."""
    for name, (offset, size) in L.STATE_FIELDS.items():
        if name in L.FLAG_FIELDS:
            setattr(state, name, bool(vector[offset] != 0.0))
        elif name in L.SCALAR_FIELDS:
            setattr(state, name, float(vector[offset]))
        else:
            setattr(state, name, np.array(vector[offset:offset + size], dtype=np.float64))
    return state

assert len(FULL_STATE_NAMES) == L.S_SIZE
