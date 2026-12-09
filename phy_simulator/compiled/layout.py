'Packed array layouts: the single source of truth for every index.'

from __future__ import annotations

from ..state import ACCELERATION_NAMES, ACTUATOR_OUTPUT_NAMES, FULL_STATE_NAMES, OBSERVATION_NAMES

class _Block:
    """Assigns consecutive offsets and remembers names for diagnostics."""

    def __init__(self) -> None:
        self.size = 0
        self.names: dict[str, tuple[int, int]] = {}

    def add(self, name: str, size: int = 1) -> int:
        offset = self.size
        self.names[name] = (offset, size)
        self.size += size
        return offset

_s = _Block()
S_POS = _s.add("position_world", 3)
S_QUAT = _s.add("quaternion_wxyz", 4)
S_VEL = _s.add("linear_velocity_world", 3)
S_OMEGA = _s.add("angular_velocity_body", 3)
S_Q = _s.add("joint_position", 2)
S_QD = _s.add("joint_velocity", 2)
S_ROTOR = _s.add("rotor_speed", 4)
S_JOINT_TORQUE = _s.add("joint_torque", 2)
S_SERVO_GOAL = _s.add("servo_goal", 2)
S_SERVO_REF = _s.add("servo_reference", 2)
S_SERVO_REF_VEL = _s.add("servo_reference_velocity", 2)
S_SERVO_INT = _s.add("servo_integral", 2)
S_GRIP_OPEN = _s.add("gripper_opening")
S_GRIP_VEL = _s.add("gripper_velocity")
S_GRIP_TARGET = _s.add("gripper_target")
S_PL_POS = _s.add("payload_position_world", 3)
S_PL_QUAT = _s.add("payload_quaternion_wxyz", 4)
S_PL_VEL = _s.add("payload_linear_velocity_world", 3)
S_PL_OMEGA = _s.add("payload_angular_velocity_world", 3)
S_PL_PRESENT = _s.add("payload_present")
S_PL_ATTACHED = _s.add("payload_attached")
S_GRIP_CONTACT = _s.add("gripper_contact")
S_PL_GROUND = _s.add("payload_ground_contact")
S_VEH_GROUND = _s.add("vehicle_ground_contact")
S_GRASP_OFF = _s.add("grasp_offset_ee", 3)
S_GRASP_QUAT = _s.add("grasp_quaternion_ee", 4)
S_GUST = _s.add("gust_velocity_world", 3)
S_TIME = _s.add("time")
S_SIZE = _s.size

STATE_FIELDS = dict(_s.names)
FLAG_FIELDS = ("payload_present", "payload_attached", "gripper_contact", "payload_ground_contact",
               "vehicle_ground_contact")
SCALAR_FIELDS = ("gripper_opening", "gripper_velocity", "gripper_target", "time")

_i = _Block()
I_REQUESTED = _i.add("requested_action", 7)
I_APPLIED = _i.add("applied_action", 7)
I_GEN_ACC = _i.add("generalized_acceleration", 8)
I_PL_LIN_ACC = _i.add("payload_linear_acceleration_world", 3)
I_PL_ANG_ACC = _i.add("payload_angular_acceleration_world", 3)
I_DUTY = _i.add("esc_duty", 4)
I_MOTOR_CURRENT = _i.add("motor_current", 4)
I_BUS_VOLTAGE = _i.add("bus_voltage")
I_BATTERY_CURRENT = _i.add("battery_current")
I_THRUSTS = _i.add("rotor_thrusts", 4)
I_ROTOR_ACC = _i.add("rotor_acceleration", 4)
I_SERVO_CURRENT = _i.add("servo_current", 2)
I_SERVO_PWM = _i.add("servo_pwm", 2)
I_SERVO_MOTOR_TORQUE = _i.add("servo_motor_torque", 2)
I_FRICTION = _i.add("joint_friction_torque", 2)
I_END_STOP = _i.add("joint_end_stop_torque", 2)
I_GRIP_ACC = _i.add("gripper_acceleration")
I_FORCE_WORLD = _i.add("force_world", 3)
I_TORQUE_BODY = _i.add("torque_body", 3)
I_GRASP_EVENT = _i.add("grasp_event")
I_RELEASE_EVENT = _i.add("release_event")
I_SLIP_EVENT = _i.add("slip_event")
I_VEHICLE_FORCE = _i.add("vehicle_contact_force")
I_GRIPPER_FORCE = _i.add("gripper_contact_force")
I_HOLD_FORCE = _i.add("holding_force")
I_HOLD_TORQUE = _i.add("holding_torque")
I_CONDITION = _i.add("mass_matrix_condition")
I_SIZE = _i.size

INFO_FIELDS = dict(_i.names)
I_ACCELERATION_SLICE = (I_GEN_ACC, I_GEN_ACC + len(ACCELERATION_NAMES))
I_ACTUATOR_SLICE = (I_DUTY, I_DUTY + len(ACTUATOR_OUTPUT_NAMES))

_r = _Block()
R_ACC = _r.add("generalized_acceleration", 8)
R_ROTOR_ACC = _r.add("rotor_acceleration", 4)
R_DUTY = _r.add("duty", 4)
R_BUS_VOLTAGE = _r.add("bus_voltage")
R_MOTOR_CURRENT = _r.add("motor_current", 4)
R_BATTERY_CURRENT = _r.add("battery_current")
R_SHAFT = _r.add("shaft_torque", 4)
R_THRUSTS = _r.add("thrusts", 4)
R_ROTOR_FORCE = _r.add("rotor_force_body", 3)
R_ROTOR_TORQUE = _r.add("rotor_torque_body", 3)
R_GAIN = _r.add("ground_effect_gain", 4)
R_HAS_SERVO = _r.add("has_servo")
R_SERVO_TORQUE = _r.add("servo_joint_torque", 2)
R_SERVO_MOTOR = _r.add("servo_motor_torque", 2)
R_SERVO_FRICTION = _r.add("servo_friction_torque", 2)
R_SERVO_STOP = _r.add("servo_end_stop_torque", 2)
R_SERVO_CURRENT = _r.add("servo_current", 2)
R_SERVO_PWM = _r.add("servo_pwm", 2)
R_FORCE_WORLD = _r.add("force_world", 3)
R_TORQUE_BODY = _r.add("torque_body", 3)
R_CONDITION = _r.add("condition_number")
R_VEH_ACTIVE = _r.add("vehicle_contact_active")
R_VEH_PENETRATION = _r.add("vehicle_contact_penetration")
R_VEH_NORMAL = _r.add("vehicle_contact_normal_force")
R_GRIP_ACTIVE = _r.add("gripper_contact_active")
R_GRIP_PENETRATION = _r.add("gripper_contact_penetration")
R_GRIP_NORMAL = _r.add("gripper_contact_normal_force")
R_SIZE = _r.size

MAX_LANDING_POINTS = 16
_p = _Block()

P_DT = _p.add("simulation.physics_dt")
P_INNER_DT = _p.add("simulation.inner_dt")
P_JOINT_STOP_MARGIN = _p.add("simulation.joint_stop_margin")
P_GRAVITY = _p.add("simulation.gravity")
P_REGULARIZATION = _p.add("simulation.mass_matrix_regularization")
P_CONDITION_LIMIT = _p.add("simulation.condition_number_limit")
P_MAX_LINEAR_SPEED = _p.add("simulation.maximum_linear_speed")
P_MAX_ANGULAR_SPEED = _p.add("simulation.maximum_angular_speed")

P_DRY_MASS = _p.add("dry_mass")
P_AIR_DENSITY_RATIO = _p.add("air_density_ratio")

P_AF_MASS = _p.add("airframe.mass")
P_AF_COM = _p.add("airframe.center_of_mass", 3)
P_AF_INERTIA = _p.add("airframe.inertia", 9)
P_AF_LINEAR_DRAG = _p.add("airframe.linear_drag", 3)
P_AF_QUADRATIC_DRAG = _p.add("airframe.quadratic_drag", 3)
P_AF_ANGULAR_DRAG = _p.add("airframe.angular_drag", 3)
P_LANDING = _p.add("airframe.landing_contact_points", 3 * MAX_LANDING_POINTS)

P_ROTOR_POS = _p.add("propulsion.rotor_positions", 12)
P_SPIN = _p.add("propulsion.spin_directions", 4)
P_K_THRUST = _p.add("propulsion.thrust_coefficients", 4)
P_K_TORQUE = _p.add("propulsion.torque_coefficients", 4)
P_ROTOR_INERTIA = _p.add("propulsion.rotor_inertia")
P_ROTOR_DRAG = _p.add("propulsion.propeller.rotor_drag_coefficient")
P_PROP_RADIUS = _p.add("propulsion.propeller.radius")
P_K_E = _p.add("propulsion.motor.back_emf_constant")
P_K_T = _p.add("propulsion.motor.torque_constant")
P_RESISTANCE = _p.add("propulsion.motor.winding_resistance")
P_MOTOR_FRICTION = _p.add("propulsion.motor.friction_torque")
P_MOTOR_FRICTION_SPEED = _p.add("propulsion.motor.friction_smoothing_speed")
P_ESC_CURRENT_LIMIT = _p.add("propulsion.esc.current_limit")
P_ESC_IDLE = _p.add("propulsion.esc.idle_duty")
P_V_OPEN_CIRCUIT = _p.add("propulsion.battery.open_circuit_voltage")
P_R_BATTERY = _p.add("propulsion.battery.internal_resistance")

P_J_PARENT_POS = _p.add("arm.joints.parent_position", 6)
P_J_PARENT_ROT = _p.add("arm.joints.parent_rotation", 18)
P_J_AXIS = _p.add("arm.joints.axis", 6)
P_J_PARENT_AXIS = _p.add("arm.joints.parent_rotation @ axis", 6)
P_J_ZERO_OFFSET = _p.add("arm.joints.zero_offset", 2)
P_LOWER = _p.add("arm.lower_limits", 2)
P_UPPER = _p.add("arm.upper_limits", 2)
P_LINK_MASS = _p.add("arm.links.mass", 2)
P_LINK_COM = _p.add("arm.links.center_of_mass", 6)
P_LINK_INERTIA = _p.add("arm.links.inertia", 18)
P_LINK_DRAG = _p.add("arm.links.drag_coefficient", 2)
P_EE_POS = _p.add("arm.end_effector_position", 3)
P_EE_ROT = _p.add("arm.end_effector_rotation", 9)
P_ARM_CONTACT_RADIUS = _p.add("arm.contact_radius")

P_SV_STALL = _p.add("servo.stall_torque", 2)
P_SV_SLOPE = _p.add("servo.speed_torque_slope", 2)
P_SV_KT = _p.add("servo.torque_constant", 2)
P_SV_CURRENT_LIMIT = _p.add("servo.current_limit", 2)
P_SV_KP = _p.add("servo.position_p_gain", 2)
P_SV_KD = _p.add("servo.position_d_gain", 2)
P_SV_KI = _p.add("servo.position_i_gain", 2)
P_SV_VISCOUS = _p.add("servo.viscous_friction", 2)
P_SV_COULOMB = _p.add("servo.coulomb_friction", 2)
P_SV_SMOOTHING = _p.add("servo.friction_smoothing_velocity", 2)
P_SV_PROFILE_V = _p.add("servo.profile_velocity", 2)
P_SV_PROFILE_A = _p.add("servo.profile_acceleration", 2)
P_SV_REFLECTED = _p.add("servo.reflected_inertia", 2)
P_SV_STOP_K = _p.add("joint.end_stop_stiffness", 2)
P_SV_STOP_D = _p.add("joint.end_stop_damping", 2)
P_SV_STOP_TRANSITION = _p.add("joint.end_stop_transition", 2)
P_SV_INTEGRAL_BOUND = _p.add("servo.integral_bound", 2)
P_SV_BUS_PERIOD = _p.add("servo.bus_period", 2)
P_SV_LATENCY = _p.add("servo.command_latency", 2)
P_SV_ENCODER_RESOLUTION = _p.add("servo.encoder_resolution", 2)

P_GR_MASS = _p.add("gripper.mass")
P_GR_COM = _p.add("gripper.center_of_mass", 3)
P_GR_INERTIA = _p.add("gripper.inertia", 9)
P_GR_DRAG = _p.add("gripper.drag_coefficient")
P_GR_CONTACT_RADIUS = _p.add("gripper.contact_radius")
P_GR_MIN_OPENING = _p.add("gripper.minimum_opening")
P_GR_MAX_OPENING = _p.add("gripper.maximum_opening")
P_GR_TIME_CONSTANT = _p.add("gripper.time_constant")
P_GR_DAMPING = _p.add("gripper.damping_ratio")
P_GR_CLOSE_THRESHOLD = _p.add("gripper.close_target_threshold")
P_GR_OPEN_THRESHOLD = _p.add("gripper.open_target_threshold")
P_GR_CAPTURE_THRESHOLD = _p.add("gripper.capture_command_threshold")
P_GR_RELEASE_THRESHOLD = _p.add("gripper.release_command_threshold")
P_GR_CAPTURE_OPENING = _p.add("gripper.capture_opening")
P_GR_CAPTURE_DISTANCE = _p.add("gripper.capture_distance")
P_GR_CAPTURE_SPEED = _p.add("gripper.capture_relative_speed")
P_GR_CAPTURE_ORIENTATION = _p.add("gripper.capture_orientation_tolerance")
P_GR_MAX_FORCE = _p.add("gripper.maximum_holding_force")
P_GR_MAX_TORQUE = _p.add("gripper.maximum_holding_torque")

P_IMU_POS = _p.add("sensor.imu_position", 3)
P_IMU_ROT = _p.add("sensor.imu_rotation", 9)
P_N_GRAVITY = _p.add("sensor.gravity_noise_std")
P_N_VELOCITY = _p.add("sensor.velocity_noise_std")
P_N_ANGULAR = _p.add("sensor.angular_velocity_noise_std")
P_N_JOINT_POSITION = _p.add("sensor.joint_position_noise_std")
P_N_JOINT_VELOCITY = _p.add("sensor.joint_velocity_noise_std")
P_N_ROTOR = _p.add("sensor.rotor_speed_noise_std")
P_N_JOINT_TORQUE = _p.add("sensor.joint_torque_noise_std")
P_N_GRIPPER = _p.add("sensor.gripper_noise_std")
P_N_PAYLOAD_RELATIVE = _p.add("sensor.payload_relative_noise_std")
P_N_GRIPPER_VELOCITY = _p.add("sensor.gripper_velocity_noise_std")
P_N_PAYLOAD_RELATIVE_VELOCITY = _p.add("sensor.payload_relative_velocity_noise_std")
P_N_POSITION = _p.add("sensor.position_noise_std")
P_N_ATTITUDE = _p.add("sensor.attitude_noise_std")
P_B_ACCELEROMETER = _p.add("sensor.accelerometer_bias_std")
P_B_GYROSCOPE = _p.add("sensor.gyroscope_bias_std")
P_B_VELOCITY = _p.add("sensor.velocity_bias_std")
P_B_JOINT_POSITION = _p.add("sensor.joint_position_bias_std")
P_B_JOINT_TORQUE = _p.add("sensor.joint_torque_bias_std")
P_OBSERVATION_DELAY = _p.add("sensor.observation_delay")

P_PL_GRASP_POS = _p.add("payload.grasp_position", 3)
P_PL_MASS = _p.add("payload.mass")
P_PL_DIMS = _p.add("payload.dimensions", 3)
P_PL_LINEAR_DRAG = _p.add("payload.linear_drag")
P_PL_ANGULAR_DRAG = _p.add("payload.angular_drag")
P_PL_RESTITUTION = _p.add("payload.restitution")
P_PL_GROUND_FRICTION = _p.add("payload.ground_friction")
P_PL_REST_SPEED = _p.add("payload.resting_speed_threshold")
P_PL_INERTIA = _p.add("payload.inertia", 9)
P_PL_INERTIA_INV = _p.add("inv(payload.inertia)", 9)
P_PL_HALF_HEIGHT = _p.add("payload.half_height")
P_PL_RESTING_HEIGHT = _p.add("payload.resting_height")

P_GROUND_HEIGHT = _p.add("ground.height")
P_TABLE_CENTER = _p.add("ground.table_center", 2)
P_TABLE_HALF_SIZE = _p.add("ground.table_size / 2", 2)
P_TABLE_HEIGHT = _p.add("ground.table_height")
P_NORMAL_STIFFNESS = _p.add("ground.normal_stiffness")
P_NORMAL_DAMPING = _p.add("ground.normal_damping")
P_FRICTION = _p.add("ground.friction_coefficient")
P_FRICTION_SMOOTHING = _p.add("ground.friction_smoothing_velocity")
P_GE_CUTOFF_RADII = _p.add("ground.ground_effect_cutoff_radii")
P_GE_MAX_GAIN = _p.add("ground.maximum_ground_effect_gain")

P_WIND = _p.add("disturbance.wind_velocity_world", 3)
P_CONSTANT_FORCE = _p.add("disturbance.constant_force_world", 3)
P_CONSTANT_TORQUE = _p.add("disturbance.constant_torque_body", 3)
P_GUST_STD = _p.add("disturbance.gust_standard_deviation")
P_GUST_DECAY = _p.add("gust decay exp(-dt / tau)")
P_GUST_INNOVATION = _p.add("gust innovation std * sqrt(1 - decay^2)")

P_GR_FREQUENCY = _p.add("1 / gripper.time_constant")
P_GR_FREQUENCY_SQUARED = _p.add("(1 / gripper.time_constant) ** 2")
P_FP_DECAY_RATE = _p.add("payload.linear_drag / payload.mass")
P_FP_DECAY = _p.add("exp(-decay_rate * dt) for refinement 1 and joint_stop_substeps", 2)
P_FP_GROWTH = _p.add("-expm1(-decay_rate * dt) for refinement 1 and joint_stop_substeps", 2)
P_FP_DT_SQUARED = _p.add("dt ** 2 for refinement 1 and joint_stop_substeps", 2)
P_FP_INTERVAL = _p.add("inner_dt / refinement for refinement 1 and joint_stop_substeps", 2)
P_PL_CANDIDATES = _p.add("payload contact candidate points (rim or corners)", 3 * 16)
P_SIZE = _p.size
PARAMETER_FIELDS = dict(_p.names)

_pi = _Block()
PI_SUBSTEPS = _pi.add("simulation.substeps")
PI_JOINT_STOP_SUBSTEPS = _pi.add("simulation.joint_stop_substeps")
PI_INTEGRATOR = _pi.add("simulation.integrator")
PI_CONDITION_STRIDE = _pi.add("simulation.condition_check_stride")
PI_N_LANDING = _pi.add("airframe.landing_contact_points count")
PI_ESC_BRAKING = _pi.add("propulsion.esc.active_braking")
PI_ESC_DELAY_STEPS = _pi.add("round(esc.command_latency / dt)")
PI_ARM_ENABLED = _pi.add("arm.enabled")
PI_SV_POSITION_MODE = _pi.add("servo.control_mode == position", 2)
PI_GR_SLIP_ENABLED = _pi.add("gripper.slip_enabled")
PI_SENSOR_ENABLED = _pi.add("sensor.enabled")
PI_SPECIFIC_FORCE = _pi.add("sensor.gravity_channel == specific_force")
PI_QUANTIZE = _pi.add("sensor.quantize_joint_position")
PI_PL_ENABLED = _pi.add("payload.enabled")
PI_PL_CYLINDER = _pi.add("payload.shape == cylinder")
PI_GROUND_ENABLED = _pi.add("ground.enabled")
PI_TABLE_ENABLED = _pi.add("ground.table_enabled")
PI_VEHICLE_CONTACT = _pi.add("ground.vehicle_contact_enabled")
PI_GRIPPER_CONTACT = _pi.add("ground.gripper_contact_enabled")
PI_GROUND_EFFECT = _pi.add("ground.ground_effect_enabled")
PI_N_CANDIDATES = _pi.add("payload contact candidate count")
PI_SIZE = _pi.size
INT_PARAMETER_FIELDS = dict(_pi.names)

INTEGRATOR_RK4 = 0
INTEGRATOR_SEMI_IMPLICIT = 1

_a = _Block()
A_BUS_NEXT = _a.add("servo_bus._next", 2)
A_BUS_LATCHED = _a.add("servo_bus._latched", 2)
A_BIAS_ACCELEROMETER = _a.add("sensor bias accelerometer", 3)
A_BIAS_GYROSCOPE = _a.add("sensor bias gyroscope", 3)
A_BIAS_VELOCITY = _a.add("sensor bias velocity", 3)
A_BIAS_JOINT_POSITION = _a.add("sensor bias joint_position", 2)
A_BIAS_JOINT_TORQUE = _a.add("sensor bias joint_torque", 2)
A_ERROR_VALUE = _a.add("value quoted by the last error message")
A_SIZE = _a.size

_ia = _Block()
IA_SUBSTEP = _ia.add("_substep_index")
IA_THROTTLE_HEAD = _ia.add("throttle queue head")
IA_THROTTLE_LENGTH = _ia.add("throttle queue length")
IA_BUS_HEAD = _ia.add("servo bus pending head", 2)
IA_BUS_LENGTH = _ia.add("servo bus pending length", 2)
IA_OBS_HEAD = _ia.add("observation queue head")
IA_OBS_LENGTH = _ia.add("observation queue length")
IA_SENSOR_CURSOR = _ia.add("sensor normal cursor")
IA_GUST_CURSOR = _ia.add("gust normal cursor")
IA_NOISE_LOG_COUNT = _ia.add("sensor noise values written to the debug log")
IA_SIZE = _ia.size

N_OBS = len(OBSERVATION_NAMES)
N_STATE = len(FULL_STATE_NAMES)

_k = _Block()
K_R1 = _k.add("rotations[0]", 9)
K_R2 = _k.add("rotations[1]", 9)
K_O1 = _k.add("origins[0]", 3)
K_O2 = _k.add("origins[1]", 3)
K_A1 = _k.add("axes[0]", 3)
K_A2 = _k.add("axes[1]", 3)
K_AR1 = _k.add("axis_rates[0]", 3)
K_AR2 = _k.add("axis_rates[1]", 3)
K_OR1 = _k.add("origin_rates[0]", 3)
K_OR2 = _k.add("origin_rates[1]", 3)
K_QD = _k.add("joint_velocity", 2)
K_SIZE = _k.size

MAX_BODIES = 5
BODY_AIRFRAME, BODY_LINK1, BODY_LINK2, BODY_GRIPPER, BODY_PAYLOAD = 0, 1, 2, 3, 4
_b = _Block()
B_MASS = _b.add("mass")
B_COM = _b.add("com_body", 3)
B_J0 = _b.add("com_jacobian[:, 0]", 3)
B_J1 = _b.add("com_jacobian[:, 1]", 3)
B_VEL = _b.add("com_velocity", 3)
B_BIAS = _b.add("com_bias", 3)
B_ROT = _b.add("rotation", 9)
B_A0 = _b.add("angular_jacobian[:, 0]", 3)
B_A1 = _b.add("angular_jacobian[:, 1]", 3)
B_ABIAS = _b.add("angular_bias", 3)
B_INERTIA = _b.add("inertia_body", 9)
B_DRAG = _b.add("drag_coefficient")
B_SIZE = _b.size

_c = _Block()
C_CONTROL_PERIOD = _c.add("control_period")
C_NOMINAL_VOLTAGE = _c.add("_nominal_bus_voltage")
C_K_THRUST = _c.add("_k_thrust", 4)
C_AXIS_FREQUENCY = _c.add("attitude axis_frequency", 3)
C_AXIS_FREQUENCY_SQUARED = _c.add("attitude axis_frequency ** 2", 3)
C_TWO_DAMPING = _c.add("attitude 2.0 * damping", 3)
C_POSITION_GAIN = _c.add("translation position gain", 3)
C_VELOCITY_GAIN = _c.add("translation velocity gain", 3)
C_INTEGRAL_GAIN = _c.add("translation integral gain", 3)
C_INTEGRAL_BOUND = _c.add("position integral bound", 3)
C_JOINT_FREQUENCY = _c.add("joint frequency", 2)
C_JOINT_FREQUENCY_SQUARED = _c.add("joint frequency ** 2", 2)
C_JOINT_TWO_DAMPING = _c.add("2.0 * joint_damping_ratio")
C_SAG_DIVISOR = _c.add("np.maximum(servos.kp, 1e-9)", 2)
C_SS_ELECTRICAL = _c.add("steady_state_speed electrical")
C_SS_ELECTRICAL_SQUARED = _c.add("steady_state_speed electrical ** 2")
C_SS_KT = _c.add("motor.torque_constant")
C_SS_KE = _c.add("motor.back_emf_constant")
C_SS_RESISTANCE = _c.add("motor.winding_resistance")
C_SS_FRICTION = _c.add("motor.friction_torque")
C_SS_LIMIT = _c.add("esc.current_limit")
C_SS_KQ = _c.add("torque_coefficients(ratio)", 4)
C_SS_LIMITED = _c.add("steady_state_speed limited", 4)
C_IDLE = _c.add("esc.idle_duty")
C_SIZE = _c.size

_ci = _Block()
CI_COMPENSATE_SAG = _ci.add("compensate_servo_sag")
CI_SIZE = _ci.size

E_MIN_ALTITUDE, E_MAX_ALTITUDE, E_MAX_LINEAR, E_MAX_ANGULAR, E_MAX_JOINT_SPEED, E_JOINT_TOLERANCE = 0, 1, 2, 3, 4, 5
E_SIZE = 6

EP_COMPLETED_STEPS = 0
EP_STATUS = 1
EP_STATUS_STEP = 2
EP_INTERVALS = 3
EP_CONTROLS = 4
EP_STATUS_STAGE = 5
EP_SIZE = 6
STAGE_CONTROLLER, STAGE_STEP, STAGE_ENVELOPE = 1, 2, 3

REF_POSITION, REF_VELOCITY, REF_ACCELERATION, REF_YAW, REF_YAW_RATE = 0, 3, 6, 9, 10
REF_JOINT_POSITION, REF_JOINT_VELOCITY, REF_JOINT_ACCELERATION, REF_GRIPPER = 11, 13, 15, 17
REF_SIZE = 18

OK = 0
ERR_NONFINITE_STATE = 1
ERR_LINEAR_SPEED = 2
ERR_ANGULAR_SPEED = 3
ERR_PAYLOAD_SPEED = 4
ERR_ILL_CONDITIONED = 5
ERR_SINGULAR = 6
ERR_SVD = 7
ERR_QUATERNION_NONFINITE = 8
ERR_QUATERNION_ZERO = 9
ERR_LEFT_NONFINITE = 10
ERR_RIGHT_NONFINITE = 11
ERR_OMEGA_NONFINITE = 12
ERR_VALUE_NONFINITE = 13
ERR_ACTION_NONFINITE = 14
ERR_THROTTLE_NONFINITE = 15
ERR_JOINT_COMMANDS_NONFINITE = 16
ERR_GRIPPER_COMMAND_NONFINITE = 17
ERR_QUEUE_OVERFLOW = 18
ERR_NOISE_EXHAUSTED = 19
ERR_ENV_ALTITUDE = 20
ERR_ENV_LINEAR = 21
ERR_ENV_ANGULAR = 22
ERR_ENV_JOINT_SPEED = 23
ERR_ENV_JOINT_POSITION = 24
ERR_REFERENCE_NONFINITE = 25

ERROR_MESSAGES: dict[int, tuple[str, str]] = {
    ERR_NONFINITE_STATE: ("FloatingPointError", "simulator state became non-finite"),
    ERR_LINEAR_SPEED: ("FloatingPointError", "linear speed exceeds the divergence guard"),
    ERR_ANGULAR_SPEED: ("FloatingPointError", "angular rate exceeds the divergence guard"),
    ERR_PAYLOAD_SPEED: ("FloatingPointError", "payload speed exceeds the divergence guard"),
    ERR_ILL_CONDITIONED: ("FloatingPointError", "ill-conditioned coupled mass matrix ({value:.3e})"),
    ERR_SINGULAR: ("LinAlgError", "Singular matrix"),
    ERR_SVD: ("LinAlgError", "SVD did not converge"),
    ERR_QUATERNION_NONFINITE: ("ValueError", "quaternion must be finite"),
    ERR_QUATERNION_ZERO: ("ValueError", "quaternion norm is zero"),
    ERR_LEFT_NONFINITE: ("ValueError", "left must be finite"),
    ERR_RIGHT_NONFINITE: ("ValueError", "right must be finite"),
    ERR_OMEGA_NONFINITE: ("ValueError", "angular_velocity_body must be finite"),
    ERR_VALUE_NONFINITE: ("ValueError", "value must be finite"),
    ERR_ACTION_NONFINITE: ("ValueError", "action must be finite"),
    ERR_THROTTLE_NONFINITE: ("ValueError", "throttle must be finite"),
    ERR_JOINT_COMMANDS_NONFINITE: ("ValueError", "joint_commands must be finite"),
    ERR_GRIPPER_COMMAND_NONFINITE: ("ValueError", "gripper_command must be finite"),
    ERR_QUEUE_OVERFLOW: ("RuntimeError", "compiled backend: an internal queue overflowed its capacity"),
    ERR_NOISE_EXHAUSTED: ("RuntimeError", "compiled backend: the pre-drawn normal buffer ran out"),
    ERR_ENV_ALTITUDE: ("EnvelopeViolation", "vehicle altitude {value:.3f} m left the envelope"),
    ERR_ENV_LINEAR: ("EnvelopeViolation", "vehicle linear speed left the envelope"),
    ERR_ENV_ANGULAR: ("EnvelopeViolation", "vehicle angular rate left the envelope"),
    ERR_ENV_JOINT_SPEED: ("EnvelopeViolation", "joint speed left the envelope"),
    ERR_ENV_JOINT_POSITION: ("EnvelopeViolation", "joint position exceeded the configured limits plus tolerance"),
    ERR_REFERENCE_NONFINITE: ("ValueError", "reference must be finite"),
}

def _check() -> None:
    """The packed vectors must follow the exported schemas exactly."""
    names = []
    for name, (_, size) in STATE_FIELDS.items():
        names.append((name, size))
    if S_SIZE != len(FULL_STATE_NAMES):
        raise RuntimeError("compiled state layout and FULL_STATE_NAMES differ in size")
    if I_ACCELERATION_SLICE[1] - I_ACCELERATION_SLICE[0] != 14 or I_PL_ANG_ACC + 3 != I_DUTY:
        raise RuntimeError("compiled step-info layout must keep accelerations contiguous")
    if I_GRIP_ACC + 1 - I_DUTY != len(ACTUATOR_OUTPUT_NAMES):
        raise RuntimeError("compiled step-info layout must keep actuator outputs contiguous")

_check()
