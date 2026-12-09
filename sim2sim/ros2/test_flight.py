#!/usr/bin/env python3
'Scripted test flight for the JEPA sim-to-sim test: one trajectory, flown by PX4 or by the JEPA policy.'

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import socket
import struct
import sys

import numpy as np
import rclpy
from actuator_msgs.msg import Actuators
from nav_msgs.msg import Odometry
from px4_msgs.msg import (OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleLocalPosition,
                          VehicleRatesSetpoint, VehicleStatus, VehicleAttitude, SensorCombined)
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray, String

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jepa_inputs import GazeboInputs, px4_attitude_to_enu_flu  # noqa: E402
from mpc_jepa_client import MPCClient  # noqa: E402

PARAMS = Path(os.environ.get("JEPA_GAZEBO_PARAMS",
                             Path(__file__).resolve().parents[1] / "generated" / "tarot_arm_ros2" / "params.json"))
ARM_CENTRE = (0.66, -0.12)     # mean joint angles of the trained arm-motion scenarios
FOLDED = (0.0, 0.0)

if PARAMS.exists() and "flight_arm" in json.loads(PARAMS.read_text()):
    _flight_arm = json.loads(PARAMS.read_text())["flight_arm"]
    FOLDED, ARM_CENTRE = tuple(_flight_arm["folded"]), tuple(_flight_arm["centre"])

WIDE_POSES = (("L", (1.25, -1.25)), ("down", (1.25, 0.32)), ("reach", (0.05, 1.52)))
WIDE_MOVE, WIDE_HOLD = 3.0, 2.0
TEST_PHASES = ("arm_only", "arm_wide", "combined", "agile")

MAX_TILT = math.radians(50.0)  # the training controller tilts up to about 50 deg in its aggressive scenarios
MAX_POSITION_ERROR = 1.5
MIN_HEIGHT = 0.4
RESUME_ERROR, RESUME_TILT = 0.3, math.radians(10.0)    # back to JEPA control at the next phase
EXTERNAL = ("mpc_nominal", "mpc_wholebody")   # controllers that fly through PX4's rate loop
MAX_RATE = (3.0, 3.0, 1.5)     # rad/s, forward-left-up
THRUST_LIMITS = (0.1, 0.9)     # normalized

def topic(base: str, message_type) -> str:
    """PX4 appends ``_v<N>`` to the topics of versioned messages."""
    version = getattr(message_type, "MESSAGE_VERSION", 0)
    return f"{base}_v{version}" if version else base

def ramp(fraction: float) -> float:
    fraction = min(max(fraction, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * fraction)

def blend(a, b, s: float) -> tuple[float, float]:
    return a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])

def arm_motion(u: float, gain: float) -> tuple[float, float]:
    """Slow sines like the trained references, plus a small faster term like the servo exploration."""
    return (ARM_CENTRE[0] + gain * (0.18 * math.sin(2 * math.pi * 0.12 * u)
                                    + 0.06 * math.sin(2 * math.pi * 0.31 * u + 0.5)
                                    + 0.015 * math.sin(2 * math.pi * 1.3 * u)),
            ARM_CENTRE[1] + gain * (0.22 * math.sin(2 * math.pi * 0.1 * u + 1.0)
                                    + 0.08 * math.sin(2 * math.pi * 0.27 * u)
                                    + 0.015 * math.sin(2 * math.pi * 1.7 * u + 2.0)))

class Mission:
    """The reference: position offset (north, east, up) from home and servo goals at mission time ``t``."""

    def __init__(self, arguments: argparse.Namespace) -> None:
        self.a = arguments
        self.wide = 4 * (WIDE_MOVE + WIDE_HOLD) * max(0, arguments.arm_wide_cycles)

    def __call__(self, t: float) -> tuple[str, tuple[float, float, float] | None, tuple[float, float]]:
        a, h = self.a, self.a.altitude
        climb, settle, back = 6.0, 4.0, 6.0
        if t < climb:
            return "climb", (0.0, 0.0, h * ramp(t / 4.0)), FOLDED
        t -= climb
        if t < settle:
            return "settle", (0.0, 0.0, h), blend(FOLDED, ARM_CENTRE, ramp(t / 3.0))
        t -= settle
        if t < a.arm_only:
            return "arm_only", (0.0, 0.0, h), arm_motion(t, ramp(t / 2.0))
        t -= a.arm_only
        resume = arm_motion(a.arm_only, ramp(a.arm_only / 2.0))     # where the arm-only motion stopped
        if t < self.wide:
            segment = int(t // (WIDE_MOVE + WIDE_HOLD)) % 4
            poses = [resume] + [pose for _, pose in WIDE_POSES] + [resume]
            fraction = ramp((t % (WIDE_MOVE + WIDE_HOLD)) / WIDE_MOVE)
            return "arm_wide", (0.0, 0.0, h), blend(poses[segment], poses[segment + 1], fraction)
        t -= self.wide
        if t < a.combined:
            gain = ramp(t / 3.0) * ramp((a.combined - t) / 3.0)
            family = getattr(a, "trajectory", "original")
            phase = getattr(a, "trajectory_seed", 0) * .37
            if family == "circle":
                angle = 2*math.pi*.08*t + phase
                offset = (gain*.65*math.cos(angle), gain*.65*math.sin(angle), h)
            elif family == "figure8":
                angle = 2*math.pi*.07*t + phase
                offset = (gain*.8*math.sin(angle), gain*.45*math.sin(2*angle), h+gain*.12*math.sin(.6*angle))
            elif family == "helix":
                angle = 2*math.pi*.09*t + phase
                offset = (gain*.6*math.cos(angle), gain*.6*math.sin(angle), h+gain*.35*math.sin(2*math.pi*.035*t))
            else:
                offset = (gain * 1.0 * math.sin(2 * math.pi * 0.08 * t), gain * 0.7 * math.sin(2 * math.pi * 0.06 * t),
                          h + gain * 0.3 * math.sin(2 * math.pi * 0.1 * t))
            return "combined", offset, arm_motion(a.arm_only + t, 1.0)
        t -= a.combined
        if t < a.agile:
            gain = ramp(t / 2.0) * ramp((a.agile - t) / 2.0)
            offset = (gain * 0.8 * math.sin(2 * math.pi * 0.35 * t), gain * 0.6 * math.sin(2 * math.pi * 0.25 * t),
                      h + gain * 0.3 * math.sin(2 * math.pi * 0.3 * t))
            return "agile", offset, arm_motion(a.arm_only + a.combined + t, 1.0)
        t -= a.agile
        if t < back:
            last = arm_motion(a.arm_only + a.combined + a.agile, 1.0)
            return "returning", (0.0, 0.0, h), blend(last, FOLDED, ramp(t / 4.0))
        return "landing", None, FOLDED

    def kinematics(self, t: float, step: float = 0.01) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Offset, velocity and acceleration (north, east, up) by central differences."""
        before, now, after = (np.asarray(self(time)[1] or (0.0, 0.0, 0.0)) for time in (t - step, t, t + step))
        return now, (after - before) / (2 * step), (after - 2 * now + before) / step ** 2

class PolicyClient:
    """Blocking client of ``sim2sim/policy_server.py``."""

    def __init__(self, port: int) -> None:
        self.port, self.connection, self.header = port, None, None

    def connect(self) -> bool:
        try:
            connection = socket.create_connection(("127.0.0.1", self.port), timeout=0.5)
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            line = bytearray()
            while not line.endswith(b"\n"):
                chunk = connection.recv(65536)
                if not chunk:
                    raise OSError("server closed during the handshake")
                line.extend(chunk)
        except OSError:
            return False
        connection.settimeout(0.2)
        self.connection, self.header = connection, json.loads(line.decode())
        return True

    def request(self, observations: np.ndarray, actions: np.ndarray, state_reference: np.ndarray,
                preview: np.ndarray | None = None):
        """(commands (K, 4) from now on, inference ms), or None when the server does not answer.

        ``preview``: the reference rows at the header's ``preview_steps``, if any.
        """
        parts = [observations.ravel(), actions.ravel(), state_reference]
        if preview is not None:
            parts.append(np.ravel(preview))
        values = np.concatenate(parts).astype("<f4")
        size = 4 * (4 * int(self.header.get("chunk", 1)) + 1)
        try:
            self.connection.sendall(struct.pack("<I", values.size) + values.tobytes())
            data = bytearray()
            while len(data) < size:
                chunk = self.connection.recv(size - len(data))
                if not chunk:
                    raise OSError("server closed")
                data.extend(chunk)
        except OSError:
            self.connection = None
            return None
        reply = np.frombuffer(bytes(data), dtype="<f4")
        return reply[:-1].reshape(-1, 4).astype(float), float(reply[-1])

class TestFlight(Node):
    def __init__(self, arguments: argparse.Namespace) -> None:
        super().__init__("jepa_test_flight",
                         parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self.arguments = arguments
        self.mission = Mission(arguments)
        self.sheet = json.loads(PARAMS.read_text())
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        publisher = lambda message, name: self.create_publisher(message, topic(name, message), qos)
        self.mode_pub = publisher(OffboardControlMode, "/fmu/in/offboard_control_mode")
        self.setpoint_pub = publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint")
        self.rates_pub = publisher(VehicleRatesSetpoint, "/fmu/in/vehicle_rates_setpoint")
        self.command_pub = publisher(VehicleCommand, "/fmu/in/vehicle_command")
        self.goal_pub = self.create_publisher(Float64MultiArray, "/jepa/servo_goal", 10)
        self.phase_pub = self.create_publisher(String, "/jepa/test_phase", 10)
        self.reference_pub = self.create_publisher(Float64MultiArray, "/jepa/reference", 10)
        self.policy_pub = self.create_publisher(Float64MultiArray, "/jepa/policy_command", 10)
        self.controller_pub = self.create_publisher(String, "/jepa/controller", 10)
        self.create_subscription(VehicleLocalPosition, topic("/fmu/out/vehicle_local_position", VehicleLocalPosition),
                                 self.on_position, qos)
        self.create_subscription(VehicleStatus, topic("/fmu/out/vehicle_status", VehicleStatus), self.on_status, qos)
        self.create_subscription(VehicleAttitude, topic("/fmu/out/vehicle_attitude", VehicleAttitude), self.on_attitude, qos_profile_sensor_data)
        self.create_subscription(SensorCombined, topic("/fmu/out/sensor_combined", SensorCombined), self.on_sensor_combined, qos_profile_sensor_data)
        self.create_subscription(VehicleRatesSetpoint, topic("/fmu/out/vehicle_rates_setpoint", VehicleRatesSetpoint),
                                 self.on_rates_setpoint, qos_profile_sensor_data)
        sensor = qos_profile_sensor_data
        self.create_subscription(Imu, "/jepa/imu", self.on_imu, sensor)
        self.create_subscription(Odometry, "/jepa/odometry", self.on_odometry, sensor)
        self.create_subscription(JointState, "/jepa/joint_state", self.on_joint_state, sensor)
        self.create_subscription(Actuators, "/jepa/motor_speed_cmd", self.on_motor_command, sensor)
        self.create_subscription(Float64MultiArray, "/jepa/servo_state", self.on_servo_state, 10)

        self.policy = PolicyClient(arguments.policy_port)
        self.mpc = None
        self.estimated_attitude = None
        self.attitude_time = None
        self.inputs: GazeboInputs | None = None
        self.position: VehicleLocalPosition | None = None
        self.status: VehicleStatus | None = None
        self.pose = None                 # latest Gazebo (position, quaternion w, x, y, z), world x east, y north, z up
        self.home = None                 # PX4 NED (x, y, z, heading) at take-off
        self.home_world = None           # Gazebo (position, yaw) at take-off
        self.ticks = 0
        self.start = None                # simulated time when offboard flight began
        self.phase = "waiting"
        self.goal = FOLDED
        self.previous_goal = FOLDED
        self.controller = None
        self.landing_since = None
        self.integral = np.zeros(3)      # position-error integral the policy sees, world axes (m s)
        self.plan = None                 # (mission time, commands (K, 4)) of the last policy answer
        self.planned_steps = 0           # steps flown from a stored plan for want of a fresh answer
        self.connect_policy()
        self.get_logger().info(f"feedback: {arguments.feedback}; reference: {arguments.trajectory}; seed: {arguments.trajectory_seed}")
        self.create_timer(0.01, self.step)

    def stamp(self, header) -> float:
        if header.stamp.sec or header.stamp.nanosec:
            return header.stamp.sec + 1e-9 * header.stamp.nanosec
        return self.seconds()

    def on_position(self, message: VehicleLocalPosition) -> None:
        self.position = message
        if self.inputs and self.arguments.feedback == "px4" and self.estimated_attitude is not None:
            if message.xy_valid and message.z_valid and message.v_xy_valid and message.v_z_valid:
                self.inputs.on_estimated_state(min(self.px4_stamp(message), self.attitude_time), [message.y, message.x, -message.z],
                                               [message.vy, message.vx, -message.vz], self.estimated_attitude)

    def px4_stamp(self, message):

        age = max(0., (int(message.timestamp)-int(getattr(message, "timestamp_sample", message.timestamp)))*1e-6)
        return self.seconds()-age

    def on_attitude(self, message):
        self.estimated_attitude = px4_attitude_to_enu_flu(message.q)
        self.attitude_time = self.px4_stamp(message)

    def on_sensor_combined(self, message):
        if self.inputs and self.arguments.feedback == "px4":
            self.inputs.on_imu(np.asarray(message.accelerometer_m_s2)*[1., -1., -1.],
                               np.asarray(message.gyro_rad)*[1., -1., -1.], self.px4_stamp(message))

    def on_status(self, message: VehicleStatus) -> None:
        self.status = message

    def on_imu(self, m: Imu) -> None:
        if self.inputs and self.arguments.feedback == "gazebo":
            a, w = m.linear_acceleration, m.angular_velocity
            self.inputs.on_imu((a.x, a.y, a.z), (w.x, w.y, w.z), self.stamp(m.header))

    def on_rates_setpoint(self, m: VehicleRatesSetpoint) -> None:
        if self.inputs:

            self.inputs.on_rate_command(self.seconds(), (m.roll, m.pitch, m.yaw), m.thrust_body[2])

    def on_odometry(self, m: Odometry) -> None:
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.pose = (np.array([p.x, p.y, p.z]), np.array([q.w, q.x, q.y, q.z]))
        if self.inputs and self.arguments.feedback == "gazebo":
            self.inputs.on_pose(self.stamp(m.header), self.pose[0], self.pose[1])

    def on_joint_state(self, m: JointState) -> None:
        if self.inputs:
            self.inputs.on_joint_state(m.name, list(m.position), list(m.velocity), self.stamp(m.header))

    def on_motor_command(self, m: Actuators) -> None:
        if self.inputs and len(m.velocity) >= 4:
            self.inputs.on_motor_command(self.stamp(m.header), m.velocity)

    def on_servo_state(self, m: Float64MultiArray) -> None:
        if self.inputs and len(m.data) >= 4:
            self.inputs.on_servo_state(m.data)

    def connect_policy(self) -> None:
        if not self.policy.connect():
            if self.ticks == 0 and self.arguments.controller == "jepa":
                self.get_logger().warn("JEPA policy server not reachable yet; retrying every second")
            return
        header = self.policy.header
        if header.get("kind") == "mpc_jepa":
            self.mpc = MPCClient(self.policy.connection, header)
        if self.inputs is None:
            self.inputs = GazeboInputs(header["observation_names"], self.sheet, header["history"], header["action_names"])
            if self.inputs.rate_interface:
                self.get_logger().info("rate-interface model: history requires /fmu/out/vehicle_rates_setpoint in PX4 DDS publications")
        self.get_logger().info(f"connected to the JEPA policy server ({header['history']}-step history)")
        if header.get("chunk", 1) > 1:
            self.get_logger().info(f"policy plans {header['chunk']} commands; reference preview at steps "
                                   f"{header['preview_steps']}")

    def now_us(self) -> int:
        return int(self.get_clock().now().nanoseconds / 1000)

    def seconds(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def command(self, command: int, param1: float = 0.0, param2: float = 0.0) -> None:
        message = VehicleCommand(command=command, param1=float(param1), param2=float(param2), target_system=1,
                                 target_component=1, source_system=1, source_component=1, from_external=True,
                                 timestamp=self.now_us())
        self.command_pub.publish(message)

    def set_phase(self, phase: str) -> None:
        if phase != self.phase:
            self.phase = phase
            self.phase_pub.publish(String(data=phase))
            self.get_logger().info(f"phase: {phase}")

    def set_controller(self, controller: str) -> None:
        if controller != self.controller:
            self.controller = controller
            self.controller_pub.publish(String(data=controller))
            self.get_logger().info(f"controller: {controller}")

    def normalized_thrust(self, newtons: float) -> float:
        """Collective thrust (N) -> PX4 normalized thrust, through Gazebo's rotor model and PX4's speed map."""
        prop = self.sheet["propulsion"]
        speed = math.sqrt(max(newtons, 0.0) / (4.0 * prop["thrust_constant"]))
        return (speed - prop["speed_map_min"]) / (prop["speed_map_max"] - prop["speed_map_min"])

    def publish_goal(self, goal):
        self.goal = tuple(float(x) for x in goal)
        self.goal_pub.publish(Float64MultiArray(data=list(self.goal)))

    def reference_at(self, t, feedback=False):
        offset, velocity, acceleration = self.mission.kinematics(t)
        world, heading = self.home_world
        if feedback and self.arguments.feedback == "px4":
            x, y, z, yaw_ned = self.home
            world, heading = np.array([y, x, -z]), math.pi/2-yaw_ned
        enu = lambda v: np.array([v[1], v[0], v[2]])
        goal = self.mission(t)[2]
        return np.concatenate((world+enu(offset), enu(velocity), enu(acceleration), [heading, 0.], goal))

    def step(self) -> None:
        if self.phase == "done":
            return
        now = self.seconds()
        self.ticks += 1
        if self.policy.connection is None and self.ticks % 100 == 0:
            self.connect_policy()
        position = self.position
        if (position is None or self.status is None or not (position.xy_valid and position.z_valid)
                or self.pose is None):
            self.mode_pub.publish(OffboardControlMode(position=True, timestamp=self.now_us()))
            self.setpoint_pub.publish(TrajectorySetpoint(position=[math.nan] * 3, yaw=math.nan,
                                                         timestamp=self.now_us()))
            return
        if self.home is None:
            self.home = (position.x, position.y, position.z, position.heading)
            w, x, y, z = self.pose[1]
            self.home_world = (self.pose[0].copy(), math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
            self.get_logger().info(f"home NED {np.round(self.home[:3], 3)}, heading {math.degrees(self.home[3]):.1f} "
                                   f"deg; Gazebo {np.round(self.home_world[0], 3)}, yaw "
                                   f"{math.degrees(self.home_world[1]):.1f} deg")
        armed = self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED
        if self.start is None:
            x0, y0, z0, heading = self.home
            self.mode_pub.publish(OffboardControlMode(position=True, timestamp=self.now_us()))
            self.setpoint_pub.publish(TrajectorySetpoint(position=[x0, y0, z0], yaw=heading, timestamp=self.now_us()))
            if self.ticks > 40 and self.ticks % 10 == 0:   # PX4 needs a setpoint stream before it accepts offboard
                self.set_phase("arming")
                self.command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
                self.command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
            if armed and self.status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD:
                self.start = now
                self.set_phase("climb")
                self.set_controller("px4")
            self.step_inputs(now)
            return

        t = now - self.start
        phase, offset, goal = self.mission(t)
        self.previous_goal = self.goal
        self.step_inputs(now)
        if offset is None:
            self.publish_goal(goal)
            self.land(armed)
            return
        new_phase = phase != self.phase
        self.set_phase(phase)
        north_east_up, velocity, acceleration = self.mission.kinematics(t)

        reference = self.reference_at(t)
        self.reference_pub.publish(Float64MultiArray(data=reference.tolist()))

        if self.controller == "fallback" and new_phase and self.calm(reference):
            self.set_controller("px4")
        requested = self.arguments.controller
        external = requested in EXTERNAL
        if phase not in TEST_PHASES or (self.controller != requested and external):
            self.integral[:] = 0.0       # the policy's integral starts when it takes over (or the test starts)
        command = self.run_policy(self.reference_at(t, feedback=True), t) if phase in (*TEST_PHASES, "settle") else None
        if external and phase in TEST_PHASES and self.controller != "fallback":
            reason = self.unsafe(reference, command)
            if reason is None:
                self.set_controller(requested)
                self.publish_goal(command[4:6] if len(command) == 6 else goal)
                self.fly_rates(command)
                return
            self.set_controller("fallback")
            self.get_logger().warn(f"JEPA control stopped: {reason}; PX4 position control takes over")
        elif self.controller in EXTERNAL:
            self.set_controller("px4")
        self.publish_goal(goal)
        self.fly_position(north_east_up, velocity, acceleration)

    def step_inputs(self, now: float) -> None:
        if self.inputs is not None:
            self.inputs.step(now, self.previous_goal)

    def reference_preview(self, mission_time: float, steps) -> np.ndarray:
        """``reference_at`` rows (feedback frame) ``steps`` control periods ahead, for the MPC and the policy."""
        period = self.policy.header["control_period"]
        return np.stack([self.reference_at(mission_time + step * period, feedback=True) for step in steps])

    def planned_command(self, mission_time: float):
        """While fresh answers are missing, the matching later command of the last plan; None once it runs out."""
        if self.plan is None:
            return None
        start, plan = self.plan
        step = int(round((mission_time - start) / self.policy.header["control_period"]))
        if not 1 <= step < len(plan):
            return None
        self.planned_steps += 1
        if self.planned_steps == 1 or self.planned_steps % 100 == 0:
            self.get_logger().warn(f"no fresh policy answer: flying step {step} of the last plan "
                                   f"({self.planned_steps} planned steps so far)")
        return plan[step]

    def run_policy(self, reference: np.ndarray, mission_time: float):
        """The policy's command for this step (also in shadow), or None."""
        if self.inputs is None or self.policy.connection is None:
            return None if self.mpc else self.planned_command(mission_time)
        window = self.inputs.window()
        if window is None:
            return None
        observations, actions, (position, velocity, quaternion) = window
        header = self.policy.header
        bound = np.asarray(header["integral_bound"])
        self.integral = np.clip(self.integral + (position - reference[:3]) * header["control_period"], -bound, bound)
        if self.mpc:
            preview = self.reference_preview(mission_time, range(1, header["horizon"] + 1))
            answer = self.mpc.request(observations, actions, np.r_[position, velocity, quaternion], preview, self.seconds())
        else:
            steps = header.get("preview_steps", [])
            preview = self.reference_preview(mission_time, steps)[:, :len(header["preview_columns"])] if steps else None
            answer = self.policy.request(observations, actions,
                                         np.concatenate((position, velocity, quaternion, reference[:11], self.integral)),
                                         preview)
            if answer is not None:
                plan, milliseconds = answer
                self.plan = (mission_time, plan)
                answer = plan[0], milliseconds
        if answer is None:
            return None if self.mpc else self.planned_command(mission_time)
        command, milliseconds = answer
        self.policy_pub.publish(Float64MultiArray(data=[*command[:4].tolist(), self.normalized_thrust(command[3]),
                                                        milliseconds, *command[4:].tolist()]))
        return command

    def tilt_and_error(self, reference: np.ndarray) -> tuple[float, float]:
        position, (_, x, y, _) = self.pose
        if self.arguments.feedback == "px4" and self.inputs and self.inputs.state() is not None:
            position, _, (_, x, y, _) = self.inputs.state()
            home = np.array([self.home[1], self.home[0], -self.home[2]])
            reference = reference.copy()
            reference[:3] += home-self.home_world[0]
        tilt = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y))))
        return tilt, float(np.linalg.norm(position - reference[:3]))

    def calm(self, reference: np.ndarray) -> bool:
        tilt, error = self.tilt_and_error(reference)
        return tilt < RESUME_TILT and error < RESUME_ERROR

    def unsafe(self, reference: np.ndarray, command) -> str | None:
        if command is None or not np.all(np.isfinite(command)):
            return f"MPC: {self.mpc.error}" if self.mpc is not None else "no answer from the policy server"
        if self.inputs and any(self.seconds()-self.inputs.sample_times.get(group, -1.) > .15 for group in ("imu", "odometry", "joints")):
            return "stale state observations"
        tilt, error = self.tilt_and_error(reference)
        height = self.pose[0][2] - self.home_world[0][2]
        if self.arguments.feedback == "px4" and self.position is not None:
            height = self.home[2]-self.position.z
        if tilt > MAX_TILT:
            return f"tilt {math.degrees(tilt):.0f} deg"
        if error > MAX_POSITION_ERROR:
            return f"position error {error:.2f} m"
        if height < MIN_HEIGHT:
            return f"height {height:.2f} m"
        return None

    def fly_rates(self, command: np.ndarray) -> None:
        rates = [float(np.clip(command[i], -MAX_RATE[i], MAX_RATE[i])) for i in range(3)]
        thrust = float(np.clip(self.normalized_thrust(command[3]), *THRUST_LIMITS))
        self.mode_pub.publish(OffboardControlMode(body_rate=True, timestamp=self.now_us()))

        self.rates_pub.publish(VehicleRatesSetpoint(roll=rates[0], pitch=-rates[1], yaw=-rates[2],
                                                    thrust_body=[0.0, 0.0, -thrust], timestamp=self.now_us()))

    def fly_position(self, north_east_up, velocity, acceleration) -> None:
        x0, y0, z0, heading = self.home
        ned = lambda v: [float(v[0]), float(v[1]), float(-v[2])]
        self.mode_pub.publish(OffboardControlMode(position=True, timestamp=self.now_us()))
        self.setpoint_pub.publish(TrajectorySetpoint(
            position=[x0 + north_east_up[0], y0 + north_east_up[1], z0 - north_east_up[2]],
            velocity=ned(velocity), acceleration=ned(acceleration), yaw=heading, timestamp=self.now_us()))

    def land(self, armed: bool) -> None:
        if self.landing_since is None:
            self.set_phase("landing")
            self.set_controller("px4")
            self.command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
            self.landing_since = self.seconds()
        elif not armed or self.seconds() - self.landing_since > 25.0:
            self.set_phase("done")

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--controller", choices=("px4", *EXTERNAL), default="px4",
                        help="px4: PX4 position control; jepa: the JEPA policy through PX4's rate loop; "
                             "mpc_*: the MPC server (mpc.py serve) through PX4's rate loop, with its joint goals")
    parser.add_argument("--altitude", type=float, default=1.5, help="hover height above take-off, m")
    parser.add_argument("--arm-only", type=float, default=30.0, help="seconds of trained-range arm motion, hovering")
    parser.add_argument("--arm-wide-cycles", type=int, default=2,
                        help="20 s cycles of large arm poses (L, down, reach), hovering; 0 skips them")
    parser.add_argument("--combined", type=float, default=30.0, help="seconds of arm and slow vehicle motion")
    parser.add_argument("--agile", type=float, default=20.0, help="seconds of agile vehicle motion with the arm")
    parser.add_argument("--policy-port", type=int, default=5765, help="port of sim2sim/policy_server.py")
    parser.add_argument("--feedback", choices=("gazebo", "px4"), default="gazebo")
    parser.add_argument("--trajectory", choices=("original", "circle", "figure8", "helix"), default="original")
    parser.add_argument("--trajectory-seed", type=int, default=0)
    arguments, ros_arguments = parser.parse_known_args()
    rclpy.init(args=ros_arguments)
    node = TestFlight(arguments)
    try:
        while rclpy.ok() and node.phase != "done":
            rclpy.spin_once(node, timeout_sec=0.1)
        for _ in range(10):                        # let ``done`` reach the recorder
            rclpy.spin_once(node, timeout_sec=0.05)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node.mpc:
            node.mpc.close()
        node.destroy_node()
        rclpy.try_shutdown()

if __name__ == "__main__":
    main()
