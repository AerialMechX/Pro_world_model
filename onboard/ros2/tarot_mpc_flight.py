#!/usr/bin/env python3
"""Real-vehicle flight with the Tarot whole-body MPC (acados) over PX4 uXRCE-DDS.

    python3 tarot_mpc_flight.py --test hover              # SHADOW: PX4 flies, the MPC only computes and logs
    python3 tarot_mpc_flight.py --test hover --fly        # the MPC flies the test window

Sequence (heights above the take-off point):
  STREAM  position setpoints on the ground, then OFFBOARD + ARM (after you press Enter)
  CLIMB   PX4 position control to --alt                                 6 s
  HOVER   PX4 holds; the MPC starts computing (shadow)                    5 s
  TEST    --fly: MPC flies rates/thrust + arm goals; else PX4 flies the same reference
  SETTLE  PX4 position hold                                               4 s
  LAND    PX4 position-controlled descent to 0.3 m, then PX4 AUTO.LAND (touchdown detection, auto-disarm)
Safety:
  any check failing while the MPC flies -> PX4 position hold at the current position, SETTLE, LAND
  Ctrl+L in this terminal -> PX4 position control, land in place, disarm
  RC mode switch out of OFFBOARD -> this script stops commanding the vehicle (never requests OFFBOARD again)
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import select
import socket
import sys
import termios
import threading
import time
import tty

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from px4_msgs.msg import (HoverThrustEstimate, OffboardControlMode, SensorCombined, TrajectorySetpoint,
                          VehicleAcceleration, VehicleAngularVelocity, VehicleCommand, VehicleOdometry,
                          VehicleRatesSetpoint, VehicleStatus)
from sensor_msgs.msg import JointState
from std_msgs.msg import String

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if not (HERE / "mpc_jepa_client.py").exists():          # in the repository; the package carries its own copy
    sys.path.insert(1, str(HERE.parents[1] / "sim2sim/ros2"))
from px4_inputs import PX4Inputs, rotation  # noqa: E402
from mpc_jepa_client import MPCClient  # noqa: E402

RATE_HZ = 100.0
CLIMB_S, HOVER_S, SETTLE_S, LAND_S, RAMP_S = 6.0, 5.0, 4.0, 6.0, 3.0
LAND_HANDOVER_ALT = 0.3        # m above take-off: PX4 AUTO.LAND finishes the landing from here
TAKEOVER_WAIT_S = 3.0          # MPC must be ready within this time after TEST starts, else PX4 flies the test
SIGMA_GATE = 8.0               # refuse takeover if an input left 8 sigma of the training data in the last second
STALE_S = 0.12                 # sensor sample older than this while the MPC flies -> fallback
Q_LIMITS = ((0.26, 1.37), (-1.2, 1.0))   # operating arm range of the planner (rad)


def topic(base, message_type):
    version = getattr(message_type, "MESSAGE_VERSION", 0)
    return f"{base}_v{version}" if version else base


def ramp(x):
    x = min(max(x, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * x)


def minjerk(x):
    x = min(max(x, 0.0), 1.0)
    return 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5


class Mission:
    """Test reference: offset (north, east, up) from the hover point and joint goals, at test time s."""
    def __init__(self, a, heading, hold):
        self.a, self.heading, self.hold = a, heading, hold
        self.forward = np.array([math.cos(heading), math.sin(heading)])
        self.left = np.array([math.sin(heading), -math.cos(heading)])

    def __call__(self, s):
        a = self.a
        g = ramp(s / RAMP_S) * ramp((a.test_time - s) / RAMP_S) if 0 <= s <= a.test_time else 0.0
        f = l = 0.0
        q1, q2 = self.hold
        if a.test == "arm":
            q1 = q1 + g * a.arm_amplitude * math.sin(2 * math.pi * a.arm_frequency * s)
        elif a.test == "circle":
            th = a.speed / a.radius * s
            f, l = g * a.radius * math.cos(th), g * a.radius * math.sin(th)
        elif a.test == "line":
            f = g * a.length * math.sin(a.speed / a.length * s)
        ne = f * self.forward + l * self.left
        q1 = min(max(q1, Q_LIMITS[0][0]), Q_LIMITS[0][1])
        return np.array([ne[0], ne[1], 0.0]), (q1, q2)

    def kinematics(self, s, h=0.01):
        p0, p1, p2 = (self(s + k * h)[0] for k in (-1, 0, 1))
        return p1, (p2 - p0) / (2 * h), (p2 - 2 * p1 + p0) / h ** 2


class Flight(Node):
    def __init__(self, a):
        super().__init__("tarot_mpc_flight",
                         parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, a.sim_time)])
        self.a = a
        px4 = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        pub = lambda m, name: self.create_publisher(m, topic(name, m), px4)
        self.mode_pub = pub(OffboardControlMode, "/fmu/in/offboard_control_mode")
        self.setpoint_pub = pub(TrajectorySetpoint, "/fmu/in/trajectory_setpoint")
        self.rates_pub = pub(VehicleRatesSetpoint, "/fmu/in/vehicle_rates_setpoint")
        self.command_pub = pub(VehicleCommand, "/fmu/in/vehicle_command")
        self.goal_pub = self.create_publisher(JointState, "/jepa/arm/goal", 10)
        self.phase_pub = self.create_publisher(String, "/jepa/traj_phase", 10)
        self.controller_pub = self.create_publisher(String, "/jepa/controller", 10)
        sensor = qos_profile_sensor_data
        sub = lambda m, name, cb, q=sensor: self.create_subscription(m, topic(name, m), cb, q)
        sub(VehicleStatus, "/fmu/out/vehicle_status", self.on_status, px4)
        sub(VehicleOdometry, "/fmu/out/vehicle_odometry", self.on_odometry)
        sub(VehicleAcceleration, "/fmu/out/vehicle_acceleration", self.on_acceleration)
        if a.gyro_source == "angular_velocity":
            sub(VehicleAngularVelocity, "/fmu/out/vehicle_angular_velocity", self.on_angular_velocity)
        else:                                  # Gazebo SITL check: SITL does not publish vehicle_angular_velocity
            sub(SensorCombined, "/fmu/out/sensor_combined", self.on_sensor_combined)
        sub(VehicleRatesSetpoint, "/fmu/out/vehicle_rates_setpoint", self.on_px4_rates)
        sub(HoverThrustEstimate, "/fmu/out/hover_thrust_estimate", self.on_hover_thrust)
        arm_qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=50)
        self.create_subscription(JointState, "/jepa/arm/state", self.on_arm_state, arm_qos)
        self.create_subscription(JointState, "/jepa/arm/command", self.on_arm_command, arm_qos)

        self.header, self.mpc, self.inputs = None, None, None
        self.connect()
        if not (HERE / "input_stats.json").exists():
            raise SystemExit("input_stats.json missing: fly from the package that ./run.sh package builds")
        stats = json.loads((HERE / "input_stats.json").read_text())
        if self.header and stats["names"] != self.header["observation_names"]:
            raise SystemExit("input_stats.json does not match the MPC server's model; use the files of one package")
        self.stats_mean, self.stats_std = np.asarray(stats["mean"]), np.asarray(stats["std"])
        self.status, self.odom_raw = None, None
        self.phase, self.t_phase, self.controller = "WAIT", 0.0, "px4"
        self.home = None          # NED x, y, z on the ground, heading
        self.hover_ned = None     # NED hover point
        self.settle_ned = None
        self.mission = None
        self.hold = None
        self.abort = False
        self.last_command = None  # (time, command 6, solve ms)
        self.takeover_reason = ""
        self.sigma_history = []   # (time, max |sigma|, name)
        self.log = {k: [] for k in ("time", "phase", "controller", "observation", "action", "state", "reference",
                                    "mpc_command", "solve_ms", "sent", "sigma_max", "newtons_per_unit_thrust")}
        self.last_print = 0.0
        self.last_request = -1e9
        self.land_commanded = False
        self.started = False

    # ------------------------------------------------------------------ server
    def connect(self):
        try:
            connection = socket.create_connection(("127.0.0.1", self.a.port), timeout=2.0)
            data = b""
            while not data.endswith(b"\n"):
                chunk = connection.recv(65536)
                if not chunk:
                    raise ConnectionError("server closed")
                data += chunk
            connection.settimeout(None)
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError as error:
            self.get_logger().error(f"MPC server not reachable on 127.0.0.1:{self.a.port}: {error}")
            return
        self.header = json.loads(data.decode())
        self.mpc = MPCClient(connection, self.header)
        self.inputs = PX4Inputs(self.header["observation_names"], self.header["history"], self.a.mass,
                                self.a.ground_height, self.a.hover_thrust)

    # ------------------------------------------------------------------ inputs
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    @staticmethod
    def px4_age(m):
        return max(0.0, (int(m.timestamp) - int(getattr(m, "timestamp_sample", m.timestamp))) * 1e-6)

    def on_status(self, m):
        self.status = m

    def on_odometry(self, m):
        self.odom_raw = m
        if self.inputs and all(math.isfinite(v) for v in (*m.position, *m.q, *m.velocity)):
            self.inputs.on_odometry(self.now(), self.px4_age(m), m.position, m.q, m.velocity,
                                    m.velocity_frame == VehicleOdometry.VELOCITY_FRAME_BODY_FRD)

    def on_acceleration(self, m):
        if self.inputs:
            self.inputs.on_acceleration(self.now(), self.px4_age(m), m.xyz)

    def on_angular_velocity(self, m):
        if self.inputs:
            self.inputs.on_angular_velocity(self.now(), self.px4_age(m), m.xyz)

    def on_sensor_combined(self, m):
        if self.inputs:
            self.inputs.on_angular_velocity(self.now(), 0.0, m.gyro_rad)

    def on_px4_rates(self, m):
        if self.inputs:
            self.inputs.on_px4_rates_setpoint(self.now(), m.roll, m.pitch, m.yaw, m.thrust_body[2])

    def on_hover_thrust(self, m):
        if self.inputs:
            self.inputs.on_hover_thrust(m.hover_thrust, bool(m.valid))

    def on_arm_state(self, m):
        if self.inputs and len(m.position) >= 2:
            stamp = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
            self.inputs.on_arm_state(stamp, m.position, m.velocity or [0, 0], m.effort or [0, 0])

    def on_arm_command(self, m):
        if self.inputs and len(m.position) >= 2:
            self.inputs.on_arm_command(m.position)

    # ------------------------------------------------------------------ helpers
    def vehicle_command(self, command, p1=0.0, p2=0.0):
        self.command_pub.publish(VehicleCommand(command=command, param1=float(p1), param2=float(p2), target_system=1,
                                                target_component=1, source_system=1, source_component=1,
                                                from_external=True, timestamp=self.now_us()))

    def to(self, phase):
        self.phase, self.t_phase = phase, 0.0
        self.phase_pub.publish(String(data=phase))
        self.get_logger().info(f"-> {phase}")

    def set_controller(self, name, why=""):
        if name != self.controller:
            self.controller = name
            self.controller_pub.publish(String(data=name))
            self.get_logger().warn(f"controller: {name}{' (' + why + ')' if why else ''}")
            if name == "mpc":
                self.inputs.latched_hover_thrust = self.inputs.hover_thrust or self.a.hover_thrust
            else:
                self.inputs.latched_hover_thrust = None

    @property
    def armed(self):
        return self.status is not None and self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED

    @property
    def offboard(self):
        return self.status is not None and self.status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD

    def odometry_ned(self):
        m = self.odom_raw
        if m is None or not all(math.isfinite(v) for v in m.position):
            return None
        return np.array(m.position, dtype=float)

    def heading(self):
        w, x, y, z = self.odom_raw.q
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def ned_to_world(self, ned):
        """PX4 NED point -> model world (east, north, height above the floor)."""
        return np.array([ned[1], ned[0], -ned[2] + self.home[2] + self.a.ground_height])

    def fly_position(self, ned, velocity_ned=(0, 0, 0), acceleration_ned=(0, 0, 0)):
        self.mode_pub.publish(OffboardControlMode(position=True, timestamp=self.now_us()))
        self.setpoint_pub.publish(TrajectorySetpoint(position=[float(v) for v in ned],
                                                     velocity=[float(v) for v in velocity_ned],
                                                     acceleration=[float(v) for v in acceleration_ned],
                                                     yaw=float(self.home[3]), timestamp=self.now_us()))

    def fly_rates(self, command):
        rates = [float(np.clip(command[i], -self.a.max_rate[i], self.a.max_rate[i])) for i in range(3)]
        scale = self.inputs.thrust_scale()
        u = float(np.clip(command[3] / scale, *self.a.thrust_range))
        self.mode_pub.publish(OffboardControlMode(body_rate=True, timestamp=self.now_us()))
        self.rates_pub.publish(VehicleRatesSetpoint(roll=rates[0], pitch=-rates[1], yaw=-rates[2],
                                                    thrust_body=[0.0, 0.0, -u], timestamp=self.now_us()))
        self.inputs.on_flown(self.now(), [*rates, u * scale])
        return [*rates, u]

    def send_goal(self, q):
        q1 = min(max(float(q[0]), Q_LIMITS[0][0]), Q_LIMITS[0][1])
        q2 = min(max(float(q[1]), Q_LIMITS[1][0]), Q_LIMITS[1][1])
        m = JointState()
        m.header.stamp = self.get_clock().now().to_msg()
        m.name, m.position = ["joint_1", "joint_2"], [q1, q2]
        self.goal_pub.publish(m)

    def reference(self, s):
        """MPC reference row (world): position, velocity, acceleration, yaw, yaw rate, joints."""
        p, v, acc = self.mission.kinematics(s)
        world = self.ned_to_world(self.hover_ned + np.array([p[0], p[1], -p[2]]))
        enu = lambda x: np.array([x[1], x[0], x[2]])
        q = self.mission(s)[1]
        return np.concatenate((world, enu(v), enu(acc), [math.pi / 2 - self.home[3], 0.0], q))

    def sigma(self, row):
        z = np.abs((np.asarray(row) - self.stats_mean) / self.stats_std)
        i = int(np.argmax(z))
        return float(z[i]), self.header["observation_names"][i]

    def unsafe(self, command, reference):
        if command is None:
            return f"no fresh MPC answer ({self.mpc.error})"
        if not np.all(np.isfinite(command)):
            return "non-finite MPC command"
        now = self.now()
        ages = self.inputs.ages(now)
        for name in ("odometry", "joints"):
            if ages.get(name, 1e9) > STALE_S:
                return f"stale {name} ({ages.get(name, float('nan')) * 1e3:.0f} ms)"
        for name, sample in (("acceleration", self.inputs.acceleration), ("angular velocity", self.inputs.angular_velocity)):
            if sample is None or now - sample[0] > STALE_S:
                return f"stale {name}"
        position, _, q = self.inputs.state()
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (q[1] ** 2 + q[2] ** 2)))))
        if tilt > self.a.max_tilt:
            return f"tilt {tilt:.0f} deg"
        error = float(np.linalg.norm(position - reference[:3]))
        if error > self.a.max_error:
            return f"position error {error:.2f} m"
        if position[2] - self.a.ground_height < self.a.min_height:
            return f"height {position[2] - self.a.ground_height:.2f} m"
        hover = self.ned_to_world(self.hover_ned)
        if np.linalg.norm(position[:2] - hover[:2]) > self.a.box:
            return f"left the {self.a.box:.1f} m box"
        return None

    # ------------------------------------------------------------------ preflight
    def preflight(self, timeout=10.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.05)
            ready = (self.status is not None and self.odometry_ned() is not None and self.inputs is not None
                     and self.inputs.arm is not None and self.inputs.arm_goal is not None)
            if ready:
                break
        problems = []
        if self.header is None:
            problems.append("no MPC server (start it first)")
        if self.status is None:
            problems.append("no vehicle_status (DDS agent?)")
        if self.odometry_ned() is None:
            problems.append("no valid vehicle_odometry (VIO / EKF?)")
        if self.inputs is None or self.inputs.arm is None:
            problems.append("no /jepa/arm/state (start arm_follow.py)")
        elif self.inputs.arm_goal is None:
            problems.append("no /jepa/arm/command (arm_follow.py)")
        if self.armed:
            problems.append("vehicle already armed")
        if problems:
            return False, "; ".join(problems)
        _, q1, q2 = self.inputs.arm[:3]
        if not (Q_LIMITS[0][0] <= q1 <= Q_LIMITS[0][1] and Q_LIMITS[1][0] <= q2 <= Q_LIMITS[1][1]):
            return False, (f"arm at q1 {q1:.2f} q2 {q2:.2f} rad, outside the planner's range "
                           f"q1 {Q_LIMITS[0]} q2 {Q_LIMITS[1]}: move the arm, restart arm_follow.py")
        ned = self.odometry_ned()
        self.home = (ned[0], ned[1], ned[2], self.heading())
        self.inputs.z_up_ground = -ned[2]          # height input and reference share this ground level
        self.hover_ned = np.array([ned[0], ned[1], ned[2] - self.a.alt])
        self.hold = (q1, q2)
        self.mission = Mission(self.a, self.home[3], self.hold)
        return True, (f"position N {ned[0]:+.2f} E {ned[1]:+.2f} D {ned[2]:+.2f}, heading "
                      f"{math.degrees(self.home[3]):+.1f} deg, arm q1 {q1:.2f} q2 {q2:.2f} rad, model "
                      f"{len(self.header['observation_names'])} inputs, hover thrust "
                      f"{self.inputs.hover_thrust or self.a.hover_thrust:.3f}")

    def start(self):
        self.started = True
        self.to("STREAM")
        threading.Thread(target=self.kill_switch, daemon=True).start()
        self.create_timer(1.0 / RATE_HZ, self.step)

    def kill_switch(self):
        if not sys.stdin.isatty():
            self.get_logger().warn("KILL SWITCH UNAVAILABLE (stdin is not a terminal): use the RC")
            return
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while rclpy.ok():
                if select.select([sys.stdin], [], [], 0.2)[0] and sys.stdin.read(1) == "\x0c":
                    self.abort = True
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

    # ------------------------------------------------------------------ loop
    def step(self):
        dt = 1.0 / RATE_HZ
        self.t_phase += dt
        now = self.now()
        flying = self.controller == "mpc"
        reason = self.inputs.step(now, flying)
        if self.phase in ("DONE",):
            return
        if self.started and self.phase not in ("STREAM", "PILOT") and self.status is not None:
            if self.armed and not self.offboard and not self.land_commanded:
                self.set_controller("pilot", "RC switched PX4 out of OFFBOARD")
                self.to("PILOT")
            if not self.armed and self.phase not in ("STREAM",):
                self.get_logger().info("disarmed")
                self.to("DONE")
                return
        if self.abort:
            self.abort = False
            if self.phase in ("CLIMB", "HOVER", "TEST", "SETTLE"):
                ned = self.odometry_ned()
                self.settle_ned = ned.copy() if ned is not None else self.hover_ned.copy()
                self.set_controller("px4", "Ctrl+L")
                self.get_logger().warn(f"*** Ctrl+L: landing in place from {-(self.settle_ned[2] - self.home[2]):.2f} m")
                self.to("ABORT")

        reference, command, sent = None, None, None
        x0, y0, z0, _ = self.home
        if self.phase == "STREAM":
            self.fly_position([x0, y0, z0])
            self.send_goal(self.hold)
            if self.t_phase >= 1.0 and not (self.offboard and self.armed) and self.t_phase - self.last_request >= 1.0:
                self.last_request = self.t_phase
                self.vehicle_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
                self.vehicle_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
            if self.offboard and self.armed and self.t_phase >= 1.5:
                self.to("CLIMB")
        elif self.phase == "CLIMB":
            s = minjerk(self.t_phase / CLIMB_S)
            self.fly_position([x0, y0, z0 - self.a.alt * s])
            self.send_goal(self.hold)
            if self.t_phase >= CLIMB_S:
                self.to("HOVER")
        elif self.phase == "HOVER":
            self.fly_position(self.hover_ned)
            self.send_goal(self.hold)
            reference = self.reference(0.0)
            command = self.request(reference, 0.0)
            if self.t_phase >= HOVER_S:
                self.to("TEST")
        elif self.phase == "TEST":
            s = self.t_phase
            reference = self.reference(s)
            command = self.request(reference, s)
            p, v, acc = self.mission.kinematics(s)
            if self.a.fly and self.controller == "px4" and s <= TAKEOVER_WAIT_S:
                why = self.takeover_blocker(command, reference)
                if why is None:
                    self.set_controller("mpc", "takeover")
                elif s + dt > TAKEOVER_WAIT_S:
                    self.get_logger().warn(f"MPC not ready after {TAKEOVER_WAIT_S:.0f} s ({why}); PX4 flies the test")
            if self.controller == "mpc":
                why = self.unsafe(command, reference)
                if why is None:
                    sent = self.fly_rates(command)
                    self.send_goal(command[4:6])
                else:
                    ned = self.odometry_ned()
                    self.settle_ned = ned.copy() if ned is not None else self.hover_ned.copy()
                    self.set_controller("px4", f"FALLBACK: {why}")
                    self.to("SETTLE")
            if self.phase == "TEST" and self.controller == "px4":
                self.fly_position(self.hover_ned + np.array([p[0], p[1], -p[2]]), [v[0], v[1], -v[2]],
                                  [acc[0], acc[1], -acc[2]])
                self.send_goal(self.mission(s)[1])
            if self.phase == "TEST" and s >= self.a.test_time:
                self.settle_ned = self.hover_ned.copy()
                self.set_controller("px4", "test finished")
                self.to("SETTLE")
        elif self.phase == "SETTLE":
            self.fly_position(self.settle_ned)
            self.send_goal(self.hold)
            if self.t_phase >= SETTLE_S:
                self.to("LAND")
        elif self.phase in ("LAND", "ABORT"):
            start_height = max(-(self.settle_ned[2] - z0), LAND_HANDOVER_ALT)
            duration = max(LAND_S * (start_height - LAND_HANDOVER_ALT) / max(self.a.alt, 1e-3), 1.5)
            s = minjerk(self.t_phase / duration)
            height = start_height + (LAND_HANDOVER_ALT - start_height) * s
            self.send_goal(self.hold)
            if not self.land_commanded:
                self.fly_position([self.settle_ned[0], self.settle_ned[1], z0 - height])
                if self.t_phase >= duration + 0.5:
                    self.land_commanded = True
                    self.vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                    self.get_logger().info("PX4 AUTO.LAND: touchdown and disarm by PX4")
        elif self.phase == "PILOT":
            ned = self.odometry_ned()
            if ned is not None:
                self.fly_position(ned)          # ignored by PX4 outside OFFBOARD; never re-requested
            self.send_goal(self.hold)
        self.record(now, reason, reference, command, sent)

    def request(self, reference, s):
        window = self.inputs.window()
        if window is None or self.mpc is None:
            return None
        observations, actions, (position, velocity, q) = window
        preview = np.stack([self.reference(s + k * self.header["control_period"])
                            for k in range(1, self.header["horizon"] + 1)])
        answer = self.mpc.request(observations, actions, np.r_[position, velocity, q], preview, self.now())
        sig = self.sigma(observations[-1])
        self.sigma_history = [x for x in self.sigma_history if self.now() - x[0] < 1.0] + [(self.now(), *sig)]
        if answer is None:
            self.last_command = None
            return None
        self.last_command = (self.now(), answer[0], answer[1])
        return np.asarray(answer[0], dtype=float)

    def takeover_blocker(self, command, reference):
        if self.inputs.hover_thrust is None and not self.a.sim_time:
            return "PX4 hover thrust estimate not valid yet"
        worst = max(self.sigma_history, key=lambda x: x[1], default=(0, 0.0, ""))
        if worst[1] > SIGMA_GATE:
            return f"input {worst[2]} at {worst[1]:.1f} sigma of the training data"
        return self.unsafe(command, reference)

    def record(self, now, reason, reference, command, sent):
        window = self.inputs.window() if self.inputs else None
        if window is not None:
            self.log["time"].append(now); self.log["phase"].append(self.phase); self.log["controller"].append(self.controller)
            self.log["observation"].append(window[0][-1]); self.log["action"].append(window[1][-1])
            pos, vel, q = window[2]
            self.log["state"].append(np.r_[pos, vel, q])
            self.log["reference"].append(reference if reference is not None else np.full(13, np.nan))
            self.log["mpc_command"].append(command if command is not None else np.full(6, np.nan))
            self.log["solve_ms"].append(self.last_command[2] if self.last_command else np.nan)
            self.log["sent"].append(sent if sent is not None else np.full(4, np.nan))
            self.log["sigma_max"].append(self.sigma_history[-1][1] if self.sigma_history else np.nan)
            self.log["newtons_per_unit_thrust"].append(self.inputs.thrust_scale())
        if now - self.last_print >= 1.0:
            self.last_print = now
            if window is None:
                self.get_logger().info(f"[{self.phase}] inputs: {reason or 'filling history'}")
                return
            pos, vel, q = window[2]
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (q[1] ** 2 + q[2] ** 2)))))
            err = float(np.linalg.norm(pos - reference[:3])) if reference is not None else float("nan")
            worst = max(self.sigma_history, key=lambda x: x[1], default=(0, float("nan"), "-"))
            ms = self.last_command[2] if self.last_command else float("nan")
            self.get_logger().info(
                f"[{self.phase}] ctrl {self.controller} | height {pos[2] - self.a.ground_height:.2f} m | tilt {tilt:4.1f} deg"
                f" | err {err:.3f} m | MPC {ms:5.1f} ms ({self.mpc.error if self.mpc else 'no server'}) | worst input "
                f"{worst[2]} {worst[1]:.1f} sigma | hover u {self.inputs.latched_hover_thrust or self.inputs.hover_thrust or float('nan'):.3f}")

    def save(self):
        if not self.log["time"]:
            return None
        out = Path(self.a.log_dir).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        path = out / time.strftime(f"flight_%Y%m%d_%H%M%S_{self.a.test}_{'fly' if self.a.fly else 'shadow'}.npz")
        np.savez_compressed(path, **{k: np.asarray(v) for k, v in self.log.items()},
                            observation_names=np.asarray(self.header["observation_names"]),
                            args_json=json.dumps(vars(self.a)), header_json=json.dumps(self.header))
        return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fly", action="store_true", help="let the MPC fly the test window (default: shadow)")
    p.add_argument("--test", choices=("hover", "arm", "circle", "line"), default="hover")
    p.add_argument("--test-time", type=float, default=20.0, help="s")
    p.add_argument("--alt", type=float, default=1.2, help="hover height above take-off, m")
    p.add_argument("--radius", type=float, default=0.3, help="circle radius, m")
    p.add_argument("--length", type=float, default=0.4, help="line half-length, m")
    p.add_argument("--speed", type=float, default=0.2, help="circle/line speed, m/s")
    p.add_argument("--arm-amplitude", type=float, default=0.15, help="shoulder sine amplitude, rad")
    p.add_argument("--arm-frequency", type=float, default=0.2, help="shoulder sine frequency, Hz")
    p.add_argument("--mass", type=float, default=2.85, help="flying mass, kg (planner model)")
    p.add_argument("--ground-height", type=float, default=0.22,
                   help="height of the body origin (54 mm below the FC) above the floor when landed, m")
    p.add_argument("--hover-thrust", type=float, default=0.44,
                   help="PX4 MPC_THR_HOVER, used until PX4's hover-thrust estimate is valid")
    p.add_argument("--max-tilt", type=float, default=25.0, help="deg")
    p.add_argument("--max-error", type=float, default=0.5, help="position error to the reference, m")
    p.add_argument("--min-height", type=float, default=0.5, help="above take-off, m")
    p.add_argument("--box", type=float, default=1.2, help="horizontal distance from the hover point, m")
    p.add_argument("--max-rate", type=float, nargs=3, default=[2.0, 2.0, 1.0], help="rad/s roll pitch yaw")
    p.add_argument("--thrust-range", type=float, nargs=2, default=[0.12, 0.85], help="PX4 normalized thrust")
    p.add_argument("--port", type=int, default=5765)
    p.add_argument("--log-dir", default="~/tarot_mpc_logs")
    p.add_argument("--sim-time", action="store_true", help="Gazebo SITL check only")
    p.add_argument("--gyro-source", choices=("angular_velocity", "sensor_combined"), default="angular_velocity",
                   help="sensor_combined only for the Gazebo SITL check")
    p.add_argument("--no-confirm", action="store_true", help="Gazebo SITL check only: no Enter prompt")
    a = p.parse_args()
    if not 0.6 <= a.alt <= 2.0:
        p.error("--alt must be 0.6-2.0 m")
    if a.speed > 0.5 or a.radius > 0.8 or a.length > 0.8 or a.arm_amplitude > 0.4:
        p.error("test too aggressive for a first deployment (speed <= 0.5, radius/length <= 0.8, arm <= 0.4)")
    rclpy.init()
    node = Flight(a)
    ok, why = node.preflight()
    print(f"\n  PREFLIGHT: {'OK' if ok else 'REFUSED'} -- {why}")
    print(f"  TEST {a.test} for {a.test_time:.0f} s at {a.alt:.2f} m | {'MPC FLIES the test' if a.fly else 'SHADOW: PX4 flies, MPC computes'}")
    if not ok:
        node.destroy_node(); rclpy.shutdown(); return
    try:
        if not (a.no_confirm and a.sim_time):
            input("\n  >>> Props will spin. RC ready (mode switch = take over). Press Enter to ARM + OFFBOARD + take off ")
    except (KeyboardInterrupt, EOFError):
        print("  not started"); node.destroy_node(); rclpy.shutdown(); return
    node.start()
    try:
        while rclpy.ok() and node.phase != "DONE":
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        print("\n  Ctrl+C: the script stops; PX4 leaves OFFBOARD on its own (failsafe). Take over with the RC.")
    finally:
        path = node.save()
        if path:
            print(f"  log: {path}")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
