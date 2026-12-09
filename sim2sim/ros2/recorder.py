#!/usr/bin/env python3
'Record the raw Gazebo/PX4 streams of a sim-to-sim test flight to one .npz file.'

from __future__ import annotations

import argparse
from pathlib import Path
import signal

import numpy as np
import rclpy
from actuator_msgs.msg import Actuators
from nav_msgs.msg import Odometry
from px4_msgs.msg import VehicleRatesSetpoint, VehicleLocalPosition, VehicleAttitude, SensorCombined
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray, String

class Recorder(Node):
    def __init__(self, output: Path) -> None:
        super().__init__("jepa_recorder", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self.output = output
        self.rows: dict[str, list] = {key: [] for key in ("imu", "odometry", "rotors", "motor_cmd", "joints",
                                                           "servo_goal", "servo_state", "reference",
                                                           "policy_command", "rate_setpoint", "px4_position", "px4_attitude", "px4_imu")}
        self.phases: list[tuple[float, str]] = []
        self.controllers: list[tuple[float, str]] = []
        self.done = False
        sensor = qos_profile_sensor_data
        self.create_subscription(Imu, "/jepa/imu", self.on_imu, sensor)
        self.create_subscription(Odometry, "/jepa/odometry", self.on_odometry, sensor)
        self.create_subscription(JointState, "/jepa/joint_state", self.on_joint_state, sensor)
        self.create_subscription(Actuators, "/jepa/motor_speed_cmd", self.on_motor_cmd, sensor)
        self.create_subscription(Float64MultiArray, "/jepa/servo_goal", self.on_servo_goal, 10)
        self.create_subscription(Float64MultiArray, "/jepa/servo_state", self.on_servo_state, 10)
        self.create_subscription(String, "/jepa/test_phase", self.on_phase, 10)
        self.create_subscription(Float64MultiArray, "/jepa/reference", self.on_reference, 10)
        self.create_subscription(Float64MultiArray, "/jepa/policy_command", self.on_policy_command, 10)
        suffix = "_v" + str(VehicleRatesSetpoint.MESSAGE_VERSION) if getattr(VehicleRatesSetpoint, "MESSAGE_VERSION", 0) else ""
        self.create_subscription(VehicleRatesSetpoint, "/fmu/out/vehicle_rates_setpoint" + suffix,
                                 self.on_rate_setpoint, sensor)
        self.create_subscription(String, "/jepa/controller", self.on_controller, 10)
        for name, cls, callback in (("vehicle_local_position", VehicleLocalPosition, self.on_px4_position),
                                    ("vehicle_attitude", VehicleAttitude, self.on_px4_attitude),
                                    ("sensor_combined", SensorCombined, self.on_px4_imu)):
            version = getattr(cls, "MESSAGE_VERSION", 0)
            self.create_subscription(cls, "/fmu/out/"+name+(f"_v{version}" if version else ""), callback, sensor)
        self.create_timer(5.0, self.report)

    def stamp(self, header=None) -> float:
        if header is not None and (header.stamp.sec or header.stamp.nanosec):
            return header.stamp.sec + 1e-9 * header.stamp.nanosec
        return self.get_clock().now().nanoseconds * 1e-9

    def on_imu(self, m: Imu) -> None:
        a, w = m.linear_acceleration, m.angular_velocity
        self.rows["imu"].append([self.stamp(m.header), a.x, a.y, a.z, w.x, w.y, w.z])

    def on_px4_position(self, m):
        self.rows["px4_position"].append([self.stamp(), m.timestamp*1e-6, m.timestamp_sample*1e-6,
                                          m.x, m.y, m.z, m.vx, m.vy, m.vz,
                                          float(m.xy_valid and m.z_valid and m.v_xy_valid and m.v_z_valid)])

    def on_px4_attitude(self, m):
        self.rows["px4_attitude"].append([self.stamp(), m.timestamp*1e-6, m.timestamp_sample*1e-6, *list(m.q)])

    def on_px4_imu(self, m):
        self.rows["px4_imu"].append([self.stamp(), m.timestamp*1e-6, *list(m.accelerometer_m_s2), *list(m.gyro_rad)])

    def on_odometry(self, m: Odometry) -> None:
        p, q = m.pose.pose.position, m.pose.pose.orientation
        v, w = m.twist.twist.linear, m.twist.twist.angular
        self.rows["odometry"].append([self.stamp(m.header), p.x, p.y, p.z, q.w, q.x, q.y, q.z,
                                      v.x, v.y, v.z, w.x, w.y, w.z])

    def on_joint_state(self, m: JointState) -> None:
        names = [f"rotor_{i}_joint" for i in range(4)]
        if all(name in m.name for name in names) and m.velocity:
            self.rows["rotors"].append([self.stamp(m.header)] + [m.velocity[m.name.index(n)] for n in names])
        self.on_joints(m)

    def on_motor_cmd(self, m: Actuators) -> None:
        if len(m.velocity) >= 4:
            self.rows["motor_cmd"].append([self.stamp(m.header)] + list(m.velocity[:4]))

    def on_joints(self, m: JointState) -> None:
        names = ["joint_1", "joint_2"]
        if all(name in m.name for name in names):
            index = [m.name.index(n) for n in names]
            velocity = [m.velocity[i] for i in index] if m.velocity else [np.nan, np.nan]
            effort = [m.effort[i] for i in index] if m.effort else [np.nan, np.nan]
            self.rows["joints"].append([self.stamp(m.header)] + [m.position[i] for i in index] + velocity + effort)

    def on_servo_goal(self, m: Float64MultiArray) -> None:
        self.rows["servo_goal"].append([self.stamp()] + list(m.data[:2]))

    def on_servo_state(self, m: Float64MultiArray) -> None:
        self.rows["servo_state"].append([self.stamp()] + list(m.data[:4]))

    def on_reference(self, m: Float64MultiArray) -> None:
        self.rows["reference"].append([self.stamp()] + list(m.data))

    def on_policy_command(self, m: Float64MultiArray) -> None:
        self.rows["policy_command"].append([self.stamp()] + list(m.data))

    def on_rate_setpoint(self, m: VehicleRatesSetpoint) -> None:
        self.rows["rate_setpoint"].append([self.stamp(), m.roll, m.pitch, m.yaw, m.thrust_body[2]])

    def on_controller(self, m: String) -> None:
        self.controllers.append((self.stamp(), m.data))

    def on_phase(self, m: String) -> None:
        self.phases.append((self.stamp(), m.data))
        self.get_logger().info(f"phase {m.data} at {self.phases[-1][0]:.2f} s")
        if m.data == "done":
            self.done = True

    def report(self) -> None:
        self.get_logger().info("samples: " + ", ".join(f"{k} {len(v)}" for k, v in self.rows.items()))

    def save(self) -> None:
        self.output.parent.mkdir(parents=True, exist_ok=True)
        arrays = {key: np.asarray(rows, dtype=np.float64) for key, rows in self.rows.items()}
        np.savez_compressed(self.output, **arrays, phase_time=np.asarray([t for t, _ in self.phases]),
                            phase_name=np.asarray([name for _, name in self.phases]),
                            controller_time=np.asarray([t for t, _ in self.controllers]),
                            controller_name=np.asarray([name for _, name in self.controllers]))
        self.get_logger().info(f"saved {self.output}: " + ", ".join(f"{k} {len(v)}" for k, v in arrays.items()))

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    arguments, ros_arguments = parser.parse_known_args()
    rclpy.init(args=ros_arguments)
    node = Recorder(arguments.output)
    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    try:
        while rclpy.ok() and not node.done and not stop["now"]:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.save()
        node.destroy_node()
        rclpy.try_shutdown()

if __name__ == "__main__":
    main()
