#!/usr/bin/env python3
"The JEPA flight nodes' arm topics on top of ros2_control, in Gazebo or on the real arm."

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import rclpy
from control_msgs.msg import DynamicJointState
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray

PARAMS = Path(os.environ.get("JEPA_GAZEBO_PARAMS",
                             Path(__file__).resolve().parents[1] / "generated" / "tarot_arm_ros2" / "params.json"))

class ArmInterface(Node):
    def __init__(self, arguments: argparse.Namespace) -> None:
        super().__init__("jepa_arm_interface",
                         parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, arguments.sim_time)])
        sheet = json.loads(PARAMS.read_text())
        control = sheet["ros2_control"]
        self.arm_joints = arguments.arm_joints or control["arm_joints"]
        self.torque_constant = float(sheet["servo"]["torque_constant"])
        self.gripper_goal = float(control["gripper_open"])
        self.sent: list[float] | None = None
        self.arm = self.create_publisher(Float64MultiArray, control["arm_command_topic"], 10)
        self.gripper = self.create_publisher(Float64MultiArray, control["gripper_command_topic"], 10)
        self.joint_state = self.create_publisher(JointState, "/jepa/joint_state", 10)
        self.servo_state = self.create_publisher(Float64MultiArray, "/jepa/servo_state", 10)
        self.create_subscription(Float64MultiArray, "/jepa/servo_goal", self.on_goal, 10)
        self.create_subscription(Float64, "/jepa/gripper_goal", self.on_gripper_goal, 10)
        self.create_subscription(JointState, "/joint_states", self.on_joint_states, 10)
        self.create_subscription(DynamicJointState, "/dynamic_joint_states", self.on_dynamic, 10)
        self.create_timer(0.5, self.send_gripper)
        self.get_logger().info(f"arm joints {self.arm_joints} -> joint_1, joint_2; commands on "
                               f"{control['arm_command_topic']}; gripper held at {self.gripper_goal:.3f} rad")

    def on_goal(self, message: Float64MultiArray) -> None:
        self.sent = [float(message.data[0]), float(message.data[1])]
        self.arm.publish(Float64MultiArray(data=self.sent))

    def on_gripper_goal(self, message: Float64) -> None:
        self.gripper_goal = float(message.data)
        self.send_gripper()

    def send_gripper(self) -> None:
        self.gripper.publish(Float64MultiArray(data=[self.gripper_goal]))

    def on_joint_states(self, message: JointState) -> None:
        if not all(name in message.name for name in self.arm_joints):
            return
        index = [message.name.index(name) for name in self.arm_joints]
        pick = lambda values: [float(values[i]) for i in index] if len(values) == len(message.name) else []
        self.joint_state.publish(JointState(header=message.header, name=["joint_1", "joint_2"],
                                            position=pick(message.position), velocity=pick(message.velocity),
                                            effort=pick(message.effort)))

    def on_dynamic(self, message: DynamicJointState) -> None:
        goals, currents = [], []
        for joint, name in enumerate(self.arm_joints):
            if name not in message.joint_names:
                return
            values = message.interface_values[message.joint_names.index(name)]
            state = dict(zip(values.interface_names, values.values))
            if "goal_position" in state:
                goals.append(float(state["goal_position"]))
            elif self.sent is not None:
                goals.append(self.sent[joint])
            else:
                goals.append(float(state.get("position", 0.0)))
            if "current" in state:
                currents.append(float(state["current"]))
            else:
                currents.append(float(state.get("effort", 0.0)) / self.torque_constant)
        self.servo_state.publish(Float64MultiArray(data=goals + currents))

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm-joints", nargs=2, help="ros2_control names of the shoulder and elbow joints")
    parser.add_argument("--no-sim-time", dest="sim_time", action="store_false", help="real arm: wall clock")
    arguments, ros_arguments = parser.parse_known_args()
    rclpy.init(args=ros_arguments)
    node = ArmInterface(arguments)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

if __name__ == "__main__":
    main()
