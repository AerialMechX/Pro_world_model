from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import re
import shutil
import sys
import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]

import model_base as base  # noqa: E402

HARDWARE = REPOSITORY / "configs" / "hardware" / "tarot_real.yaml"

GENERATED = REPOSITORY / "sim2sim" / "generated" / "tarot_arm_ros2"

NAME = "tarot_arm_ros2"

UPDATE_RATE = 125             # Hz, controller_manager; a whole number of 4 ms physics steps

STOCK_SKID_BOTTOM = -0.227    # m, x500arm_base skids (0.015 m boxes centred at z = -0.2195)

GRIPPER_SERVO = {"stall_torque": 0.93, "no_load_speed": 81.0 * 2 * math.pi / 60, "stall_current": 1.8,
                 "current_limit": 0.5, "kp": 7.44, "kd": 0.0248, "ki": 0.0, "viscous_friction": 0.01,
                 "coulomb_friction": 0.02, "friction_smoothing_velocity": 0.05, "bus_rate": 20.0,
                 "command_latency": 0.004, "gear_ratio": 288.35, "motor_rotor_inertia": 1.0e-8}

def servo_sheet(values: dict) -> dict:
    """Per-joint servo parameters for the hardware plugin."""
    arm, servo = values["arm"], values["servo"]
    joints = {}
    for index, name in enumerate(("joint_1", "joint_2")):
        joints[name] = {**{k: servo[k] for k in ("stall_torque", "no_load_speed", "stall_current", "current_limit",
                                                  "kp", "kd", "ki", "viscous_friction", "coulomb_friction",
                                                  "friction_smoothing_velocity", "bus_rate", "command_latency")},
                        "lower_limit": arm["lower"][index], "upper_limit": arm["upper"][index],
                        "reflected_inertia": arm["reflected_rotor_inertia"]}
    from phy_simulator.config import load_system

    for index, joint in enumerate(load_system(HARDWARE).arm.joints):     # the firmware profile generator
        joints[("joint_1", "joint_2")[index]].update(profile_velocity=float(joint.servo.profile_velocity),
                                                       profile_acceleration=float(joint.servo.profile_acceleration))
    grip = dict(GRIPPER_SERVO, profile_velocity=0.0, profile_acceleration=0.0)
    grip["reflected_inertia"] = grip.pop("gear_ratio") ** 2 * grip.pop("motor_rotor_inertia")
    joints["gripper_left_joint"] = {**grip, "lower_limit": 0.0, "upper_limit": 0.8727}
    for joint in joints.values():
        joint["implicit_damping"] = joint["stall_torque"] / joint["no_load_speed"] + joint["viscous_friction"]
    return joints

def _inertial(mass: float, com, inertia, reflected: float = 0.0, axis: int = 1) -> str:
    """Full tensor; a servo's reflected rotor inertia is added as a thin disc about the joint axis
    (``axis`` 1 = y, 2 = z), which keeps the tensor physically valid (SDF has no joint armature)."""
    i = np.asarray(inertia, dtype=float).copy()
    disc = np.full(3, reflected / 2)
    disc[axis] = reflected
    i += np.diag(disc)
    return (f"<inertial><pose>{base._vector(com)} 0 0 0</pose><mass>{mass:.6g}</mass><inertia>"
            f"<ixx>{i[0, 0]:.6g}</ixx><ixy>{i[0, 1]:.6g}</ixy><ixz>{i[0, 2]:.6g}</ixz><iyy>{i[1, 1]:.6g}</iyy>"
            f"<iyz>{i[1, 2]:.6g}</iyz><izz>{i[2, 2]:.6g}</izz></inertia></inertial>")

def _stand(feet) -> str:
    """Leg extensions under the x500 skids down to the stand's feet: two posts and a skid per side."""
    feet = np.asarray(feet)
    bottom, half_length, side = float(feet[:, 2].min()), float(np.abs(feet[:, 0]).max()), float(np.abs(feet[:, 1]).max())
    if bottom >= STOCK_SKID_BOTTOM - 0.02:
        return ""                       # the stock stand is tall enough
    top, skid = STOCK_SKID_BOTTOM, 0.015
    length = top - (bottom + skid)
    colour = "<material><ambient>0.15 0.15 0.15 1</ambient><diffuse>0.15 0.15 0.15 1</diffuse></material>"
    parts = []
    for y in (side, -side):
        tag = "left" if y > 0 else "right"
        for x in (0.8 * half_length, -0.8 * half_length):
            pose = f"{x:.4f} {y:.4f} {top - length / 2:.4f} 0 0 0"
            geometry = f"<geometry><cylinder><radius>0.006</radius><length>{length:.4f}</length></cylinder></geometry>"
            name = f"stand_post_{tag}_{'front' if x > 0 else 'rear'}"
            parts.append(f'      <visual name="{name}_visual"><pose>{pose}</pose>{geometry}{colour}</visual>')
            parts.append(f'      <collision name="{name}_collision"><pose>{pose}</pose>{geometry}</collision>')
        pose = f"0 {y:.4f} {bottom + skid / 2:.4f} 0 0 0"
        geometry = f"<geometry><box><size>{2 * half_length:.4f} {skid} {skid}</size></box></geometry>"
        parts.append(f'      <visual name="stand_skid_{tag}_visual"><pose>{pose}</pose>{geometry}{colour}</visual>')
        parts.append(f'      <collision name="stand_skid_{tag}_collision"><pose>{pose}</pose>{geometry}</collision>')
    return "      <!-- Stand extension to the hardware configuration's landing contact points. -->\n" + "\n".join(parts)

def urdf(values: dict) -> str:
    arm, servos = values["cad_arm"], values["ros2_control"]["servos"]
    lower, upper = values["arm"]["lower"], values["arm"]["upper"]
    start = values["initial_joints"]
    meshes = GENERATED.parent.parent / "cad_arm" / "meshes"

    def link(name, mesh, pose="0 0 0"):
        return (f'  <link name="{name}"><visual><origin xyz="{pose}"/><geometry>'
                f'<mesh filename="file://{meshes / mesh}.stl"/></geometry></visual></link>\n')

    def joint(name, parent, child, xyz, axis, limits, effort):
        return (f'  <joint name="{name}" type="revolute"><parent link="{parent}"/><child link="{child}"/>'
                f'<origin xyz="{base._vector(xyz)}"/><axis xyz="{base._vector(axis)}"/>'
                f'<limit lower="{limits[0]:.4f}" upper="{limits[1]:.4f}" effort="{effort:g}" velocity="20"/></joint>\n')

    def control(name, servo=None, mimic=None, initial=0.0):
        lines = [f'    <joint name="{name}">']
        if servo is not None:
            lines.append('      <command_interface name="position"/>')

        lines.append(f'      <state_interface name="position"><param name="initial_value">{initial:.6g}</param>'
                     '</state_interface>')
        for state in ("velocity",) + (("effort", "current", "goal_position") if servo else ()):
            lines.append(f'      <state_interface name="{state}"/>')
        if servo is not None:
            for key in ("stall_torque", "no_load_speed", "stall_current", "current_limit", "kp", "kd", "ki",
                        "viscous_friction", "coulomb_friction", "friction_smoothing_velocity", "profile_velocity",
                        "profile_acceleration", "lower_limit", "upper_limit", "bus_rate", "command_latency",
                        "implicit_damping"):
                lines.append(f'      <param name="{key}">{servo[key]:.9g}</param>')
            lines.append('      <param name="coulomb_in_law">false</param>')
        else:
            lines.append(f'      <param name="mimic">{mimic}</param>')
            lines.append('      <param name="multiplier">-1</param>')
        lines.append("    </joint>")
        return "\n".join(lines) + "\n"

    finger = arm["finger_positions"]
    return (f'<?xml version="1.0"?>\n<!-- Generated by Pro_world_model/sim2sim/generate_ros2_control_model.py; '
            f'do not edit. -->\n<robot name="{NAME}">\n'
            + link("base_link", "base_link", base._vector(arm["shoulder_position"]))
            + link("arm_link_1", "link_1") + link("arm_link_2", "link_2")
            + link("gripper_left_finger", "left_finger") + link("gripper_right_finger", "right_finger")
            + joint("joint_1", "base_link", "arm_link_1", arm["shoulder_position"], (0, 1, 0), (lower[0], upper[0]), 10)
            + joint("joint_2", "arm_link_1", "arm_link_2", arm["elbow_position"], (0, 1, 0), (lower[1], upper[1]), 10)
            + joint("gripper_left_joint", "arm_link_2", "gripper_left_finger", finger["gripper_left_joint"],
                    arm["finger_axis"], (0.0, 0.8727), 5)
            + joint("gripper_right_joint", "arm_link_2", "gripper_right_finger", finger["gripper_right_joint"],
                    arm["finger_axis"], (-0.8727, 0.0), 5)
            + '  <ros2_control name="AerialArm" type="system">\n'
              f'    <hardware><plugin>{values["ros2_control"]["hardware"]}</plugin></hardware>\n'
            + control("joint_1", servos["joint_1"], initial=start["joint_1"])
            + control("joint_2", servos["joint_2"], initial=start["joint_2"])
            + control("gripper_left_joint", servos["gripper_left_joint"], initial=start["gripper_left_joint"])
            + control("gripper_right_joint", mimic="gripper_left_joint", initial=-start["gripper_left_joint"] + 0.0)
            + "  </ros2_control>\n</robot>\n")

def controllers(values: dict) -> str:
    return f"""# Generated by Pro_world_model/sim2sim/generate_ros2_control_model.py.
# The controller_manager inside Gazebo (gz_ros2_control). To run the real arm's controllers, put its
# controller file here with the same joint names (joint_1, joint_2, gripper_left_joint).
controller_manager:
  ros__parameters:
    update_rate: {UPDATE_RATE}
    use_sim_time: true
    joint_state_broadcaster:
      type: joint_state_broadcaster/JointStateBroadcaster
    arm_controller:
      type: position_controllers/JointGroupPositionController
    gripper_controller:
      type: position_controllers/JointGroupPositionController
    arm_trajectory_controller:
      type: joint_trajectory_controller/JointTrajectoryController

# Streamed servo goals (the MPC and test flights write /arm_controller/commands at 50-100 Hz).
arm_controller:
  ros__parameters:
    joints: [joint_1, joint_2]

gripper_controller:
  ros__parameters:
    joints: [gripper_left_joint]

# For planned motions (MoveIt and the like); spawned inactive, switch to it instead of arm_controller.
arm_trajectory_controller:
  ros__parameters:
    joints: [joint_1, joint_2]
    command_interfaces: [position]
    state_interfaces: [position, velocity]
"""

def state_publisher(robot: str) -> str:
    """robot_state_publisher parameters; gz_ros2_control reads robot_description from this node."""
    body = "\n".join("      " + line for line in robot.splitlines())
    return ("robot_state_publisher:\n  ros__parameters:\n    use_sim_time: true\n"
            f"    robot_description: |\n{body}\n")

def servo_test_world(model: str) -> str:
    """The model bolted to the world 1 m up (no PX4), for sim2sim/run_servo_step_test.sh."""
    model = re.sub(r"<\?xml.*?\?>|<!--.*?-->|</?sdf[^>]*>", "", model, flags=re.S)
    model = re.sub(r"<pose>0 0 [0-9.]+ 0 0 0</pose>", "<pose>0 0 1.0 0 0 0</pose>", model, count=1)
    model = model.replace("</model>", """  <joint name="world_fix" type="fixed"><parent>world</parent><child>base_link</child></joint>
  </model>""", 1)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!-- Generated by Pro_world_model/sim2sim/generate_ros2_control_model.py; do not edit. -->
<sdf version="1.9">
  <world name="servo_test">
    <physics type="ode"><max_step_size>0.004</max_step_size><real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>250</real_time_update_rate></physics>
    <gravity>0 0 -9.8</gravity>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
{model}
  </world>
</sdf>
"""

