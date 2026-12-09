'Gazebo copy of the real Tarot aerial manipulator, driven through ros2_control like the real arm.'

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))
sys.path.insert(0, str(REPOSITORY / "sim2sim"))
import model_base as base  # noqa: E402
import arm_model as r2c  # noqa: E402

HARDWARE = REPOSITORY / "configs" / "hardware" / "tarot_real.yaml"
GENERATED = REPOSITORY / "sim2sim" / "generated" / "tarot_arm_ros2"
NAME = "tarot_arm_ros2"
AIRFRAME = "4026_gz_tarot_arm_ros2"
YAW_RATE_P = 0.15            # identified on the flights and used for collection (PX4 default 0.2)

FOLDED = (0.754, -0.508)
ARM_CENTRE = (0.80, -0.30)
FINGER = {"length": 0.04, "offset": 0.012, "mass": 0.0005}

def tarot_sheet() -> dict:
    r2c.HARDWARE = HARDWARE                         # servo_sheet reads the profile generator from it
    values = base.sheet(HARDWARE)
    values["source"] = f"{HARDWARE.relative_to(REPOSITORY)} (real Tarot, flight-identified)"
    values["model_name"], values["airframe"] = NAME, AIRFRAME
    values["servo"]["stall_current"] = values["servo"]["stall_torque"] / values["servo"]["torque_constant"]
    arm = values["arm"]
    end = np.asarray(arm["end_effector_position"], dtype=float)
    finger_q = [0.0, 0.8727]
    values["ros2_control"] = {
        "hardware": "aerial_arm_gz/DynamixelServoSystem", "update_rate": r2c.UPDATE_RATE,
        "arm_joints": ["joint_1", "joint_2"], "gripper_joint": "gripper_left_joint",
        "gripper_open": 0.8727, "gripper_closed": 0.0,
        "arm_command_topic": "/arm_controller/commands", "gripper_command_topic": "/gripper_controller/commands",
        "servos": r2c.servo_sheet(values),

        "opening_grid_q": finger_q,
        "opening_grid": [2 * FINGER["offset"] + 2 * FINGER["length"] * np.sin(q) for q in finger_q],
    }
    values["gripper"]["opening"] = values["ros2_control"]["opening_grid"][-1]
    finger_inertia = [1e-8, 1e-8, 1e-8]
    values["tarot_arm"] = {
        "shoulder_position": arm["shoulder_position"], "elbow_position": arm["elbow_position"],
        "end_effector_position": end.tolist(),
        "finger_positions": {"gripper_left_joint": (end + [0, FINGER["offset"], 0]).tolist(),
                             "gripper_right_joint": (end - [0, FINGER["offset"], 0]).tolist()},
        "finger_axis": [0.0, 0.0, 1.0],
        "links": {"link_1": {"mass": arm["link_mass"][0], "com": arm["link_com"][0], "inertia": np.diag(arm["link_inertia"][0]).tolist(),
                             "length": float(arm["elbow_position"][0])},
                  "link_2": {"mass": arm["link_mass"][1], "com": arm["link_com"][1], "inertia": np.diag(arm["link_inertia"][1]).tolist(),
                             "length": float(end[0])},
                  "left_finger": {"mass": FINGER["mass"], "com": [FINGER["length"] / 2, 0, 0], "inertia": np.diag(finger_inertia).tolist()},
                  "right_finger": {"mass": FINGER["mass"], "com": [FINGER["length"] / 2, 0, 0], "inertia": np.diag(finger_inertia).tolist()}},
    }
    from phy_simulator.config import load_system

    feet = np.asarray(load_system(HARDWARE).airframe.landing_contact_points)
    shoulder_z = float(arm["shoulder_position"][2])
    values["stand"] = {"bottom": float(feet[:, 2].min()), "feet": feet.tolist(),
                       "arm_lowest_point": {"z": shoulder_z - float(arm["elbow_position"][0]) - float(end[0])}}
    values["initial_joints"] = {"joint_1": FOLDED[0], "joint_2": FOLDED[1], "gripper_left_joint": 0.0}
    values["flight_arm"] = {"folded": list(FOLDED), "centre": list(ARM_CENTRE)}
    return values

def _box_link(name: str, length: float, width: float, colour: str, collide: bool = True) -> str:
    """A box from the joint along the link's x axis."""
    pose = f"{length / 2:.4f} 0 0 0 0 0"
    geometry = f"<geometry><box><size>{length:.4f} {width:.4f} {width:.4f}</size></box></geometry>"
    material = f"<material><ambient>{colour}</ambient><diffuse>{colour}</diffuse></material>"
    text = f'      <visual name="{name}_visual"><pose>{pose}</pose>{geometry}{material}</visual>'
    if collide:
        text += f'\n      <collision name="{name}_collision"><pose>{pose}</pose>{geometry}</collision>'
    return text

def model_sdf(values: dict) -> str:
    prop, arm, servos = values["propulsion"], values["tarot_arm"], values["ros2_control"]["servos"]
    frame_parts, sensors = base._base_link_parts(base.SOURCE_MODEL.read_text())
    rotor_mass = 4 * 0.016076923076923075
    positions = np.asarray(prop["rotor_positions"])
    base_inertia = np.asarray(values["airframe_inertia"]) - rotor_mass / 4 * np.array([
        np.sum(positions[:, 1] ** 2 + positions[:, 2] ** 2), np.sum(positions[:, 0] ** 2 + positions[:, 2] ** 2),
        np.sum(positions[:, 0] ** 2 + positions[:, 1] ** 2)])
    directions = ["ccw" if s > 0 else "cw" for s in prop["spin_directions"]]
    links = arm["links"]
    lower, upper = values["arm"]["lower"], values["arm"]["upper"]

    def joint(name, parent, child, pose, axis, limits, servo, effort=10.0):
        dynamics = ""
        if servo is not None:
            dynamics = (f"\n        <!-- Back-EMF + viscous (implicit) and Coulomb friction of the servo; the plugin applies "
                        f"the rest of its law. -->\n        <dynamics><damping>{servo['implicit_damping']:.5f}</damping>"
                        f"<friction>{servo['coulomb_friction']:.4f}</friction></dynamics>")
        return f"""
    <joint name="{name}" type="revolute">
      <pose relative_to="{parent}">{base._vector(pose)} 0 0 0</pose>
      <parent>{parent}</parent><child>{child}</child>
      <axis><xyz>{base._vector(axis)}</xyz>
        <limit><lower>{limits[0]:.4f}</lower><upper>{limits[1]:.4f}</upper><effort>{effort:g}</effort>
          <velocity>20</velocity></limit>{dynamics}
      </axis>
    </joint>"""

    finger, axis = arm["finger_positions"], arm["finger_axis"]
    grip = servos["gripper_left_joint"]
    shoulder = arm["shoulder_position"]
    mount = "<geometry><box><size>0.05 0.06 0.04</size></box></geometry>"
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!-- Generated by Pro_world_model/sim2sim/generate_tarot_model.py; do not edit. -->
<sdf version="1.9">
  <model name="{NAME}">
    <pose>0 0 {-values['stand']['bottom'] + 0.02:.3f} 0 0 0</pose>
    <self_collide>false</self_collide>
    <static>false</static>
    <link name="base_link">
      {base._inertial(values['airframe_mass'] - rotor_mass, values['airframe_com'], base_inertia)}
{frame_parts}
{r2c._stand(values['stand']['feet'])}
      <visual name="arm_mount_visual"><pose>{base._vector(shoulder)} 0 0 0</pose>{mount}
        <material><ambient>0.3 0.3 0.32 1</ambient><diffuse>0.3 0.3 0.32 1</diffuse></material>
      </visual>
{sensors}
    </link>
{''.join(base._rotor(i, positions[i], directions[i]) for i in range(4))}
    <link name="arm_link_1">
      <pose relative_to="joint_1">0 0 0 0 0 0</pose>
      {r2c._inertial(links['link_1']['mass'], links['link_1']['com'], links['link_1']['inertia'],
                     servos['joint_1']['reflected_inertia'])}
{_box_link('link_1', links['link_1']['length'], 0.03, '0.16 0.47 0.84 1')}
    </link>
    {joint('joint_1', 'base_link', 'arm_link_1', shoulder, (0, 1, 0), (lower[0], upper[0]), servos['joint_1'])}
    <link name="arm_link_2">
      <pose relative_to="joint_2">0 0 0 0 0 0</pose>
      {r2c._inertial(links['link_2']['mass'], links['link_2']['com'], links['link_2']['inertia'],
                     servos['joint_2']['reflected_inertia'])}
{_box_link('link_2', links['link_2']['length'], 0.025, '0.92 0.41 0.2 1')}
    </link>
    {joint('joint_2', 'arm_link_1', 'arm_link_2', arm['elbow_position'], (0, 1, 0), (lower[1], upper[1]),
           servos['joint_2'])}
    <link name="gripper_left_finger">
      <pose relative_to="gripper_left_joint">0 0 0 0 0 0</pose>
      {r2c._inertial(links['left_finger']['mass'], links['left_finger']['com'], links['left_finger']['inertia'],
                     grip['reflected_inertia'], axis=2)}
{_box_link('left_finger', FINGER['length'], 0.006, '0.1 0.69 0.48 1', collide=False)}
    </link>
    {joint('gripper_left_joint', 'arm_link_2', 'gripper_left_finger', finger['gripper_left_joint'], axis,
           (0.0, 0.8727), grip)}
    <link name="gripper_right_finger">
      <pose relative_to="gripper_right_joint">0 0 0 0 0 0</pose>
      {r2c._inertial(links['right_finger']['mass'], links['right_finger']['com'], links['right_finger']['inertia'])}
{_box_link('right_finger', FINGER['length'], 0.006, '0.91 0.48 0.64 1', collide=False)}
    </link>
    {joint('gripper_right_joint', 'arm_link_2', 'gripper_right_finger', finger['gripper_right_joint'], axis,
           (-0.8927, 0.02), None, effort=5.0)}
{''.join(base._motor_plugin(i, directions[i], prop) for i in range(4))}
    <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
      <odom_topic>/model/{NAME}_0/odometry</odom_topic>
      <odom_frame>odom</odom_frame>
      <robot_base_frame>base_link</robot_base_frame>
      <dimensions>3</dimensions>
      <odom_publish_frequency>250</odom_publish_frequency>
    </plugin>
    <!-- Rotor speeds only: the arm's joint states come from ros2_control's joint_state_broadcaster. -->
    <plugin filename="gz-sim-joint-state-publisher-system" name="gz::sim::systems::JointStatePublisher">
      <topic>/model/{NAME}_0/joint_state</topic>
      <joint_name>rotor_0_joint</joint_name><joint_name>rotor_1_joint</joint_name>
      <joint_name>rotor_2_joint</joint_name><joint_name>rotor_3_joint</joint_name>
    </plugin>
    <plugin filename="gz_ros2_control-system" name="gz_ros2_control::GazeboSimROS2ControlPlugin">
      <parameters>{GENERATED / 'controllers.yaml'}</parameters>
    </plugin>
  </model>
</sdf>
"""

def urdf(values: dict) -> str:
    """robot_description: the same joints and the ros2_control block of the CAD arm's URDF, box visuals."""
    arm, servos = values["tarot_arm"], values["ros2_control"]["servos"]
    lower, upper = values["arm"]["lower"], values["arm"]["upper"]
    start = values["initial_joints"]
    text = r2c.urdf({**values, "cad_arm": {**arm, "shoulder_position": arm["shoulder_position"]}})

    sizes = {"base_link": (0.05, 0.06, 0.04, 0.0), "arm_link_1": (arm["links"]["link_1"]["length"], 0.03, 0.03, None),
             "arm_link_2": (arm["links"]["link_2"]["length"], 0.025, 0.025, None),
             "gripper_left_finger": (FINGER["length"], 0.006, 0.006, None),
             "gripper_right_finger": (FINGER["length"], 0.006, 0.006, None)}
    for name, (length, width, height, centre) in sizes.items():
        x = length / 2 if centre is None else centre
        origin = (base._vector(arm["shoulder_position"]) if name == "base_link" else f"{x:.4f} 0 0")
        text = re.sub(rf'<link name="{name}">.*?</link>',
                      f'<link name="{name}"><visual><origin xyz="{origin}"/><geometry><box size="{length:.4f} '
                      f'{width:.4f} {height:.4f}"/></geometry></visual></link>', text, count=1, flags=re.S)
    text = text.replace("generate_ros2_control_model.py", "generate_tarot_model.py")
    return text.replace(f'<robot name="{r2c.NAME}">', f'<robot name="{NAME}">')

def airframe(values: dict) -> str:
    text = base.airframe(values)
    text = text.replace(f"PX4_SIM_MODEL:={base.NAME}}}", f"PX4_SIM_MODEL:={NAME}}}")
    text = text.replace("x500arm, trained aerial manipulator physics (aerial_man_jepa)",
                        "real Tarot aerial manipulator on ros2_control (aerial_man_jepa)")
    return text.rstrip() + f"""

# The real Tarot's rate loop: PX4 defaults (identified on the 2026-11-11/12 flights), yaw rate P as identified.
param set-default MC_YAWRATE_P {YAW_RATE_P}
param set-default COM_ARM_WO_GPS 1
"""

def register_airframe() -> bool:
    cmake = base.AIRFRAMES / "CMakeLists.txt"
    text = cmake.read_text()
    if f"\t{AIRFRAME}\n" in text:
        return False
    anchor = next((f"\t{a}\n" for a in ("4001_gz_x500",) if f"\t{a}\n" in text), None)
    if anchor is None:
        raise RuntimeError(f"cannot find the stock 4001_gz_x500 airframe in {cmake}; add {AIRFRAME} to its list by hand")
    cmake.write_text(text.replace(anchor, anchor + f"\t{AIRFRAME}\n", 1))
    return True

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="print the sheet; write nothing")
    parser.add_argument("--sheet-only", action="store_true", help="write configs/vehicle.json without PX4")
    arguments = parser.parse_args(argv)
    values = tarot_sheet()
    prop = values["propulsion"]
    print(f"hover at {prop['total_mass']:.3f} kg: throttle {prop['hover_throttle']:.3f}, rotor speed "
          f"{prop['hover_speed']:.0f} rad/s, rotor time constant {prop['time_constant']:.3f} s, speed map "
          f"{prop['speed_map_min']:.0f}-{prop['speed_map_max']:.0f} rad/s")
    print(f"stand feet at {values['stand']['bottom']:.3f} m; spawn pose {values['initial_joints']}")
    for name, servo in values["ros2_control"]["servos"].items():
        print(f"  {name}: stall {servo['stall_torque']} N*m, kp {servo['kp']}, implicit damping "
              f"{servo['implicit_damping']:.3f}, reflected inertia {servo['reflected_inertia']:.2e} kg*m^2, "
              f"limits [{servo['lower_limit']:.3f}, {servo['upper_limit']:.3f}]")
    if arguments.check:
        return 0
    sheet_path = REPOSITORY / "configs" / "vehicle.json"
    sheet_path.write_text(json.dumps(values, indent=2) + "\n")
    if arguments.sheet_only:
        print(f"wrote {sheet_path}")
        return 0
    r2c.GENERATED, r2c.NAME = GENERATED, NAME      # paths and names inside the shared URDF/controller text
    GENERATED.mkdir(parents=True, exist_ok=True)
    (GENERATED / "params.json").write_text(json.dumps(values, indent=2) + "\n")
    robot = urdf(values)
    (GENERATED / "robot.urdf").write_text(robot)
    (GENERATED / "robot_state_publisher.yaml").write_text(r2c.state_publisher(robot))
    (GENERATED / "controllers.yaml").write_text(r2c.controllers(values).replace(
        "generate_ros2_control_model.py", "generate_tarot_model.py"))
    directory = base.MODELS / NAME
    directory.mkdir(parents=True, exist_ok=True)
    model = model_sdf(values)
    (directory / "model.sdf").write_text(model)
    (GENERATED / "servo_test_world.sdf").write_text(r2c.servo_test_world(model).replace(
        "generate_ros2_control_model.py", "generate_tarot_model.py"))
    (directory / "model.config").write_text(re.sub(
        r"<description>.*</description>", "<description>Real Tarot aerial manipulator on ros2_control "
        "(Pro_world_model/sim2sim, configs/hardware/tarot_real.yaml).</description>",
        base.model_config().replace(base.NAME, NAME)))
    (base.AIRFRAMES / AIRFRAME).write_text(airframe(values))
    (base.AIRFRAMES / AIRFRAME).chmod(0o755)
    added = register_airframe()
    build = base.PX4 / "build" / "px4_sitl_default" / "etc" / "init.d-posix" / "airframes"
    if build.is_dir():
        shutil.copyfile(base.AIRFRAMES / AIRFRAME, build / AIRFRAME)
        (build / AIRFRAME).chmod(0o755)
    print(f"wrote {directory}/, {base.AIRFRAMES / AIRFRAME}{' (registered in CMakeLists.txt)' if added else ''}"
          f"{', copied into the SITL build' if build.is_dir() else ''}, and {GENERATED}/")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
