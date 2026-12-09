from __future__ import annotations
import os
import json
import math
from pathlib import Path
import re
import sys
import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]

PX4 = Path(os.environ.get("PX4_DIR", Path.home() / "PX4-Autopilot")).expanduser().resolve()

MODELS = PX4 / "Tools" / "simulation" / "gz" / "models"

AIRFRAMES = PX4 / "ROMFS" / "px4fmu_common" / "init.d-posix" / "airframes"

SOURCE_MODEL = MODELS / "x500_base" / "model.sdf"

SOURCE_AIRFRAME = AIRFRAMES / "4001_gz_x500"

NAME = "x500arm_jepa"

AIRFRAME = "4024_gz_x500arm_jepa"

SLOWDOWN = 10.0            # rotorVelocitySlowdownSim: Gazebo spins the rotor joints this many times slower

def propulsion_sheet(parameters) -> dict:
    """Thrust/torque constants and a linear throttle-to-speed map fitted to the electrical motor model."""
    from phy_simulator.models.propulsion import PropulsionModel

    model = PropulsionModel(parameters)
    propulsion = parameters.propulsion
    k_thrust = float(propulsion.propeller.thrust_coefficient)
    k_torque = float(propulsion.propeller.torque_coefficient)

    def steady_speed(throttle: float) -> float:
        duty = model.duty_from_throttle(np.full(4, throttle))
        low, high = 0.0, 4000.0
        for _ in range(80):        # rotor acceleration falls monotonically with speed
            middle = 0.5 * (low + high)
            speed = np.full(4, middle)
            if model.rotor_acceleration(model.electrical(duty, speed), speed)[0] > 0.0:
                low = middle
            else:
                high = middle
        return 0.5 * (low + high)

    grid = np.linspace(0.0, 1.0, 21)
    speeds = np.array([steady_speed(u) for u in grid])
    flown = (grid >= 0.1) & (grid <= 0.6)
    slope, offset = np.polyfit(grid[flown], speeds[flown], 1)
    total_mass = (float(parameters.airframe.mass) + sum(float(link.mass) for link in parameters.arm.links)
                  + float(parameters.gripper.mass))
    hover_speed, hover_throttle, _ = model.hover_state(total_mass)
    return {
        "thrust_constant": k_thrust, "torque_constant": k_torque, "moment_constant": k_torque / k_thrust,
        "throttle_grid": grid.tolist(), "steady_speed": speeds.tolist(),
        "speed_map_min": float(offset), "speed_map_max": float(offset + slope),
        "map_error_in_flown_range": float(np.max(np.abs(offset + slope * grid[flown] - speeds[flown]))),
        "time_constant": float(model.time_constant(float(hover_speed[0]))),
        "hover_speed": float(hover_speed[0]), "hover_throttle": float(hover_throttle[0]), "total_mass": total_mass,
        "rotor_positions": np.asarray(propulsion.rotor_positions, dtype=float).tolist(),
        "spin_directions": np.asarray(propulsion.spin_directions, dtype=float).tolist(),
        "rotor_drag_coefficient": float(propulsion.propeller.rotor_drag_coefficient),
    }

def sheet(hardware: str | Path | None = None) -> dict:
    """The parameter sheet; ``hardware`` is a hardware configuration (default: the trained one)."""
    from phy_simulator.config import load_system

    p = load_system(hardware)
    joints, links, servo = p.arm.joints, p.arm.links, p.arm.joints[0].servo
    reflected = float(servo.gear_ratio) ** 2 * float(servo.motor_rotor_inertia)
    hardware_path = Path(hardware).resolve() if hardware is not None else REPOSITORY / "configs/hardware/tarot_real.yaml"
    return {
        "source": "configs/hardware/tarot_real.yaml (nominal, as trained)",

        "hardware_config": str(hardware_path.relative_to(REPOSITORY)),
        "model_name": NAME, "airframe": AIRFRAME, "rotor_velocity_slowdown": SLOWDOWN,
        "propulsion": propulsion_sheet(p),
        "airframe_mass": float(p.airframe.mass), "airframe_com": list(map(float, p.airframe.center_of_mass)),
        "airframe_inertia": np.diag(p.airframe.inertia).astype(float).tolist(),
        "arm": {
            "joint_names": ["joint_1", "joint_2"],
            "shoulder_position": list(map(float, joints[0].parent_position)),
            "elbow_position": list(map(float, joints[1].parent_position)),
            "lower": [float(j.lower_limit) for j in joints], "upper": [float(j.upper_limit) for j in joints],
            "link_mass": [float(link.mass) for link in links],
            "link_com": [list(map(float, link.center_of_mass)) for link in links],
            "link_inertia": [np.diag(link.inertia).astype(float).tolist() for link in links],
            "reflected_rotor_inertia": reflected,
            "end_effector_position": list(map(float, p.arm.end_effector_position)),
            "home_position": list(map(float, p.arm.home_position)),
        },
        "gripper": {"mass": float(p.gripper.mass), "com": list(map(float, p.gripper.center_of_mass)),
                    "inertia": np.diag(p.gripper.inertia).astype(float).tolist(),

                    "opening": 0.1424, "command": -1.0},
        "servo": {
            "kp": float(servo.position_p_gain), "kd": float(servo.position_d_gain), "ki": float(servo.position_i_gain),
            "stall_torque": float(servo.stall_torque), "no_load_speed": float(servo.no_load_speed),
            "torque_constant": float(servo.stall_torque) / float(servo.stall_current),
            "current_limit": float(servo.current_limit), "viscous_friction": float(servo.viscous_friction),
            "coulomb_friction": float(servo.coulomb_friction),
            "friction_smoothing_velocity": float(servo.friction_smoothing_velocity),
            "bus_rate": float(servo.bus_rate), "command_latency": float(servo.command_latency),
        },
    }

def _vector(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)

def _inertial(mass: float, com, inertia) -> str:
    ixx, iyy, izz = inertia
    return (f"<inertial><pose>{_vector(com)} 0 0 0</pose><mass>{mass:.6g}</mass><inertia>"
            f"<ixx>{ixx:.6g}</ixx><ixy>0</ixy><ixz>0</ixz><iyy>{iyy:.6g}</iyy><iyz>0</iyz><izz>{izz:.6g}</izz>"
            "</inertia></inertial>")

def _base_link_parts(source: str) -> tuple[str, str]:
    """Frame visuals, landing-gear collisions and PX4 sensors of the x500arm base link."""
    block = re.search(r'<link name="base_link">(.*?)</link>', source, re.S).group(1)
    visuals = [v for v in re.findall(r'<visual name="[^"]+">.*?</visual>', block, re.S) if "5010_motor_base" not in v]
    collisions = re.findall(r'<collision name="[^"]+">.*?</collision>', block, re.S)
    sensors = re.findall(r'<sensor name="[^"]+" type="[^"]+">.*?</sensor>', block, re.S)
    if len(sensors) < 4:
        raise RuntimeError(f"expected the 4 PX4 sensors in {SOURCE_MODEL}, found {len(sensors)}")
    return "\n".join(visuals + collisions), "\n".join(sensors)

def _rotor(index: int, position, direction: str) -> str:
    rotor_mass = 0.016076923076923075
    prop = "ccw" if direction == "ccw" else "cw"
    return f"""
    <link name="rotor_{index}">
      <pose>{_vector(position)} 0 0 0</pose>
      <inertial><mass>{rotor_mass}</mass>
        <inertia><ixx>3.8465e-07</ixx><iyy>2.6116e-05</iyy><izz>2.6499e-05</izz></inertia></inertial>
      <visual name="rotor_{index}_visual">
        <pose>-0.022 -0.14638461538461536 -0.016 0 0 0</pose>
        <geometry><mesh><scale>0.8461538461538461 0.8461538461538461 0.8461538461538461</scale>
          <uri>model://x500_base/meshes/1345_prop_{prop}.stl</uri></mesh></geometry>
      </visual>
      <visual name="rotor_{index}_motor">
        <pose>0 0 -0.02 0 0 0</pose>
        <geometry><cylinder><radius>0.018</radius><length>0.03</length></cylinder></geometry>
      </visual>
    </link>
    <joint name="rotor_{index}_joint" type="revolute">
      <parent>base_link</parent><child>rotor_{index}</child>
      <axis><xyz>0 0 1</xyz><limit><lower>-1e+16</lower><upper>1e+16</upper></limit></axis>
    </joint>"""

def _motor_plugin(index: int, direction: str, prop: dict) -> str:
    return f"""
    <plugin filename="gz-sim-multicopter-motor-model-system" name="gz::sim::systems::MulticopterMotorModel">
      <jointName>rotor_{index}_joint</jointName>
      <linkName>rotor_{index}</linkName>
      <turningDirection>{direction}</turningDirection>
      <timeConstantUp>{prop['time_constant']:.5f}</timeConstantUp>
      <timeConstantDown>{prop['time_constant']:.5f}</timeConstantDown>
      <maxRotVelocity>{prop['speed_map_max']:.1f}</maxRotVelocity>
      <motorConstant>{prop['thrust_constant']:.6e}</motorConstant>
      <momentConstant>{prop['moment_constant']:.6f}</momentConstant>
      <commandSubTopic>command/motor_speed</commandSubTopic>
      <motorNumber>{index}</motorNumber>
      <rotorDragCoefficient>{prop['rotor_drag_coefficient']:.6e}</rotorDragCoefficient>
      <rollingMomentCoefficient>0</rollingMomentCoefficient>
      <rotorVelocitySlowdownSim>{SLOWDOWN:g}</rotorVelocitySlowdownSim>
      <motorType>velocity</motorType>
    </plugin>"""

def model_config() -> str:
    return f"""<?xml version="1.0"?>
<model>
  <name>{NAME}</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>x500arm frame with the trained aerial manipulator's physics (Pro_world_model/sim2sim).</description>
</model>
"""

def airframe(values: dict) -> str:
    prop = values["propulsion"]
    text = SOURCE_AIRFRAME.read_text()
    text = text.replace("# @name Gazebo x500",
                        "# @name Gazebo x500arm, trained aerial manipulator physics (aerial_man_jepa)")
    text = text.replace("PX4_SIM_MODEL=${PX4_SIM_MODEL:=x500}", f"PX4_SIM_MODEL=${{PX4_SIM_MODEL:={NAME}}}")
    positions = np.asarray(prop["rotor_positions"])
    for index in range(4):

        x, y = positions[index, 0], -positions[index, 1]
        moment = prop["moment_constant"] * (1 if prop["spin_directions"][index] > 0 else -1)
        for name, value in (("PX", f"{x:.4f}"), ("PY", f"{y:.4f}"), ("KM", f"{moment:.4f}")):
            text = re.sub(rf"param set-default CA_ROTOR{index}_{name} .*",
                          f"param set-default CA_ROTOR{index}_{name} {value}", text)
    for name, value in (("MIN", prop["speed_map_min"]), ("MAX", prop["speed_map_max"])):
        text = re.sub(rf"param set-default SIM_GZ_EC_{name}(\d) .*",
                      rf"param set-default SIM_GZ_EC_{name}\1 {value:.0f}", text)
    text = re.sub(r"param set-default MPC_THR_HOVER .*",
                  f"param set-default MPC_THR_HOVER {prop['hover_throttle']:.2f}", text)
    text = re.sub(r"param set-default NAV_DLL_ACT .*\n", "", text)
    return text.rstrip() + """

# Scripted headless tests (Pro_world_model/sim2sim): no ground station and no RC.
param set-default NAV_DLL_ACT 0
param set-default NAV_RCL_ACT 0
param set-default COM_RC_IN_MODE 4
"""

