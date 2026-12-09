'Live JEPA model inputs from the Gazebo/PX4 streams, one 100 Hz step at a time (ROS 2 side, numpy only).'

from __future__ import annotations

from collections import deque
import math

import numpy as np

PERIOD = 0.01

def px4_attitude_to_enu_flu(quaternion):
    """Hamilton q(NED<-FRD) to q(ENU<-FLU), with no heading alignment from truth."""
    def multiply(a, b):
        return np.r_[a[0]*b[0]-np.dot(a[1:], b[1:]),
                     a[0]*b[1:]+b[0]*a[1:]+np.cross(a[1:], b[1:])]
    result = multiply(multiply(np.array([0., 2**-.5, 2**-.5, 0.]), np.asarray(quaternion)), np.array([0., 1., 0., 0.]))
    result = result/np.linalg.norm(result)

    return -result if result[0] < 0. else result

class GazeboInputs:
    def __init__(self, observation_names: list[str], sheet: dict, history: int, action_names=None) -> None:
        self.names = list(observation_names)
        self.history = int(history)
        self.prop, self.gripper = sheet["propulsion"], sheet["gripper"]
        self.slowdown = float(sheet["rotor_velocity_slowdown"])
        self.imu = None                 # (accelerometer xyz, gyro xyz)
        self.poses: deque = deque(maxlen=3)   # (time, position, quaternion wxyz)
        self.joints = None              # (q1, q2, qd1, qd2)
        self.rotor_speed = None         # (4,) rad/s, modelled rotors
        self.current = (0.0, 0.0)
        self.motor_commands: deque = deque(maxlen=64)   # (time, (4,) rad/s)
        self.observations: deque = deque(maxlen=self.history)
        self.actions: deque = deque(maxlen=self.history)
        self.rate_commands: deque = deque(maxlen=128)
        self.sample_times = {}
        self.estimated_velocity = None
        self.rate_interface = bool(action_names and action_names[0] == "body_rate_command_x")
        if action_names:
            expected = (["body_rate_command_x", "body_rate_command_y", "body_rate_command_z", "collective_thrust_command"]
                        if self.rate_interface else [f"esc_throttle_{i}" for i in range(4)])
            expected += ["joint_1_command", "joint_2_command", "gripper_command"]
            if list(action_names) != expected:
                raise ValueError("unsupported model action interface; refusing to substitute motor commands")

    def on_imu(self, accelerometer, gyro, time=None) -> None:
        self.imu = (np.asarray(accelerometer, dtype=float), np.asarray(gyro, dtype=float))
        if time is not None:
            self.sample_times["imu"] = float(time)

    def on_pose(self, time: float, position, quaternion_wxyz) -> None:
        q = np.array(quaternion_wxyz, dtype=float, copy=True)
        q /= np.linalg.norm(q)
        if not self.poses and q[0] < 0.:
            q = -q
        if self.poses and float(np.dot(q, self.poses[-1][2])) < 0.0:
            q = -q
        if self.poses and time <= self.poses[-1][0]:
            return
        self.poses.append((time, np.asarray(position, dtype=float), q))
        self.sample_times["odometry"] = float(time)

    def on_estimated_state(self, time: float, position, velocity, quaternion_wxyz) -> None:
        """PX4 estimator state already transformed to ENU/FLU; no pose derivative."""
        self.on_pose(time, position, quaternion_wxyz)
        self.estimated_velocity = np.asarray(velocity, dtype=float)

    def on_joint_state(self, names, positions, velocities, time=None) -> None:
        names = list(names)
        rotors = [f"rotor_{i}_joint" for i in range(4)]
        if velocities and all(name in names for name in rotors):
            self.rotor_speed = np.abs([velocities[names.index(n)] for n in rotors]) * self.slowdown
            if time is not None:
                self.sample_times["rotors"] = float(time)
        if all(name in names for name in ("joint_1", "joint_2")):
            i, j = names.index("joint_1"), names.index("joint_2")
            qd = (velocities[i], velocities[j]) if velocities else (0.0, 0.0)
            self.joints = (positions[i], positions[j], qd[0], qd[1])
            if time is not None:
                self.sample_times["joints"] = float(time)

    def on_servo_state(self, data) -> None:
        self.current = (float(data[2]), float(data[3]))

    def on_motor_command(self, time: float, speeds) -> None:
        self.motor_commands.append((time, np.asarray(speeds[:4], dtype=float)))

    def on_rate_command(self, time: float, rates_frd, thrust_body_z: float) -> None:
        """Actual PX4 setpoint stream, including the controller flying during warmup."""
        normalized = float(np.clip(-thrust_body_z, 0., 1.))
        speed = self.prop["speed_map_min"] + normalized * (self.prop["speed_map_max"] - self.prop["speed_map_min"])
        thrust = 4. * self.prop["thrust_constant"] * speed**2
        self.rate_commands.append((float(time), np.r_[np.asarray(rates_frd) * [1., -1., -1.], thrust]))

    def rate_command(self, start, end):
        inside = [value for stamp, value in self.rate_commands if start <= stamp < end]
        if not inside:
            inside = [value for stamp, value in self.rate_commands if stamp <= start][-1:]
        return np.mean(inside, axis=0) if inside else None

    def state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """World position, world velocity (backward difference of the pose) and attitude (w, x, y, z)."""
        if len(self.poses) < 2:
            return None
        (t0, p0, _), (t1, p1, q1) = self.poses[-2], self.poses[-1]
        return p1, (self.estimated_velocity if self.estimated_velocity is not None else (p1-p0)/(t1-t0)), q1

    def throttle(self, start: float, end: float) -> np.ndarray | None:
        inside = [speeds for time, speeds in self.motor_commands if start <= time < end]
        if not inside:
            earlier = [speeds for time, speeds in self.motor_commands if time < start]
            if not earlier:
                return None
            inside = earlier[-1:]
        commanded = np.mean(inside, axis=0)
        span = self.prop["speed_map_max"] - self.prop["speed_map_min"]
        return np.clip((commanded - self.prop["speed_map_min"]) / span, 0.0, 1.0)

    def step(self, time: float, previous_goal) -> str | None:
        """Append ``x_t`` and ``a_{t-1}`` (``previous_goal``: servo goals sent over ``[t - 10 ms, t)``).

        Returns why the rows could not be made, or ``None``.
        """
        state = self.state()
        throttle = self.throttle(time - PERIOD, time)
        command = self.rate_command(time - PERIOD, time) if self.rate_interface else throttle
        missing = [name for name, value in (("imu", self.imu), ("pose", state), ("joints", self.joints),
                                            ("PX4 rate/thrust setpoints" if self.rate_interface else "motor commands", command))
                   if value is None]
        if any(name.startswith("rotor_speed_") for name in self.names) and self.rotor_speed is None:
            missing.append("rotor telemetry")
        required_ages = [name.removesuffix("_sample_age_s") for name in self.names if name.endswith("_sample_age_s")]
        missing.extend(f"{group} acquisition timestamp" for group in required_ages if group not in self.sample_times)
        if missing:
            return "waiting for " + ", ".join(missing)
        (accelerometer, gyro), (position, velocity, q) = self.imu, state
        w, x, y, z = q
        rotation = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                             [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                             [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        body_velocity = rotation.T @ velocity
        q1, q2, qd1, qd2 = self.joints
        channels = {
            **{f"accelerometer_{a}": accelerometer[i] for i, a in enumerate("xyz")},
            **{f"linear_velocity_body_{a}": body_velocity[i] for i, a in enumerate("xyz")},
            **{f"gyroscope_{a}": gyro[i] for i, a in enumerate("xyz")},
            "sin_joint_1": math.sin(q1), "cos_joint_1": math.cos(q1),
            "sin_joint_2": math.sin(q2), "cos_joint_2": math.cos(q2),
            "joint_1_velocity": qd1, "joint_2_velocity": qd2,
            **({f"rotor_speed_{i}": self.rotor_speed[i] for i in range(4)} if self.rotor_speed is not None else {}),
            "joint_1_present_current": self.current[0], "joint_2_present_current": self.current[1],
            "gripper_opening": self.gripper["opening"], "gripper_opening_velocity": 0.0,
            **{f"payload_relative_position_body_{a}": 0.0 for a in "xyz"},
            **{f"payload_relative_velocity_body_{a}": 0.0 for a in "xyz"},
            "payload_detected": 0.0, "position_world_z": position[2],
            **{f"attitude_{c}": q[i] for i, c in enumerate("wxyz")},
            **{f"{group}_sample_age_s": max(0., time - stamp) for group, stamp in self.sample_times.items()},
        }
        self.observations.append([channels[name] for name in self.names])
        self.actions.append([*command, float(previous_goal[0]), float(previous_goal[1]), self.gripper["command"]])
        return None

    def window(self) -> tuple[np.ndarray, np.ndarray, tuple] | None:
        """(observations (H, D_obs), actions (H, D_act), (position, velocity, quaternion)) once H steps exist."""
        if len(self.observations) < self.history:
            return None
        return (np.asarray(self.observations, dtype=np.float32), np.asarray(self.actions, dtype=np.float32),
                self.state())
