"""Live model inputs on the real Tarot: PX4 (uXRCE-DDS) topics and the arm node, one 100 Hz row at a time.

Observation row x_t (names from the MPC server's header), model frames:
  accelerometer      PX4 vehicle_acceleration (filtered specific force), FRD -> FLU
  gyroscope          PX4 vehicle_angular_velocity (filtered), FRD -> FLU
  attitude           vehicle_odometry q (FRD -> NED) -> q (FLU -> ENU)
  linear velocity    vehicle_odometry velocity, rotated into the body (FLU)
  position_world_z   height of the body origin above the floor: odometry climb since the start
                     + the body origin's height when the drone sits on the ground
  joints             /jepa/arm/state (q, qdot, current)
  *_sample_age_s     time since the latest sample: hold time + PX4's own (timestamp - timestamp_sample)
Command row a_{t-1}: body rates FLU, collective thrust N, the two joint goals the arm node wrote, gripper -1.
  While this client flies rates, the commands it sent; otherwise PX4's own vehicle_rates_setpoint, with
  thrust in newtons from PX4's hover-thrust estimate (T = m g u / u_hover).
"""
from __future__ import annotations

from collections import deque
import math

import numpy as np

PERIOD = 0.01
GRAVITY = 9.81


def quat_multiply(a, b):
    return np.r_[a[0] * b[0] - np.dot(a[1:], b[1:]), a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])]


def px4_to_enu_flu(q_ned_frd):
    """Hamilton q(NED<-FRD) to q(ENU<-FLU), positive-w hemisphere (as in training)."""
    q = quat_multiply(quat_multiply(np.array([0., 2 ** -.5, 2 ** -.5, 0.]), np.asarray(q_ned_frd, float)),
                      np.array([0., 1., 0., 0.]))
    q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q


def rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def frd_to_flu(v):
    return np.array([v[0], -v[1], -v[2]], dtype=float)


class PX4Inputs:
    def __init__(self, observation_names, history, mass, ground_height, default_hover_thrust):
        self.names = list(observation_names)
        self.history = int(history)
        self.mass, self.ground_height = float(mass), float(ground_height)
        self.default_hover_thrust = float(default_hover_thrust)
        self.hover_thrust = None            # live PX4 estimate (valid only)
        self.latched_hover_thrust = None    # held while this client flies rates
        self.odometry = None                # (arrival, px4 age, position ENU, velocity ENU, q ENU/FLU, z up raw)
        self.acceleration = None            # (arrival, px4 age, FLU)
        self.angular_velocity = None        # (arrival, px4 age, FLU)
        self.arm = None                     # (stamp, q1, q2, qd1, qd2, i1, i2)
        self.arm_goal = None                # (q1, q2) the arm node last wrote
        self.z_up_ground = None             # odometry up-coordinate on the ground at the start
        self.px4_rates = deque(maxlen=64)   # (arrival, FLU rates (3), thrust N)
        self.flown = deque(maxlen=64)       # (time, command (4)) rates/thrust this client sent
        self.observations = deque(maxlen=self.history)
        self.actions = deque(maxlen=self.history)
        known = {"accelerometer_x", "accelerometer_y", "accelerometer_z", "gyroscope_x", "gyroscope_y", "gyroscope_z",
                 "linear_velocity_body_x", "linear_velocity_body_y", "linear_velocity_body_z", "sin_joint_1",
                 "cos_joint_1", "sin_joint_2", "cos_joint_2", "joint_1_velocity", "joint_2_velocity",
                 "joint_1_present_current", "joint_2_present_current", "position_world_z", "attitude_w",
                 "attitude_x", "attitude_y", "attitude_z", "imu_sample_age_s", "odometry_sample_age_s",
                 "joints_sample_age_s"}
        unknown = [n for n in self.names if n not in known]
        if unknown:
            raise ValueError(f"the model needs inputs this client cannot measure: {unknown}")

    # ------------------------------------------------------------------ streams
    def thrust_scale(self):
        """Newtons per unit of PX4 normalized thrust."""
        u = self.latched_hover_thrust or self.hover_thrust or self.default_hover_thrust
        return self.mass * GRAVITY / u

    def on_hover_thrust(self, hover_thrust, valid):
        if valid and 0.15 < hover_thrust < 0.85:
            self.hover_thrust = float(hover_thrust)

    def on_odometry(self, now, px4_age, position_ned, q_ned_frd, velocity, velocity_frame_body):
        q = px4_to_enu_flu(q_ned_frd)
        z_up = -float(position_ned[2])
        if self.z_up_ground is None:
            self.z_up_ground = z_up
        height = z_up - self.z_up_ground + self.ground_height
        position = np.array([position_ned[1], position_ned[0], height], dtype=float)
        if velocity_frame_body:      # body FRD -> NED -> ENU
            q_raw = np.asarray(q_ned_frd, float)
            v_ned = rotation(q_raw / np.linalg.norm(q_raw)) @ np.asarray(velocity, float)
        else:
            v_ned = np.asarray(velocity, float)
        v_enu = np.array([v_ned[1], v_ned[0], -v_ned[2]])
        self.odometry = (now, px4_age, position, v_enu, q, z_up)

    def on_acceleration(self, now, px4_age, xyz_frd):
        self.acceleration = (now, px4_age, frd_to_flu(xyz_frd))

    def on_angular_velocity(self, now, px4_age, xyz_frd):
        self.angular_velocity = (now, px4_age, frd_to_flu(xyz_frd))

    def on_arm_state(self, stamp, positions, velocities, currents):
        self.arm = (float(stamp), *map(float, positions[:2]), *map(float, velocities[:2]), *map(float, currents[:2]))

    def on_arm_command(self, positions):
        self.arm_goal = (float(positions[0]), float(positions[1]))

    def on_px4_rates_setpoint(self, now, roll, pitch, yaw, thrust_body_z):
        u = float(np.clip(-thrust_body_z, 0.0, 1.0))
        self.px4_rates.append((now, np.r_[frd_to_flu((roll, pitch, yaw)), u * self.thrust_scale()]))

    def on_flown(self, now, command4):
        self.flown.append((now, np.asarray(command4, float)))

    # ----------------------------------------------------------------- rows
    def _mean_in(self, stream, start, end):
        inside = [v for t, v in stream if start <= t < end]
        if not inside:
            inside = [v for t, v in stream if t < start][-1:]
        return np.mean(inside, axis=0) if inside else None

    def state(self):
        """(position ENU, velocity ENU, quaternion w x y z FLU->ENU) or None."""
        if self.odometry is None:
            return None
        return self.odometry[2], self.odometry[3], self.odometry[4]

    def ages(self, now):
        out = {}
        for name, sample in (("odometry", self.odometry), ("imu", self.acceleration)):
            if sample is not None:
                out[name] = max(0.0, now - sample[0] + sample[1])
        if self.arm is not None:
            out["joints"] = max(0.0, now - self.arm[0])
        return out

    def step(self, now, flying_rates):
        """Append x_t and a_{t-1}. Returns why it could not, or None."""
        command = self._mean_in(self.flown if flying_rates else self.px4_rates, now - PERIOD, now)
        missing = [name for name, value in (("vehicle_odometry", self.odometry), ("vehicle_acceleration", self.acceleration),
                                            ("vehicle_angular_velocity", self.angular_velocity),
                                            ("/jepa/arm/state", self.arm), ("/jepa/arm/command", self.arm_goal),
                                            ("vehicle_rates_setpoint", command)) if value is None]
        if missing:
            return "waiting for " + ", ".join(missing)
        _, _, position, velocity, q, _ = self.odometry
        body_velocity = rotation(q).T @ velocity
        _, q1, q2, qd1, qd2, i1, i2 = self.arm
        ages = self.ages(now)
        channels = {
            **{f"accelerometer_{a}": self.acceleration[2][i] for i, a in enumerate("xyz")},
            **{f"gyroscope_{a}": self.angular_velocity[2][i] for i, a in enumerate("xyz")},
            **{f"linear_velocity_body_{a}": body_velocity[i] for i, a in enumerate("xyz")},
            "sin_joint_1": math.sin(q1), "cos_joint_1": math.cos(q1),
            "sin_joint_2": math.sin(q2), "cos_joint_2": math.cos(q2),
            "joint_1_velocity": qd1, "joint_2_velocity": qd2,
            "joint_1_present_current": i1, "joint_2_present_current": i2,
            "position_world_z": position[2], **{f"attitude_{c}": q[i] for i, c in enumerate("wxyz")},
            **{f"{group}_sample_age_s": age for group, age in ages.items()},
        }
        self.observations.append([channels[n] for n in self.names])
        self.actions.append([*command, self.arm_goal[0], self.arm_goal[1], -1.0])
        return None

    def window(self):
        if len(self.observations) < self.history:
            return None
        return np.asarray(self.observations, np.float32), np.asarray(self.actions, np.float32), self.state()
