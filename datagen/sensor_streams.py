'Causal multirate sensor delivery shared by both physics backends.'
from collections import deque

import numpy as np

from phy_simulator.math3d import quaternion_to_matrix, normalize_quaternion
from phy_simulator.state import AerialManipulatorState, OBSERVATION_NAMES

SENSOR_GROUPS = ("imu", "odometry", "joints", "rotors", "gripper", "payload")
SENSOR_COLUMNS = ((0, 1, 2, 6, 7, 8), (3, 4, 5, 30, 31, 32, 33, 34, 35, 36),
                  (9, 10, 11, 12, 13, 14, 19, 20), (15, 16, 17, 18), (21, 22),
                  (23, 24, 25, 26, 27, 28, 29))
SENSOR_AGE_NAMES = tuple(f"{name}_sample_age_s" for name in SENSOR_GROUPS)
FLIGHT_OBSERVATION_NAMES = OBSERVATION_NAMES + SENSOR_AGE_NAMES

class SensorStreams:
    def __init__(self, config, physics_dt, seed, extra_odometry_delay=0.):
        self.config, self.dt = config, float(physics_dt)
        self.seed = int(seed)
        self.delays = np.array(config.sensor_delays_s, dtype=float)
        self.delays[1] += extra_odometry_delay
        rates = np.asarray(config.sensor_rates_hz, dtype=float)
        choices = tuple(getattr(config, "sensor_rate_choices_hz", ()) or ())
        if choices:

            draw = np.random.default_rng([self.seed, 4049])
            rates = np.array([rate if c is None else float(draw.choice(np.asarray(c, dtype=float)))
                              for rate, c in zip(rates, choices)])
        self.rates_hz = rates
        self.periods = 1. / rates
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.next_sample = np.zeros(6)
        self.sample_times = np.zeros(6)
        self.queues = [deque() for _ in SENSOR_GROUPS]
        self.values = None
        self.bias = np.zeros(6)
        self.position_drift = np.zeros(3)
        self.last_time = None

    def advance(self, time, acquired):
        time = float(time)
        if self.last_time is not None and time <= self.last_time + 1e-10:
            return  # reads and repeated scheduling cannot redraw noise
        dt = 0. if self.last_time is None else time - self.last_time
        sample = np.asarray(acquired, dtype=float).copy()
        if dt > 0:
            scale = np.r_[np.full(3, self.config.accel_bias_walk_std),
                          np.full(3, self.config.gyro_bias_walk_std)]
            self.bias += np.sqrt(dt) * scale * self.rng.standard_normal(6)
            self.position_drift += (np.sqrt(dt) * self.config.odometry_position_walk_std
                                    * self.rng.standard_normal(3))
        sample[[0, 1, 2, 6, 7, 8]] += self.bias
        sample[30:33] += self.position_drift
        if self.values is None:
            self.values = sample.copy()  # startup holds the initial acquisition
        for group, columns in enumerate(SENSOR_COLUMNS):
            if time + 1e-10 >= self.next_sample[group]:
                dropped = (time > 0 and self.config.sensor_dropout_probability[group] > 0
                           and self.rng.random() < self.config.sensor_dropout_probability[group])
                if not dropped:
                    self.queues[group].append((time + self.delays[group], time, sample[list(columns)].copy()))
                while self.next_sample[group] <= time + 1e-10:
                    self.next_sample[group] += self.periods[group]
            queue = self.queues[group]
            while queue and queue[0][0] <= time + 1e-10:
                _, stamp, values = queue.popleft()
                self.values[list(columns)] = values
                self.sample_times[group] = stamp
        self.last_time = time

    def observe(self, time):
        return np.r_[self.values, np.maximum(0., float(time) - self.sample_times)]

    def estimated_state(self, time, nominal_imu_rotation):
        """Construct feedback only from delivered measurements, never plant state."""
        values = self.values
        quaternion = normalize_quaternion(values[33:37])
        rotation = quaternion_to_matrix(quaternion)
        return AerialManipulatorState(
            position_world=values[30:33], quaternion_wxyz=quaternion,
            linear_velocity_world=rotation @ values[3:6],
            angular_velocity_body=nominal_imu_rotation @ values[6:9],
            joint_position=np.arctan2(values[[9, 11]], values[[10, 12]]),
            joint_velocity=values[13:15], rotor_speed=values[15:19],
            gripper_opening=values[21], gripper_velocity=values[22],
            payload_present=False, payload_attached=False, time=time)
