from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import sys
import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]

PARAMS = Path(os.environ.get("JEPA_GAZEBO_PARAMS", REPOSITORY / "sim2sim" / "generated" / "tarot_arm_ros2" / "params.json"))

def hold(times: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Latest sample at or before each grid time (zero-order hold)."""
    index = np.clip(np.searchsorted(times, grid, side="right") - 1, 0, len(times) - 1)
    return values[index]

def interval_mean(times: np.ndarray, values: np.ndarray, starts: np.ndarray, period: float) -> np.ndarray:
    """Mean of the samples in each [start, start + period); the held sample when an interval has none."""
    cumulative = np.vstack((np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)))
    low = np.searchsorted(times, starts, side="left")
    high = np.searchsorted(times, starts + period, side="left")
    count = (high - low)[:, None]
    held = hold(times, values, starts)
    return np.where(count > 0, (cumulative[high] - cumulative[low]) / np.maximum(count, 1), held)

def rotate(quaternion: np.ndarray, vectors: np.ndarray, inverse: bool = False) -> np.ndarray:
    """Rotate vectors by unit quaternions (w, x, y, z), body to world; ``inverse`` for world to body."""
    w, v = quaternion[:, :1], quaternion[:, 1:]
    if inverse:
        v = -v
    t = 2.0 * np.cross(v, vectors)
    return vectors + w * t + np.cross(v, t)

def _continuous(quaternions: np.ndarray) -> np.ndarray:
    """Unit quaternions with the sign flips between samples removed."""
    quaternions = quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)
    flips = np.cumsum(np.r_[False, np.sum(quaternions[1:] * quaternions[:-1], axis=1) < 0.0]) % 2
    return quaternions * np.where(flips, -1.0, 1.0)[:, None]

def _derivative(times: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Central differences on the sample times (one-sided at the ends)."""
    return np.gradient(values, times, axis=0)

def _multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Quaternion products a * b, (w, x, y, z)."""
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.stack((w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2), axis=1)

def load_streams(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path)
    streams = {key: data[key] for key in ("imu", "odometry", "rotors", "motor_cmd", "joints", "servo_goal",
                                          "servo_state")}
    for key, rows in streams.items():
        if rows.ndim != 2 or len(rows) < 10:
            raise ValueError(f"{path}: stream {key!r} has too few samples ({len(rows)})")
        streams[key] = rows[np.argsort(rows[:, 0], kind="stable")]
    streams["phase_time"], streams["phase_name"] = data["phase_time"], data["phase_name"]
    if "rate_setpoint" in data and data["rate_setpoint"].ndim == 2:
        streams["rate_setpoint"] = data["rate_setpoint"][np.argsort(data["rate_setpoint"][:, 0], kind="stable")]
    return streams

