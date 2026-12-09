'Flight and arm envelope shared by collection, planning and evaluation.'
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

__all__ = ["DEFAULT_ENVELOPE", "EnvelopeLimits", "FlightEnvelope", "load_envelope", "state_report"]

DEFAULT_ENVELOPE = Path(__file__).resolve().parents[1] / "configs/hardware/envelope.yaml"

@dataclass(frozen=True)
class EnvelopeLimits:
    body_rate_max_radps: tuple
    max_tilt_deg: float
    max_horizontal_speed_mps: float
    max_up_speed_mps: float
    max_down_speed_mps: float
    max_horizontal_acceleration_mps2: float
    thrust_limits_n: tuple
    joint_lower_rad: tuple
    joint_upper_rad: tuple
    joint_speed_max_radps: tuple

    def __post_init__(self):
        for name, size in (("body_rate_max_radps", 3), ("thrust_limits_n", 2), ("joint_lower_rad", 2),
                           ("joint_upper_rad", 2), ("joint_speed_max_radps", 2)):
            value = tuple(float(v) for v in getattr(self, name))
            if len(value) != size or not all(math.isfinite(v) for v in value):
                raise ValueError(f"envelope {name} needs {size} finite values")
            object.__setattr__(self, name, value)
        for name in ("max_tilt_deg", "max_horizontal_speed_mps", "max_up_speed_mps", "max_down_speed_mps",
                     "max_horizontal_acceleration_mps2"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"envelope {name} must be finite and positive")
            object.__setattr__(self, name, value)
        if not 0 < self.max_tilt_deg < 90:
            raise ValueError("envelope tilt must lie in (0, 90) degrees")
        if min(self.body_rate_max_radps) <= 0 or min(self.joint_speed_max_radps) <= 0:
            raise ValueError("envelope rate and joint-speed limits must be positive")
        if not 0 <= self.thrust_limits_n[0] < self.thrust_limits_n[1]:
            raise ValueError("envelope thrust limits must be ordered and non-negative")
        if not all(lo < hi for lo, hi in zip(self.joint_lower_rad, self.joint_upper_rad)):
            raise ValueError("envelope joint limits must be ordered")

@dataclass(frozen=True)
class FlightEnvelope:
    firmware: EnvelopeLimits
    operating: EnvelopeLimits
    source: str = ""

    def __post_init__(self):
        f, o = self.firmware, self.operating
        inside = [
            all(a <= b for a, b in zip(o.body_rate_max_radps, f.body_rate_max_radps)),
            o.max_tilt_deg <= f.max_tilt_deg,
            o.max_horizontal_speed_mps <= f.max_horizontal_speed_mps,
            o.max_up_speed_mps <= f.max_up_speed_mps,
            o.max_down_speed_mps <= f.max_down_speed_mps,
            o.max_horizontal_acceleration_mps2 <= f.max_horizontal_acceleration_mps2,
            f.thrust_limits_n[0] <= o.thrust_limits_n[0] and o.thrust_limits_n[1] <= f.thrust_limits_n[1],
            all(a >= b for a, b in zip(o.joint_lower_rad, f.joint_lower_rad)),
            all(a <= b for a, b in zip(o.joint_upper_rad, f.joint_upper_rad)),
            all(a <= b for a, b in zip(o.joint_speed_max_radps, f.joint_speed_max_radps)),
        ]
        if not all(inside):
            raise ValueError("an operating envelope limit lies outside its firmware limit")

    @property
    def command_lower(self) -> np.ndarray:
        o = self.operating
        return np.r_[-np.asarray(o.body_rate_max_radps), o.thrust_limits_n[0], o.joint_lower_rad]

    @property
    def command_upper(self) -> np.ndarray:
        o = self.operating
        return np.r_[o.body_rate_max_radps, o.thrust_limits_n[1], o.joint_upper_rad]

    def bound_command(self, command: Sequence[float], previous: Sequence[float] | None = None,
                      dt: float | None = None, goal_speed_fraction: float = 1.) -> np.ndarray:
        'Clamp a 7-vector [rates, thrust, two joint goals, gripper] to the operating set.'
        values = np.asarray(command, dtype=float).copy()
        if values.shape != (7,) or not np.isfinite(values).all():
            raise ValueError("envelope commands must be finite seven-vectors")
        values[:6] = np.clip(values[:6], self.command_lower, self.command_upper)
        if previous is not None and dt is not None:
            step = np.asarray(self.operating.joint_speed_max_radps) * float(dt) * float(goal_speed_fraction)
            before = np.asarray(previous, dtype=float)[4:6]
            values[4:6] = np.clip(np.clip(values[4:6], before - step, before + step),
                                  self.operating.joint_lower_rad, self.operating.joint_upper_rad)
        values[6] = np.clip(values[6], -1., 1.)
        return values

    def serializable(self) -> dict:
        return {"firmware": asdict(self.firmware), "operating": asdict(self.operating), "source": self.source}

def load_envelope(path: Path | str | None = None) -> FlightEnvelope:
    path = Path(path) if path is not None else DEFAULT_ENVELOPE
    data = yaml.safe_load(path.read_text()) or {}
    if data.get("schema_version") != 1:
        raise ValueError(f"{path}: unsupported flight envelope schema")
    names = {item.name for item in fields(EnvelopeLimits)}
    sections = {}
    for section in ("firmware", "operating"):
        values = dict(data.get(section) or {})
        if set(values) != names:
            raise ValueError(f"{path}: {section} needs exactly {sorted(names)}")
        sections[section] = EnvelopeLimits(**values)
    return FlightEnvelope(sections["firmware"], sections["operating"], str(path))

ACCELERATION_WINDOW_S = 0.1

def state_report(states: np.ndarray, state_names: Sequence[str], rotor_thrust: np.ndarray | None,
                 envelope: FlightEnvelope, dt: float) -> dict:
    """Largest excursion of a trajectory (rows ``dt`` apart) against both limit sets."""
    names = list(state_names)
    column = lambda *items: states[:, [names.index(item) for item in items]]
    q = column("quaternion_w", "quaternion_x", "quaternion_y", "quaternion_z")
    up = np.clip(1. - 2. * (q[:, 1] ** 2 + q[:, 2] ** 2), -1., 1.)
    velocity = column("linear_velocity_world_x", "linear_velocity_world_y", "linear_velocity_world_z")
    rates = column("angular_velocity_body_x", "angular_velocity_body_y", "angular_velocity_body_z")
    joint_speed = column("joint_1_velocity", "joint_2_velocity")
    report = {
        "max_tilt_deg": float(np.degrees(np.arccos(up.min()))),
        "max_horizontal_speed_mps": float(np.linalg.norm(velocity[:, :2], axis=1).max()),
        "max_up_speed_mps": float(max(0., velocity[:, 2].max())),
        "max_down_speed_mps": float(max(0., -velocity[:, 2].min())),
        "max_body_rate_radps": np.abs(rates).max(0).tolist(),
        "max_joint_speed_radps": np.abs(joint_speed).max(0).tolist(),
    }
    window = max(1, int(round(ACCELERATION_WINDOW_S / dt)))
    if len(velocity) > window:
        horizontal = (velocity[window:, :2] - velocity[:-window, :2]) / (window * dt)
        report["max_horizontal_acceleration_mps2"] = float(np.linalg.norm(horizontal, axis=1).max())
    if rotor_thrust is not None and len(rotor_thrust):
        report["thrust_range_n"] = [float(rotor_thrust.min()), float(rotor_thrust.max())]
    for section in ("operating", "firmware"):
        limits = getattr(envelope, section)
        exceeded = [key for key, ok in (
            ("tilt", report["max_tilt_deg"] <= limits.max_tilt_deg),
            ("horizontal_speed", report["max_horizontal_speed_mps"] <= limits.max_horizontal_speed_mps),
            ("up_speed", report["max_up_speed_mps"] <= limits.max_up_speed_mps),
            ("down_speed", report["max_down_speed_mps"] <= limits.max_down_speed_mps),
            ("body_rate", all(a <= b for a, b in zip(report["max_body_rate_radps"], limits.body_rate_max_radps))),
            ("joint_speed", all(a <= b for a, b in zip(report["max_joint_speed_radps"], limits.joint_speed_max_radps))),
            ("horizontal_acceleration", report.get("max_horizontal_acceleration_mps2", 0.)
             <= limits.max_horizontal_acceleration_mps2),
        ) if not ok]
        report[f"{section}_exceeded"] = exceeded
    return report
