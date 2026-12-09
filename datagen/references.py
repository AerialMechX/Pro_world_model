'Smooth, reproducible reference trajectories.'

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

def _as_1d(value: Sequence[float] | FloatArray, size: int, name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size != size:
        raise ValueError(f"{name} must contain {size} values, got {array.size}")
    return array

def _stable_id(prefix: str, payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"{prefix}-{hashlib.sha256(encoded).hexdigest()[:16]}"

@dataclass(frozen=True)
class ReferenceSample:
    """A controller reference evaluated at one instant."""

    position: FloatArray
    velocity: FloatArray
    acceleration: FloatArray
    yaw: float
    yaw_rate: float
    joint_position: FloatArray
    joint_velocity: FloatArray
    joint_acceleration: FloatArray
    gripper: float

@dataclass(frozen=True)
class FourierSignal:
    """A vector-valued finite random Fourier series."""

    offset: FloatArray
    omega: FloatArray
    sin_coeff: FloatArray
    cos_coeff: FloatArray

    def __post_init__(self) -> None:
        dimensions = self.offset.size
        harmonics = self.omega.size
        if self.sin_coeff.shape != (dimensions, harmonics):
            raise ValueError("sin_coeff has inconsistent shape")
        if self.cos_coeff.shape != (dimensions, harmonics):
            raise ValueError("cos_coeff has inconsistent shape")
        if np.any(self.omega < 0.0):
            raise ValueError("angular frequencies must be non-negative")

    @property
    def dimensions(self) -> int:
        return int(self.offset.size)

    def evaluate(self, time_s: float, derivative: int = 0) -> FloatArray:
        """Evaluate value or its first/second time derivative."""
        if derivative not in (0, 1, 2):
            raise ValueError("only derivatives 0, 1, and 2 are supported")
        phase = self.omega * float(time_s)
        sin_phase = np.sin(phase)
        cos_phase = np.cos(phase)
        if derivative == 0:
            return self.offset + self.sin_coeff @ sin_phase + self.cos_coeff @ cos_phase
        if derivative == 1:
            return (self.sin_coeff * self.omega) @ cos_phase - (
                self.cos_coeff * self.omega
            ) @ sin_phase
        omega_sq = self.omega * self.omega
        return -(
            (self.sin_coeff * omega_sq) @ sin_phase
            + (self.cos_coeff * omega_sq) @ cos_phase
        )

    def serializable(self) -> dict[str, object]:
        return {
            "offset": self.offset.tolist(),
            "omega": self.omega.tolist(),
            "sin_coeff": self.sin_coeff.tolist(),
            "cos_coeff": self.cos_coeff.tolist(),
        }

def random_fourier_signal(
    rng: np.random.Generator,
    *,
    offset: Sequence[float],
    amplitude: Sequence[float],
    frequency_hz: Tuple[float, float],
    harmonics: int = 6,
    max_velocity: Optional[Sequence[float]] = None,
    max_acceleration: Optional[Sequence[float]] = None,
) -> FourierSignal:
    'Sample a bounded, band-limited signal.'
    offset_array = np.asarray(offset, dtype=np.float64).reshape(-1)
    dimensions = offset_array.size
    amplitude_array = _as_1d(amplitude, dimensions, "amplitude")
    if np.any(amplitude_array < 0.0):
        raise ValueError("amplitudes must be non-negative")
    if harmonics < 1:
        raise ValueError("harmonics must be positive")
    low_hz, high_hz = map(float, frequency_hz)
    if not (0.0 <= low_hz <= high_hz):
        raise ValueError("frequency_hz must be ordered and non-negative")

    if high_hz == 0.0:
        omega = np.zeros(harmonics, dtype=np.float64)
    elif low_hz == 0.0:
        omega = 2.0 * np.pi * np.sort(rng.uniform(0.05 * high_hz, high_hz, harmonics))
    else:
        omega = 2.0 * np.pi * np.sort(
            np.exp(rng.uniform(np.log(low_hz), np.log(high_hz), harmonics))
        )
    raw = rng.normal(size=(dimensions, harmonics, 2))
    magnitude_sum = np.sum(np.abs(raw), axis=(1, 2))
    scale = np.divide(
        amplitude_array,
        magnitude_sum,
        out=np.zeros_like(amplitude_array),
        where=magnitude_sum > 0.0,
    )
    sin_coeff = raw[:, :, 0] * scale[:, None]
    cos_coeff = raw[:, :, 1] * scale[:, None]

    signal = FourierSignal(offset_array, omega, sin_coeff, cos_coeff)
    duration = max(20.0, 4.0 / max(high_hz, 0.05))
    grid = np.linspace(0.0, duration, 4096, dtype=np.float64)
    derivative_scale = np.ones(dimensions, dtype=np.float64)
    for order, limits, label in (
        (1, max_velocity, "max_velocity"),
        (2, max_acceleration, "max_acceleration"),
    ):
        if limits is None:
            continue
        limit_array = _as_1d(limits, dimensions, label)
        if np.any(limit_array <= 0.0):
            raise ValueError(f"{label} values must be positive")
        phase = np.outer(grid, signal.omega)
        if order == 1:
            sampled = (
                np.cos(phase) @ (signal.sin_coeff * signal.omega).T
                - np.sin(phase) @ (signal.cos_coeff * signal.omega).T
            )
        else:
            omega_sq = signal.omega * signal.omega
            sampled = -(
                np.sin(phase) @ (signal.sin_coeff * omega_sq).T
                + np.cos(phase) @ (signal.cos_coeff * omega_sq).T
            )
        observed = np.max(np.abs(sampled), axis=0)
        derivative_scale = np.minimum(
            derivative_scale,
            np.divide(limit_array, observed, out=np.ones_like(observed), where=observed > 0.0),
        )
    derivative_scale = np.minimum(derivative_scale, 1.0)
    return FourierSignal(
        offset_array,
        omega,
        sin_coeff * derivative_scale[:, None],
        cos_coeff * derivative_scale[:, None],
    )

def periodic_gp_signal(
    rng: np.random.Generator, *, offset: Sequence[float], amplitude: Sequence[float],
    frequency_hz: Tuple[float, float], harmonics: int = 8,
    max_velocity: Optional[Sequence[float]] = None,
    max_acceleration: Optional[Sequence[float]] = None,
) -> FourierSignal:
    'Bounded spectral approximation to three periodic GP kernels.'
    from scipy.special import ive

    offset = np.asarray(offset, dtype=float).reshape(-1)
    amplitude = _as_1d(amplitude, len(offset), "amplitude")
    low, high = map(float, frequency_hz)
    if not np.isfinite(offset).all() or not np.isfinite(amplitude).all() or np.any(amplitude < 0):
        raise ValueError("GP offsets and nonnegative amplitudes must be finite")
    if not 0 <= low <= high or not np.isfinite(high) or harmonics < 1:
        raise ValueError("invalid GP frequency range or harmonic count")
    if high == 0:
        return FourierSignal(offset, np.zeros(1), np.zeros((len(offset), 1)), np.zeros((len(offset), 1)))
    count = len(offset) * 3 * harmonics
    omega = np.empty(count)
    sine, cosine = np.zeros((len(offset), count)), np.zeros((len(offset), count))
    order = np.arange(1, harmonics + 1)
    for axis in range(len(offset)):
        for component, length in enumerate((1.3, 3.0, 4.0)):
            sl = slice((axis * 3 + component) * harmonics, (axis * 3 + component + 1) * harmonics)
            frequency = np.exp(rng.uniform(np.log(max(low, high / 20)), np.log(high)))
            omega[sl] = 2 * np.pi * frequency * order
            std = np.sqrt(2 * ive(order, 1 / length**2) / 3)
            sine[axis, sl], cosine[axis, sl] = rng.normal(size=(2, harmonics)) * std

    magnitude = np.hypot(sine, cosine)
    scale = np.minimum(1., amplitude / np.maximum(magnitude.sum(1), 1e-30))
    for power, limits in ((1, max_velocity), (2, max_acceleration)):
        if limits is not None:
            limit = _as_1d(limits, len(offset), "derivative limits")
            if not np.isfinite(limit).all() or np.any(limit <= 0):
                raise ValueError("GP derivative limits must be finite and positive")
            scale = np.minimum(scale, limit / np.maximum((magnitude * omega**power).sum(1), 1e-30))
    return FourierSignal(offset, omega, sine * scale[:, None], cosine * scale[:, None])

@dataclass(frozen=True)
class QuinticTransition:
    """A scalar minimum-jerk transition with analytic derivatives."""

    start_time: float
    end_time: float
    start_value: float
    end_value: float

    def evaluate(self, time_s: float, derivative: int = 0) -> float:
        if derivative not in (0, 1, 2):
            raise ValueError("only derivatives 0, 1, and 2 are supported")
        duration = self.end_time - self.start_time
        if duration <= 0.0:
            raise ValueError("transition end_time must be after start_time")
        if time_s <= self.start_time:
            return float(self.start_value if derivative == 0 else 0.0)
        if time_s >= self.end_time:
            return float(self.end_value if derivative == 0 else 0.0)
        u = (float(time_s) - self.start_time) / duration
        delta = self.end_value - self.start_value
        if derivative == 0:
            blend = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
            return float(self.start_value + delta * blend)
        if derivative == 1:
            blend = (30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4) / duration
            return float(delta * blend)
        blend = (60.0 * u - 180.0 * u**2 + 120.0 * u**3) / (duration * duration)
        return float(delta * blend)

@dataclass(frozen=True)
class PiecewiseTransition:
    'A chain of minimum-jerk segments separated by holds.'

    segments: tuple[QuinticTransition, ...]

    def __post_init__(self) -> None:
        if not self.segments:
            raise ValueError("a piecewise transition needs at least one segment")
        for previous, following in zip(self.segments, self.segments[1:]):
            if following.start_time < previous.end_time - 1.0e-12:
                raise ValueError("piecewise transition segments must not overlap")
            if abs(following.start_value - previous.end_value) > 1.0e-9:
                raise ValueError("piecewise transition segments must join continuously")

    @classmethod
    def from_waypoints(
        cls, waypoints: Sequence[tuple[float, float, float]]
    ) -> "PiecewiseTransition":
        'Build from ``(start_time, end_time, value_at_end)`` waypoints.'
        if len(waypoints) < 2:
            raise ValueError("at least two waypoints are required")
        segments = []
        value = float(waypoints[0][2])
        for start, end, target in waypoints[1:]:
            segments.append(QuinticTransition(float(start), float(end), value, float(target)))
            value = float(target)
        return cls(tuple(segments))

    @property
    def start_value(self) -> float:
        return float(self.segments[0].start_value)

    @property
    def end_value(self) -> float:
        return float(self.segments[-1].end_value)

    @property
    def start_time(self) -> float:
        return float(self.segments[0].start_time)

    @property
    def end_time(self) -> float:
        return float(self.segments[-1].end_time)

    def evaluate(self, time_s: float, derivative: int = 0) -> float:
        time_value = float(time_s)
        if time_value <= self.segments[0].start_time:
            return float(self.segments[0].start_value if derivative == 0 else 0.0)
        for segment in self.segments:
            if time_value < segment.end_time:
                return segment.evaluate(time_value, derivative)
        return float(self.segments[-1].end_value if derivative == 0 else 0.0)

    def serializable(self) -> dict[str, object]:
        return {"segments": [dict(segment.__dict__) for segment in self.segments]}

ScalarSchedule = QuinticTransition | PiecewiseTransition

@dataclass(frozen=True)
class SmoothReference:
    """Band-limited vehicle/arm reference plus smooth gripper schedule."""

    position_signal: FourierSignal
    yaw_signal: FourierSignal
    joint_signal: FourierSignal
    gripper_transition: ScalarSchedule
    scenario: str
    seed: int
    group_id: str
    reference_id: str
    vertical_transition: Optional[ScalarSchedule] = None
    horizontal_transition: Optional[ScalarSchedule] = None
    position_transitions: tuple[ScalarSchedule, ...] = ()

    def sample(self, time_s: float) -> ReferenceSample:
        position = self.position_signal.evaluate(time_s, 0)
        velocity = self.position_signal.evaluate(time_s, 1)
        acceleration = self.position_signal.evaluate(time_s, 2)
        if self.vertical_transition is not None:
            position = position.copy()
            velocity = velocity.copy()
            acceleration = acceleration.copy()
            position[2] += self.vertical_transition.evaluate(time_s, 0)
            velocity[2] += self.vertical_transition.evaluate(time_s, 1)
            acceleration[2] += self.vertical_transition.evaluate(time_s, 2)
        if self.horizontal_transition is not None:
            position = position.copy(); velocity = velocity.copy(); acceleration = acceleration.copy()
            position[0] += self.horizontal_transition.evaluate(time_s, 0)
            velocity[0] += self.horizontal_transition.evaluate(time_s, 1)
            acceleration[0] += self.horizontal_transition.evaluate(time_s, 2)
        for axis, schedule in enumerate(self.position_transitions):
            position[axis] += schedule.evaluate(time_s, 0)
            velocity[axis] += schedule.evaluate(time_s, 1)
            acceleration[axis] += schedule.evaluate(time_s, 2)
        yaw = self.yaw_signal.evaluate(time_s, 0)
        yaw_rate = self.yaw_signal.evaluate(time_s, 1)
        return ReferenceSample(
            position=position,
            velocity=velocity,
            acceleration=acceleration,
            yaw=float(yaw[0]),
            yaw_rate=float(yaw_rate[0]),
            joint_position=self.joint_signal.evaluate(time_s, 0),
            joint_velocity=self.joint_signal.evaluate(time_s, 1),
            joint_acceleration=self.joint_signal.evaluate(time_s, 2),
            gripper=self.gripper_transition.evaluate(time_s, 0),
        )

    def serializable(self) -> dict[str, object]:
        return {
            "scenario": self.scenario,
            "seed": self.seed,
            "group_id": self.group_id,
            "reference_id": self.reference_id,
            "position": self.position_signal.serializable(),
            "yaw": self.yaw_signal.serializable(),
            "joint": self.joint_signal.serializable(),
            "gripper_transition": _schedule_dict(self.gripper_transition),
            "vertical_transition": _schedule_dict(self.vertical_transition),
            "horizontal_transition": _schedule_dict(self.horizontal_transition),
            "position_transitions": [_schedule_dict(s) for s in self.position_transitions],
        }

def _schedule_dict(schedule: "ScalarSchedule | None") -> object:
    if schedule is None:
        return None
    if isinstance(schedule, PiecewiseTransition):
        return schedule.serializable()
    return dict(schedule.__dict__)

def reference_identifiers(
    scenario: str,
    seed: int,
    group: Optional[str],
    signals: Sequence[FourierSignal],
) -> tuple[str, str]:
    """Return stable group and instance IDs for a sampled reference."""
    group_payload = {"scenario": scenario, "group": group or f"seed-{seed // 8}"}
    group_id = _stable_id("refgrp", group_payload)
    instance_payload = {
        "scenario": scenario,
        "seed": int(seed),
        "signals": [signal.serializable() for signal in signals],
    }
    return group_id, _stable_id("ref", instance_payload)
