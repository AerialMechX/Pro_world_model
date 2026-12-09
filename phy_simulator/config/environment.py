"""Environment and task-object parameters: ground, air, disturbances, payload."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .quantities import FloatArray, flag, quantity, text

__all__ = ["DisturbanceParameters", "GroundParameters", "PayloadParameters"]

def _non_negative(name: str, value: object) -> None:
    if not np.all(np.isfinite(value)) or np.any(np.asarray(value, dtype=np.float64) < 0.0):
        raise ValueError(f"{name} must be non-negative")

def _positive(name: str, value: object) -> None:
    if not np.all(np.isfinite(value)) or np.any(np.asarray(value, dtype=np.float64) <= 0.0):
        raise ValueError(f"{name} must be strictly positive")

@dataclass(kw_only=True)
class DisturbanceParameters:
    'Air mass and unmodelled external effects.'

    air_density: float = quantity("density")
    wind_velocity_world: FloatArray = quantity("velocity", shape=(3,), default=[0, 0, 0])
    constant_force_world: FloatArray = quantity("force", shape=(3,), default=[0, 0, 0])
    constant_torque_body: FloatArray = quantity("torque", shape=(3,), default=[0, 0, 0])
    gust_time_constant: float = quantity("time")
    gust_standard_deviation: float = quantity("velocity", default=0.0)

    def validate(self) -> None:
        _positive("disturbance.air_density", self.air_density)
        for name in ("wind_velocity_world", "constant_force_world", "constant_torque_body"):
            setattr(self, name, np.asarray(getattr(self, name), dtype=np.float64).reshape(3))
        _positive("disturbance.gust_time_constant", self.gust_time_constant)
        _non_negative("disturbance.gust_standard_deviation", self.gust_standard_deviation)

@dataclass(kw_only=True)
class GroundParameters:
    """Flat ground: compliant contact for the airframe and gripper, plus
    rotor ground effect."""

    enabled: bool = flag(default=True)
    height: float = quantity("length", default=0.0)
    table_enabled: bool = flag(default=False)
    table_center: FloatArray = quantity("length", shape=(2,), default=[0, 0])
    table_size: FloatArray = quantity("length", shape=(2,), default=[1.2, 1.2])
    table_height: float = quantity("length", default=0.6)
    vehicle_contact_enabled: bool = flag(default=True)
    gripper_contact_enabled: bool = flag(default=True)
    normal_stiffness: float = quantity("linear_stiffness")
    normal_damping: float = quantity("linear_damping")
    friction_coefficient: float = quantity("dimensionless")
    friction_smoothing_velocity: float = quantity("velocity")
    ground_effect_enabled: bool = flag(default=True)
    ground_effect_cutoff_radii: float = quantity("dimensionless")
    maximum_ground_effect_gain: float = quantity("dimensionless")

    def surface_height(self, position: FloatArray) -> float:
        """Top of the finite table footprint, otherwise the ground plane."""
        xy = np.asarray(position, dtype=float)[:2]
        if self.table_enabled and np.all(np.abs(xy - self.table_center) <= self.table_size / 2):
            return max(float(self.height), float(self.table_height))
        return float(self.height)

    def validate(self) -> None:
        self.table_center = np.asarray(self.table_center, dtype=float).reshape(2)
        self.table_size = np.asarray(self.table_size, dtype=float).reshape(2)
        _positive("ground.table_size", self.table_size)
        if self.table_enabled and self.table_height <= self.height:
            raise ValueError("table_height must be above the ground")
        _non_negative("ground.normal_stiffness", self.normal_stiffness)
        _non_negative("ground.normal_damping", self.normal_damping)
        _non_negative("ground.friction_coefficient", self.friction_coefficient)
        _positive("ground.friction_smoothing_velocity", self.friction_smoothing_velocity)
        _positive("ground.ground_effect_cutoff_radii", self.ground_effect_cutoff_radii)
        if float(self.maximum_ground_effect_gain) < 1.0:
            raise ValueError("ground.maximum_ground_effect_gain must be at least 1")

@dataclass(kw_only=True)
class PayloadParameters:
    """A single rigid box or upright-axis cylinder; water motion is not modelled."""

    enabled: bool = flag(default=True)
    shape: str = text(default="box", choices=("box", "cylinder"))
    grasp_position: FloatArray = quantity("length", shape=(3,), default=[0, 0, 0])
    mass: float = quantity("mass")
    dimensions: FloatArray = quantity("length", shape=(3,))
    linear_drag: float = quantity("linear_damping")
    angular_drag: float = quantity("rotational_damping")
    ground_height: float = quantity("length", default=0.0)
    restitution: float = quantity("dimensionless")
    ground_friction: float = quantity("dimensionless")
    resting_speed_threshold: float = quantity("velocity")

    @property
    def inertia(self) -> FloatArray:
        x, y, z = (float(value) for value in self.dimensions)
        mass = float(self.mass)
        if self.shape == "cylinder":
            radius = x / 2
            transverse = mass * (3 * radius**2 + z**2) / 12
            return np.diag([transverse, transverse, mass * radius**2 / 2])
        return np.diag(
            [mass * (y * y + z * z) / 12.0, mass * (x * x + z * z) / 12.0,
             mass * (x * x + y * y) / 12.0]
        )

    def support_point(self, direction_body: FloatArray) -> FloatArray:
        """Extreme point in a body-frame direction (face centre for tied axes)."""
        direction = np.asarray(direction_body, dtype=float)
        if self.shape == "box":
            return np.sign(np.where(np.abs(direction) < 1e-10, 0.0, direction)) * self.dimensions / 2
        radial = direction[:2]
        norm = np.linalg.norm(radial)
        xy = np.zeros(2) if norm < 1e-10 else radial * self.dimensions[0] / (2 * norm)
        return np.r_[xy, np.sign(direction[2]) * self.half_height]

    @property
    def half_height(self) -> float:
        return 0.5 * float(self.dimensions[2])

    @property
    def resting_height(self) -> float:
        return float(self.ground_height) + self.half_height

    def validate(self) -> None:
        self.dimensions = np.asarray(self.dimensions, dtype=np.float64).reshape(3)
        self.grasp_position = np.asarray(self.grasp_position, dtype=float).reshape(3)
        if self.shape not in ("box", "cylinder"):
            raise ValueError("payload.shape must be box or cylinder")
        if self.shape == "cylinder" and not np.isclose(self.dimensions[0], self.dimensions[1]):
            raise ValueError("cylinder dimensions must be [diameter, diameter, height]")
        _positive("payload.mass", self.mass)
        _positive("payload.dimensions", self.dimensions)
        _non_negative("payload.linear_drag", self.linear_drag)
        _non_negative("payload.angular_drag", self.angular_drag)
        _non_negative("payload.ground_friction", self.ground_friction)
        _non_negative("payload.resting_speed_threshold", self.resting_speed_threshold)
        if not 0.0 <= float(self.restitution) <= 1.0:
            raise ValueError("payload.restitution must lie in [0, 1]")
