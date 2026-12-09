"""Numerical settings of the simulator; no physical hardware lives here."""

from __future__ import annotations

from dataclasses import dataclass

from .quantities import integer, quantity, text

__all__ = ["INTEGRATORS", "SimulationParameters"]

INTEGRATORS = ("rk4", "semi_implicit")

@dataclass(kw_only=True)
class SimulationParameters:
    'Timestep, integrator, and numerical guards.'

    physics_dt: float = quantity("time")
    substeps: int = integer(default=1, minimum=1)
    joint_stop_substeps: int = integer(default=16, minimum=1)
    joint_stop_margin: float = quantity("angle", default=0.02)
    integrator: str = text(default="rk4", choices=INTEGRATORS)
    gravity: float = quantity("acceleration")
    mass_matrix_regularization: float = quantity("dimensionless", default=1.0e-10)
    condition_number_limit: float = quantity("dimensionless", default=1.0e10)
    condition_check_stride: int = integer(default=25, minimum=1)
    maximum_linear_speed: float = quantity("velocity", default=200.0)
    maximum_angular_speed: float = quantity("angular_velocity", default=500.0)

    @property
    def inner_dt(self) -> float:
        return float(self.physics_dt) / int(self.substeps)

    def validate(self) -> None:
        if float(self.physics_dt) <= 0.0:
            raise ValueError("simulation.physics_dt must be positive")
        if float(self.gravity) < 0.0:
            raise ValueError("simulation.gravity must be non-negative")
        if int(self.substeps) < 1 or int(self.condition_check_stride) < 1:
            raise ValueError("simulation substeps and condition_check_stride must be >= 1")
        if self.joint_stop_substeps < 1 or self.joint_stop_margin <= 0:
            raise ValueError("joint stop refinement settings must be positive")
        if self.integrator not in INTEGRATORS:
            raise ValueError(f"simulation.integrator must be one of {INTEGRATORS}")
        for name in ("condition_number_limit", "maximum_linear_speed", "maximum_angular_speed"):
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"simulation.{name} must be positive")
        if float(self.mass_matrix_regularization) < 0.0:
            raise ValueError("simulation.mass_matrix_regularization must be non-negative")
