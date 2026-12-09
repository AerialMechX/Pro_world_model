'Unit conversion for configuration quantities.'

from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = ["UNITS", "convert", "unit_factor", "units_for"]

_RPM = 2.0 * math.pi / 60.0

_PER_RPM_SQUARED = (60.0 / (2.0 * math.pi)) ** 2
_GRAVITY = 9.80665

UNITS: dict[str, dict[str, float]] = {
    "dimensionless": {"1": 1.0, "-": 1.0, "ratio": 1.0, "percent": 0.01},
    "count": {"count": 1.0},
    "length": {"m": 1.0, "cm": 1.0e-2, "mm": 1.0e-3, "in": 0.0254},
    "mass": {"kg": 1.0, "g": 1.0e-3},
    "inertia": {
        "kg*m^2": 1.0, "kg*cm^2": 1.0e-4, "kg*mm^2": 1.0e-6,
        "g*cm^2": 1.0e-7, "g*mm^2": 1.0e-9,
    },
    "angle": {"rad": 1.0, "deg": math.pi / 180.0},
    "angular_velocity": {"rad/s": 1.0, "deg/s": math.pi / 180.0, "rpm": _RPM},
    "angular_acceleration": {"rad/s^2": 1.0, "deg/s^2": math.pi / 180.0},
    "time": {"s": 1.0, "ms": 1.0e-3},
    "frequency": {"Hz": 1.0},
    "velocity": {"m/s": 1.0},
    "acceleration": {"m/s^2": 1.0},
    "density": {"kg/m^3": 1.0},
    "force": {"N": 1.0, "gf": _GRAVITY * 1.0e-3, "kgf": _GRAVITY},
    "torque": {"N*m": 1.0, "N*cm": 1.0e-2, "N*mm": 1.0e-3, "kgf*cm": _GRAVITY * 1.0e-2},
    "voltage": {"V": 1.0},
    "current": {"A": 1.0, "mA": 1.0e-3},
    "resistance": {"ohm": 1.0, "mohm": 1.0e-3},

    "motor_velocity_constant": {"rpm/V": _RPM, "(rad/s)/V": 1.0},
    "torque_constant": {"N*m/A": 1.0},
    "thrust_coefficient": {
        "N/(rad/s)^2": 1.0,
        "N/rpm^2": _PER_RPM_SQUARED,
        "N/krpm^2": _PER_RPM_SQUARED * 1.0e-6,
    },
    "torque_coefficient": {
        "N*m/(rad/s)^2": 1.0,
        "N*m/rpm^2": _PER_RPM_SQUARED,
        "N*m/krpm^2": _PER_RPM_SQUARED * 1.0e-6,
    },
    "rotational_stiffness": {"N*m/rad": 1.0},
    "rotational_damping": {"N*m*s/rad": 1.0},
    "rotational_integral_gain": {"N*m/(rad*s)": 1.0},
    "linear_damping": {"N*s/m": 1.0},
    "quadratic_damping": {"N*s^2/m^2": 1.0},
    "linear_stiffness": {"N/m": 1.0},

    "rotor_drag_coefficient": {"N*s/(m*rad)": 1.0},
}

_ALIASES = {"inertia_scalar": "inertia"}

def _normalize(unit: str) -> str:
    return "".join(str(unit).split())

def units_for(dimension: str) -> dict[str, float]:
    table = UNITS.get(_ALIASES.get(dimension, dimension))
    if table is None:
        raise ValueError(f"unknown physical dimension {dimension!r}")
    return table

def unit_factor(unit: str, dimension: str, path: str = "") -> float:
    """Multiplier that takes a value written in ``unit`` to SI."""
    table = units_for(dimension)
    normalized = _normalize(unit)
    if normalized not in table:
        where = f"{path}: " if path else ""
        raise ValueError(
            f"{where}unit {unit!r} is not a valid {dimension} unit; "
            f"use one of {sorted(table)}"
        )
    return table[normalized]

def convert(value: Any, unit: str, dimension: str, path: str = "") -> float | np.ndarray:
    """Convert a scalar or (nested) list written in ``unit`` to SI."""
    factor = unit_factor(unit, dimension, path)
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: value {value!r} is not numeric") from error
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{path}: value must be finite")
    scaled = array * factor
    return float(scaled) if scaled.ndim == 0 else scaled
