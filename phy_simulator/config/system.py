"""The complete parameter tree and the entry point that loads it from YAML."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, fields
import hashlib
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from .environment import DisturbanceParameters, GroundParameters, PayloadParameters
from .hardware import (
    AirframeParameters,
    ArmParameters,
    GripperParameters,
    PropulsionParameters,
    SensorParameters,
)
from .quantities import ProvenanceReport, build_config, internal, nested
from .simulation import SimulationParameters

__all__ = [
    "DEFAULT_HARDWARE_CONFIG",
    "DEFAULT_SIMULATION_CONFIG",
    "REPOSITORY_ROOT",
    "SystemParameters",
    "load_system",
]

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HARDWARE_CONFIG = REPOSITORY_ROOT / "configs" / "hardware" / "tarot_real.yaml"
DEFAULT_SIMULATION_CONFIG = REPOSITORY_ROOT / "configs" / "simulation" / "default.yaml"

_HARDWARE_SECTIONS = {
    "airframe": AirframeParameters,
    "propulsion": PropulsionParameters,
    "arm": ArmParameters,
    "gripper": GripperParameters,
    "sensor": SensorParameters,
}
_SIMULATION_SECTIONS = {
    "simulation": SimulationParameters,
    "ground": GroundParameters,
    "disturbance": DisturbanceParameters,
    "payload": PayloadParameters,
}
_FILE_METADATA_KEYS = {"schema_version", "robot_name", "description", "frames"}
SCHEMA_VERSION = 1

@dataclass(kw_only=True)
class SystemParameters:
    """Hardware, environment, and numerics for one simulated system (SI)."""

    airframe: AirframeParameters = nested(AirframeParameters)
    propulsion: PropulsionParameters = nested(PropulsionParameters)
    arm: ArmParameters = nested(ArmParameters)
    gripper: GripperParameters = nested(GripperParameters)
    sensor: SensorParameters = nested(SensorParameters)
    payload: PayloadParameters = nested(PayloadParameters)
    ground: GroundParameters = nested(GroundParameters)
    disturbance: DisturbanceParameters = nested(DisturbanceParameters)
    simulation: SimulationParameters = nested(SimulationParameters)

    provenance: ProvenanceReport | None = internal(default=None)
    config_sources: dict[str, str] = internal(default_factory=dict)

    @classmethod
    def nominal(
        cls,
        hardware: str | Path | None = None,
        simulation: str | Path | None = None,
    ) -> "SystemParameters":
        """Load the configured system; defaults to the repository's configs."""
        return load_system(hardware, simulation)

    def copy(self) -> "SystemParameters":
        return copy.deepcopy(self)

    @property
    def arm_mass(self) -> float:
        if not self.arm.enabled:
            return 0.0
        return float(sum(float(link.mass) for link in self.arm.links) + float(self.gripper.mass))

    @property
    def dry_mass(self) -> float:
        """Airframe plus arm and gripper, without payload."""
        return float(self.airframe.mass) + self.arm_mass

    @property
    def loaded_mass(self) -> float:
        return self.dry_mass + (float(self.payload.mass) if self.payload.enabled else 0.0)

    @property
    def air_density_ratio(self) -> float:
        return float(self.disturbance.air_density) / float(
            self.propulsion.propeller.reference_air_density
        )

    def thrust_to_weight(self, *, loaded: bool = False) -> float:
        gravity = float(self.simulation.gravity)
        if gravity <= 0.0:
            return float("inf")
        mass = self.loaded_mass if loaded else self.dry_mass
        return self.propulsion.maximum_static_thrust(self.air_density_ratio) / (mass * gravity)

    def validate(self) -> None:
        def finite(node, path):
            from dataclasses import is_dataclass
            if is_dataclass(node):
                for field in fields(node):
                    if field.metadata.get("kind") != "internal":
                        finite(getattr(node, field.name), f"{path}.{field.name}")
            elif isinstance(node, (tuple, list)):
                for index, item in enumerate(node):
                    finite(item, f"{path}[{index}]")
            elif isinstance(node, (float, int, np.ndarray, np.number)) and not np.all(np.isfinite(node)):
                raise ValueError(f"{path} must contain finite values")
        finite(self, "system")
        for descriptor in fields(self):
            if descriptor.metadata.get("kind") == "internal":
                continue
            getattr(self, descriptor.name).validate()
        ratio = self.thrust_to_weight()
        if ratio < 1.2:
            raise ValueError(
                f"dry thrust-to-weight {ratio:.2f} is below 1.2: the configured "
                "propulsion cannot lift the configured vehicle"
            )

    def to_dict(self) -> dict[str, Any]:
        """SI values only; provenance is available from :attr:`provenance`."""
        def convert(value: Any) -> Any:
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, (np.floating, np.integer)):
                return value.item()
            if isinstance(value, Mapping):
                return {key: convert(child) for key, child in value.items()}
            if isinstance(value, (list, tuple)):
                return [convert(child) for child in value]
            return value

        result = {}
        for descriptor in fields(self):
            if descriptor.metadata.get("kind") == "internal":
                continue
            result[descriptor.name] = convert(asdict(getattr(self, descriptor.name)))
        return result

def _read_yaml(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: configuration root must be a mapping")
    version = data.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ValueError(f"{path}: schema_version must be {SCHEMA_VERSION}, got {version!r}")
    return data

def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

_CACHE: dict[tuple[str, str, str, str], SystemParameters] = {}

def load_system(
    hardware: str | Path | None = None,
    simulation: str | Path | None = None,
) -> SystemParameters:
    'Parse, unit-convert, derive, and validate a hardware + simulation pair.'
    hardware_path = Path(hardware) if hardware is not None else DEFAULT_HARDWARE_CONFIG
    simulation_path = Path(simulation) if simulation is not None else DEFAULT_SIMULATION_CONFIG
    key = (
        str(hardware_path.resolve()),
        str(simulation_path.resolve()),
        _digest(hardware_path),
        _digest(simulation_path),
    )
    cached = _CACHE.get(key)
    if cached is not None:
        return cached.copy()

    hardware_data = _read_yaml(hardware_path)
    simulation_data = _read_yaml(simulation_path)
    report = ProvenanceReport()

    def sections(data: Mapping[str, Any], expected: Mapping[str, type], path: Path,
                 require_source: bool) -> dict[str, Any]:
        unknown = set(data) - set(expected) - _FILE_METADATA_KEYS
        if unknown:
            raise ValueError(f"{path}: unknown sections {sorted(unknown)}")
        missing = set(expected) - set(data)
        if missing:
            raise ValueError(f"{path}: missing sections {sorted(missing)}")
        return {
            name: build_config(config_type, data[name], path=name, report=report,
                               require_source=require_source)
            for name, config_type in expected.items()
        }

    built = sections(hardware_data, _HARDWARE_SECTIONS, hardware_path, require_source=True)
    built.update(sections(simulation_data, _SIMULATION_SECTIONS, simulation_path,
                          require_source=False))
    built["propulsion"].propeller.resolve(report, "propulsion.propeller")

    system = SystemParameters(
        **built,
        provenance=report,
        config_sources={
            "hardware_path": str(hardware_path),
            "hardware_sha256": _digest(hardware_path),
            "hardware_robot_name": str(hardware_data.get("robot_name", "")),
            "simulation_path": str(simulation_path),
            "simulation_sha256": _digest(simulation_path),
        },
    )
    system.validate()
    _CACHE[key] = system
    return system.copy()
