'Schema-driven parsing of configuration files, with provenance tracking.'

from __future__ import annotations

from dataclasses import MISSING, dataclass, field, fields
import math
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .units import convert, units_for

FloatArray = NDArray[np.float64]

__all__ = [
    "SOURCES",
    "FloatArray",
    "ProvenanceRecord",
    "ProvenanceReport",
    "build_config",
    "flag",
    "integer",
    "internal",
    "nested",
    "quantity",
    "sequence",
    "text",
    "parse_inertia",
    "parse_orientation",
]

SOURCES = ("measured", "manufacturer_spec", "provisional", "derived", "model_default")
_QUANTITY_KEYS = frozenset({"value", "unit", "source", "note", "reference", "convention"})
_DOCUMENTATION_KEYS = frozenset({"description", "notes"})
_ORIENTATION_UNITS = ("quaternion_wxyz", "rpy_deg", "rpy_rad")

@dataclass(frozen=True)
class ProvenanceRecord:
    """Where one configured value came from."""

    path: str
    source: str
    unit: str
    value: Any
    note: str = ""
    reference: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "source": self.source,
            "unit": self.unit,
            "value": self.value,
            "note": self.note,
            "reference": self.reference,
        }

class ProvenanceReport:
    """All provenance records gathered while loading one parameter tree."""

    def __init__(self) -> None:
        self._records: dict[str, ProvenanceRecord] = {}

    def add(self, record: ProvenanceRecord) -> None:
        self._records[record.path] = record

    def get(self, path: str) -> ProvenanceRecord | None:
        return self._records.get(path)

    def __iter__(self) -> Iterator[ProvenanceRecord]:
        return iter(self._records.values())

    def __len__(self) -> int:
        return len(self._records)

    def paths_with_source(self, *sources: str) -> list[str]:
        return sorted(r.path for r in self._records.values() if r.source in sources)

    def counts(self) -> dict[str, int]:
        result = {source: 0 for source in SOURCES}
        for record in self._records.values():
            result[record.source] += 1
        return result

    def as_rows(self) -> list[dict[str, Any]]:
        return [self._records[path].as_dict() for path in sorted(self._records)]

def _field(default: Any, metadata: dict[str, Any]) -> Any:
    if default is MISSING:
        return field(metadata=metadata)
    if isinstance(default, (list, tuple, np.ndarray)):
        frozen = np.asarray(default, dtype=np.float64)
        return field(default_factory=lambda: frozen.copy(), metadata=metadata)
    return field(default=default, metadata=metadata)

def quantity(
    dimension: str,
    *,
    shape: Sequence[int | None] = (),
    default: Any = MISSING,
    optional: bool = False,
    doc: str = "",
) -> Any:
    """A physical quantity with a checked dimension and shape."""
    if dimension not in ("orientation",):
        units_for(dimension)  # fail at import time on a bad schema
    if optional and default is MISSING:
        default = None
    return _field(
        default,
        {"kind": "quantity", "dimension": dimension, "shape": tuple(shape), "doc": doc},
    )

def flag(*, default: Any = MISSING, doc: str = "") -> Any:
    return _field(default, {"kind": "flag", "doc": doc})

def integer(*, default: Any = MISSING, minimum: int | None = None, doc: str = "") -> Any:
    return _field(default, {"kind": "integer", "minimum": minimum, "doc": doc})

def text(*, default: Any = MISSING, choices: Sequence[str] = (), doc: str = "") -> Any:
    return _field(default, {"kind": "text", "choices": tuple(choices), "doc": doc})

def nested(config_type: type, *, doc: str = "") -> Any:
    return field(metadata={"kind": "nested", "type": config_type, "doc": doc})

def sequence(config_type: type, *, length: int | None = None, doc: str = "") -> Any:
    return field(
        metadata={"kind": "sequence", "type": config_type, "length": length, "doc": doc}
    )

def internal(*, default: Any = None, default_factory: Any = MISSING) -> Any:
    """Bookkeeping attached to a config object that is not read from files."""
    metadata = {"kind": "internal"}
    if default_factory is not MISSING:
        return field(default_factory=default_factory, repr=False, compare=False, metadata=metadata)
    return field(default=default, repr=False, compare=False, metadata=metadata)

def parse_orientation(value: Any, unit: str, path: str) -> FloatArray:
    'Return a unit scalar-first quaternion for a written orientation.'
    normalized = "".join(str(unit).split())
    if normalized not in _ORIENTATION_UNITS:
        raise ValueError(
            f"{path}: orientation unit must be one of {_ORIENTATION_UNITS}, got {unit!r}"
        )
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if normalized == "quaternion_wxyz":
        if array.size != 4:
            raise ValueError(f"{path}: quaternion_wxyz needs 4 values")
        norm = float(np.linalg.norm(array))
        if norm < 1.0e-9:
            raise ValueError(f"{path}: quaternion has zero norm")
        return array / norm
    if array.size != 3:
        raise ValueError(f"{path}: {normalized} needs [roll, pitch, yaw]")
    if normalized == "rpy_deg":
        array = np.deg2rad(array)
    half = 0.5 * array
    cr, cp, cy = np.cos(half)
    sr, sp, sy = np.sin(half)
    quaternion = np.asarray(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
    )
    return quaternion / float(np.linalg.norm(quaternion))

def parse_inertia(value: Any, unit: str, convention: str, path: str) -> FloatArray:
    'Return a symmetric 3x3 inertia tensor in kg*m^2.'
    if convention not in ("tensor", "products_of_inertia"):
        raise ValueError(f"{path}: convention must be 'tensor' or 'products_of_inertia'")
    if isinstance(value, Mapping):
        unknown = set(value) - {"xx", "yy", "zz", "xy", "xz", "yz"}
        if unknown:
            raise ValueError(f"{path}: unknown inertia components {sorted(unknown)}")
        components = [float(value.get(key, 0.0)) for key in ("xx", "yy", "zz", "xy", "xz", "yz")]
    else:
        array = np.asarray(value, dtype=np.float64)
        if array.shape == (3, 3):
            components = [
                array[0, 0], array[1, 1], array[2, 2], array[0, 1], array[0, 2], array[1, 2]
            ]
            if not np.allclose(array, array.T):
                raise ValueError(f"{path}: inertia matrix must be symmetric")
        elif array.size == 6:
            components = list(array.reshape(6))
        else:
            raise ValueError(f"{path}: inertia needs {{xx..yz}}, 6 values, or a 3x3 matrix")
    xx, yy, zz, xy, xz, yz = convert(components, unit, "inertia", path)
    if convention == "products_of_inertia":
        xy, xz, yz = -xy, -xz, -yz
    tensor = np.asarray([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], dtype=np.float64)
    check_physical_inertia(tensor, path)
    return tensor

def check_physical_inertia(tensor: FloatArray, path: str) -> None:
    """Reject inertia tensors no rigid body can have."""
    matrix = np.asarray(tensor, dtype=np.float64).reshape(3, 3)
    if not np.allclose(matrix, matrix.T, atol=1.0e-12):
        raise ValueError(f"{path}: inertia tensor must be symmetric")
    principal = np.linalg.eigvalsh(matrix)
    if np.min(principal) <= 0.0:
        raise ValueError(f"{path}: inertia tensor must be positive definite")

    total = float(np.sum(principal))
    if np.any(principal > 0.5 * total * (1.0 + 1.0e-9)):
        raise ValueError(
            f"{path}: principal moments {principal} violate the triangle inequality "
            "(I_a <= I_b + I_c); check units and the product-of-inertia convention"
        )

def _check_shape(value: Any, shape: tuple[int | None, ...], path: str) -> None:
    array = np.asarray(value)
    if len(shape) == 0:
        if array.ndim != 0:
            raise ValueError(f"{path}: expected a scalar, got shape {array.shape}")
        return
    if array.ndim != len(shape) or any(
        expected is not None and actual != expected
        for actual, expected in zip(array.shape, shape)
    ):
        pretty = tuple("N" if item is None else item for item in shape)
        raise ValueError(f"{path}: expected shape {pretty}, got {array.shape}")

def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _plain(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(child) for child in value]
    return value

def _parse_quantity(
    raw: Any,
    metadata: Mapping[str, Any],
    path: str,
    report: ProvenanceReport,
    require_source: bool,
) -> Any:
    dimension = metadata["dimension"]
    convention = "tensor"
    note = reference = ""
    if isinstance(raw, Mapping):
        extra = set(raw) - _QUANTITY_KEYS
        if extra:
            raise ValueError(f"{path}: unexpected keys {sorted(extra)} in a quantity")
        if "value" not in raw:
            raise ValueError(f"{path}: a quantity needs a 'value'")
        value = raw["value"]
        unit = raw.get("unit")
        source = raw.get("source")
        note = str(raw.get("note", ""))
        reference = str(raw.get("reference", ""))
        convention = str(raw.get("convention", "tensor"))
    else:
        if require_source:
            raise ValueError(
                f"{path}: hardware parameters must be written as "
                "{value: ..., unit: ..., source: ...}"
            )
        value, unit, source = raw, None, None
    if unit is None:
        if dimension == "dimensionless":
            unit = "1"
        elif dimension == "count":
            unit = "count"
        else:
            raise ValueError(f"{path}: a {dimension} quantity must state its unit")
    if source is None:
        if require_source:
            raise ValueError(
                f"{path}: hardware parameters must declare a source, one of {SOURCES}"
            )
        source = "model_default"
    if source not in SOURCES:
        raise ValueError(f"{path}: source {source!r} must be one of {SOURCES}")
    if source == "derived":
        raise ValueError(f"{path}: 'derived' is assigned by the loader, not written in files")

    if dimension == "orientation":
        parsed = parse_orientation(value, unit, path)
    elif dimension == "inertia":
        parsed = parse_inertia(value, unit, convention, path)
    else:
        parsed = convert(value, unit, dimension, path)
    _check_shape(parsed, metadata["shape"], path)
    report.add(ProvenanceRecord(path, str(source), str(unit), _plain(value), note, reference))
    return parsed

def build_config(
    config_type: type,
    data: Any,
    *,
    path: str,
    report: ProvenanceReport,
    require_source: bool,
) -> Any:
    """Instantiate ``config_type`` from a parsed YAML mapping."""
    if data is None:
        data = {}
    if not isinstance(data, Mapping):
        raise ValueError(f"{path or '<root>'}: expected a mapping")
    descriptors = {
        descriptor.name: descriptor
        for descriptor in fields(config_type)
        if descriptor.init and descriptor.metadata.get("kind") != "internal"
    }
    unknown = set(data) - set(descriptors) - _DOCUMENTATION_KEYS
    if unknown:
        raise ValueError(
            f"{path or '<root>'}: unknown parameters {sorted(unknown)}; "
            f"expected some of {sorted(descriptors)}"
        )

    arguments: dict[str, Any] = {}
    for name, descriptor in descriptors.items():
        metadata = descriptor.metadata
        kind = metadata.get("kind", "plain")
        child = f"{path}.{name}" if path else name
        if name not in data:
            if descriptor.default is not MISSING or descriptor.default_factory is not MISSING:
                continue
            raise ValueError(f"missing required parameter '{child}'")
        raw = data[name]
        if kind == "quantity":
            arguments[name] = _parse_quantity(raw, metadata, child, report, require_source)
        elif kind == "nested":
            arguments[name] = build_config(
                metadata["type"], raw, path=child, report=report, require_source=require_source
            )
        elif kind == "sequence":
            if not isinstance(raw, (list, tuple)):
                raise ValueError(f"{child}: expected a list")
            length = metadata.get("length")
            if length is not None and len(raw) != length:
                raise ValueError(f"{child}: expected exactly {length} entries, got {len(raw)}")
            arguments[name] = tuple(
                build_config(
                    metadata["type"],
                    item,
                    path=f"{child}[{index}]",
                    report=report,
                    require_source=require_source,
                )
                for index, item in enumerate(raw)
            )
        elif kind == "flag":
            if not isinstance(raw, bool):
                raise ValueError(f"{child}: expected true or false")
            arguments[name] = raw
        elif kind == "integer":
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise ValueError(f"{child}: expected an integer")
            minimum = metadata.get("minimum")
            if minimum is not None and raw < minimum:
                raise ValueError(f"{child}: must be at least {minimum}")
            arguments[name] = int(raw)
        elif kind == "text":
            value = str(raw)
            choices = metadata.get("choices") or ()
            if choices and value not in choices:
                raise ValueError(f"{child}: {value!r} must be one of {list(choices)}")
            arguments[name] = value
        else:
            arguments[name] = raw
    return config_type(**arguments)

def radians_per_second_from_rpm(value: float) -> float:
    return float(value) * 2.0 * math.pi / 60.0
