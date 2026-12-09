'Reproducible, config-driven, feasibility-preserving domain randomization.'

from __future__ import annotations

import copy
from dataclasses import dataclass, fields, is_dataclass, replace
import fnmatch
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, MutableMapping

import numpy as np
from numpy.typing import NDArray

import yaml

FloatArray = NDArray[np.float64]

GROUPS = ("exact_nominal", "id", "boundary")
RULE_KINDS = ("none", "scale", "offset", "absolute")
PROFILE_DIRECTORY = Path(__file__).resolve().parent.parent / "configs" / "randomization"

__all__ = [
    "GROUPS",
    "DomainRandomizer",
    "RandomizationProfile",
    "RandomizationSample",
    "ParameterRule",
    "flatten_numeric",
    "load_profile",
    "deterministic_mixture_group",
]

@dataclass(frozen=True)
class ParameterRule:
    """One randomization rule applied to every matching parameter path."""

    kind: str
    patterns: tuple[str, ...]
    id_range: tuple[float, float] | None = None
    boundary_range: tuple[float, float] | None = None
    per_element: bool = False
    element_spread: float = 0.0
    log: bool = False

    def matches(self, path: str) -> bool:
        lower = path.lower()
        return any(fnmatch.fnmatch(lower, pattern.lower()) for pattern in self.patterns)

    def interval(self, group: str) -> tuple[float, float] | None:
        return self.id_range if group == "id" else self.boundary_range

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], scale: float = 1.0) -> "ParameterRule":
        kind = str(value.get("kind", "scale"))
        if kind not in RULE_KINDS:
            raise ValueError(f"unknown rule kind {kind!r}; choose from {RULE_KINDS}")
        patterns = tuple(str(item) for item in value["patterns"])
        if not patterns:
            raise ValueError("a rule must list at least one pattern")

        def interval(name: str) -> tuple[float, float] | None:
            raw = value.get(name)
            if raw is None:
                return None
            low, high = (float(item) for item in raw)
            if high < low:
                raise ValueError(f"{name} interval {raw} is inverted")
            return _shrink(kind, (low, high), scale)

        return cls(
            kind=kind,
            patterns=patterns,
            id_range=interval("id"),
            boundary_range=interval("boundary"),
            per_element=bool(value.get("per_element", False)),
            element_spread=float(value.get("element_spread", 0.0)) * scale,
            log=bool(value.get("log", False)),
        )

def _shrink(kind: str, interval: tuple[float, float], scale: float) -> tuple[float, float]:
    'Contract an interval towards its neutral point by ``scale``.'
    if scale == 1.0:
        return interval
    low, high = interval
    centre = {"scale": 1.0, "offset": 0.0}.get(kind, 0.5 * (low + high))
    return (centre + (low - centre) * scale, centre + (high - centre) * scale)

@dataclass(frozen=True)
class Coupling:
    """A parameter whose value is implied by others before its own residual."""

    target: str
    scales_with_mass: str | None = None
    scales_with_length_squared: str | None = None

@dataclass(frozen=True)
class Feasibility:
    """Rejection-sampling guards for a randomized domain."""

    minimum_loaded_thrust_to_weight: float = 2.0
    maximum_hover_throttle: float = 0.75
    joint_gravity_torque_margin: float = 1.25
    maximum_mass_matrix_condition: float = 1.0e6
    maximum_attempts: int = 64

    def __post_init__(self) -> None:

        for descriptor in fields(self):
            caster = int if descriptor.name == "maximum_attempts" else float
            object.__setattr__(self, descriptor.name, caster(getattr(self, descriptor.name)))

@dataclass(frozen=True)
class RandomizationProfile:
    """A complete, serializable randomization specification."""

    name: str
    mixture: Mapping[str, float]
    rules: tuple[ParameterRule, ...]
    couplings: tuple[Coupling, ...]
    feasibility: Feasibility

    boundary_edge_probability: float = 0.25
    source: str = ""

    def rule_for(self, path: str) -> ParameterRule | None:
        return next((rule for rule in self.rules if rule.matches(path)), None)

    def serializable(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source": self.source,
            "mixture": dict(self.mixture),
            "rules": [
                {
                    "kind": rule.kind,
                    "patterns": list(rule.patterns),
                    "id": list(rule.id_range) if rule.id_range else None,
                    "boundary": list(rule.boundary_range) if rule.boundary_range else None,
                    "per_element": rule.per_element,
                    "element_spread": rule.element_spread,
                    "log": rule.log,
                }
                for rule in self.rules
            ],
            "couplings": [
                {
                    "target": coupling.target,
                    "scales_with_mass": coupling.scales_with_mass,
                    "scales_with_length_squared": coupling.scales_with_length_squared,
                }
                for coupling in self.couplings
            ],
            "boundary_edge_probability": self.boundary_edge_probability,
            "feasibility": {
                field.name: getattr(self.feasibility, field.name)
                for field in fields(Feasibility)
            },
        }

def _validate_mixture(mixture: Mapping[str, float]) -> dict[str, float]:
    resolved = {key: float(mixture.get(key, 0.0)) for key in GROUPS}
    if set(mixture) - set(GROUPS):
        raise ValueError(f"mixture keys must be a subset of {list(GROUPS)}")
    values = np.asarray([resolved[key] for key in GROUPS])
    if np.any(values < 0.0) or not np.isclose(values.sum(), 1.0):
        raise ValueError("mixture probabilities must be non-negative and sum to one")
    return resolved

def load_profile(name_or_path: str | Path, *, _seen: frozenset[str] = frozenset()) -> RandomizationProfile:
    """Load a randomization profile by name or path, resolving ``extends``."""
    path = Path(name_or_path)
    if not path.suffix:
        path = PROFILE_DIRECTORY / f"{path.name}.yaml"
    if not path.is_file():
        available = sorted(item.stem for item in PROFILE_DIRECTORY.glob("*.yaml"))
        raise FileNotFoundError(
            f"randomization profile {name_or_path!r} not found; available: {available}"
        )
    resolved = str(path.resolve())
    if resolved in _seen:
        raise ValueError(f"randomization profile {name_or_path!r} extends itself")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, Mapping):
        raise ValueError("randomization profile root must be a mapping")

    scale = float(data.get("range_scale", 1.0))
    if not 0.0 < scale <= 1.0:
        raise ValueError("range_scale must lie in (0, 1]")

    parent = data.get("extends")
    if parent is not None:
        base = load_profile(parent, _seen=_seen | {resolved})
        rules = tuple(
            ParameterRule(
                kind=rule.kind,
                patterns=rule.patterns,
                id_range=_shrink(rule.kind, rule.id_range, scale) if rule.id_range else None,
                boundary_range=(
                    _shrink(rule.kind, rule.boundary_range, scale)
                    if rule.boundary_range
                    else None
                ),
                per_element=rule.per_element,
                element_spread=rule.element_spread * scale,
                log=rule.log,
            )
            for rule in base.rules
        )
        couplings = base.couplings
        feasibility = base.feasibility
    else:
        rules = tuple(
            ParameterRule.from_mapping(item, scale) for item in data.get("rules", [])
        )
        couplings = tuple(
            Coupling(
                target=str(item["target"]),
                scales_with_mass=item.get("scales_with_mass"),
                scales_with_length_squared=item.get("scales_with_length_squared"),
            )
            for item in data.get("couplings", [])
        )
        feasibility = Feasibility(**dict(data.get("feasibility", {})))
    edge_probability = float(
        data.get(
            "boundary_edge_probability",
            base.boundary_edge_probability if parent is not None else 0.25,
        )
    )
    if not 0.0 <= edge_probability <= 1.0:
        raise ValueError("boundary_edge_probability must lie in [0, 1]")

    if "rules" in data and parent is not None:
        rules = rules + tuple(
            ParameterRule.from_mapping(item, scale) for item in data["rules"]
        )
    if "feasibility" in data and parent is not None:
        feasibility = replace(feasibility, **dict(data["feasibility"]))

    return RandomizationProfile(
        name=str(data.get("name", path.stem)),
        mixture=_validate_mixture(data.get("mixture", {"id": 1.0})),
        rules=rules,
        couplings=couplings,
        feasibility=feasibility,
        boundary_edge_probability=edge_probability,
        source=str(path),
    )

@dataclass(frozen=True)
class RandomizationSample:
    """One immutable domain sample and its provenance."""

    parameters: Any
    group: str
    group_id: str
    mode: str
    seed: int
    parameter_names: tuple[str, ...]
    parameter_values: FloatArray
    factors: Mapping[str, float]

    def metadata(self) -> dict[str, Any]:
        return {
            "domain_mode": self.mode,
            "domain_group": self.group,
            "domain_group_id": self.group_id,
            "seed_domain": int(self.seed),
            "randomization_factors": {key: float(value) for key, value in self.factors.items()},
        }

def _is_numeric_scalar(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )

def flatten_numeric(value: Any, prefix: str = "") -> tuple[tuple[str, ...], FloatArray]:
    """Flatten dataclasses/mappings/sequences into stable named scalar values."""
    items: list[tuple[str, float]] = []

    def visit(node: Any, path: str) -> None:
        if _is_numeric_scalar(node):
            items.append((path or "value", float(node)))
            return
        if isinstance(node, np.ndarray):
            if not np.issubdtype(node.dtype, np.number):
                return
            for index in np.ndindex(node.shape):
                suffix = "".join(f"[{part}]" for part in index)
                items.append((f"{path}{suffix}", float(node[index])))
            return
        if is_dataclass(node):
            for descriptor in fields(node):
                if descriptor.metadata.get("kind") == "internal":
                    continue
                child = f"{path}.{descriptor.name}" if path else descriptor.name
                visit(getattr(node, descriptor.name), child)
            return
        if isinstance(node, Mapping):
            for key in sorted(node, key=lambda item: str(item)):
                child = f"{path}.{key}" if path else str(key)
                visit(node[key], child)
            return
        if isinstance(node, (list, tuple)):
            for index, child in enumerate(node):
                visit(child, f"{path}[{index}]")

    visit(value, prefix)
    items.sort(key=lambda pair: pair[0])
    return (
        tuple(name for name, _ in items),
        np.asarray([number for _, number in items], dtype=np.float64),
    )

def _draw(
    rng: np.random.Generator,
    interval: tuple[float, float],
    *,
    boundary: bool,
    log: bool,
) -> float:
    low, high = interval
    if high <= low:
        return float(low)
    if boundary:

        width = high - low
        edge = max(0.08 * width, np.finfo(np.float64).eps)
        if rng.random() < 0.5:
            return float(rng.uniform(low, min(low + edge, high)))
        return float(rng.uniform(max(high - edge, low), high))
    if log and low > 0.0:

        return float(np.exp(rng.uniform(np.log(low), np.log(high))))
    return float(rng.uniform(low, high))

def _apply_rule(
    rule: ParameterRule,
    value: Any,
    path: str,
    rng: np.random.Generator,
    group: str,
    factors: MutableMapping[str, float],
    *,
    edge_probability: float = 0.25,
) -> Any:
    interval = rule.interval(group)
    if rule.kind == "none" or interval is None:
        return copy.deepcopy(value)

    boundary = group == "boundary" and rng.random() < edge_probability
    if group == "boundary" and not boundary and rule.id_range is not None:
        interval = rule.id_range
    log = rule.log or rule.kind == "scale"

    is_array = isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number)
    size = int(np.asarray(value).size) if is_array else 1

    if rule.per_element and is_array:
        draws = np.asarray(
            [_draw(rng, interval, boundary=boundary, log=log) for _ in range(size)]
        ).reshape(np.asarray(value).shape)
    else:
        shared = _draw(rng, interval, boundary=boundary, log=log)
        draws = np.full(np.asarray(value).shape, shared) if is_array else shared
        if rule.element_spread > 0.0 and is_array:

            jitter = rng.uniform(1.0 - rule.element_spread, 1.0 + rule.element_spread, size)
            draws = draws * (jitter / float(np.mean(jitter))).reshape(draws.shape)

    for index, draw in np.ndenumerate(np.asarray(draws)):
        suffix = "".join(f"[{part}]" for part in index)
        factors[f"{path}{suffix}::{rule.kind}"] = float(draw)

    if rule.kind == "scale":
        result = np.asarray(value, dtype=np.float64) * draws
    elif rule.kind == "offset":
        result = np.asarray(value, dtype=np.float64) + draws
    else:  # absolute
        result = np.asarray(draws, dtype=np.float64)
    return result if is_array else float(result)

def _transform(
    value: Any,
    path: str,
    rng: np.random.Generator,
    group: str,
    profile: RandomizationProfile,
    factors: MutableMapping[str, float],
) -> Any:
    """Recursively clone and perturb selected numeric leaves."""
    if is_dataclass(value):
        updates = {
            descriptor.name: _transform(
                getattr(value, descriptor.name),
                f"{path}.{descriptor.name}" if path else descriptor.name,
                rng,
                group,
                profile,
                factors,
            )
            for descriptor in fields(value)
        }
        try:
            return replace(value, **updates)
        except (TypeError, ValueError):
            return type(value)(**updates)
    if isinstance(value, Mapping):
        return {
            key: _transform(child, f"{path}.{key}" if path else str(key), rng, group, profile, factors)
            for key, child in value.items()
        }
    if isinstance(value, (list, tuple)):
        built = [
            _transform(child, f"{path}[{index}]", rng, group, profile, factors)
            for index, child in enumerate(value)
        ]
        return type(value)(built) if isinstance(value, tuple) else built

    if group == "exact_nominal":
        return copy.deepcopy(value)
    if not (_is_numeric_scalar(value) or isinstance(value, np.ndarray)):
        return copy.deepcopy(value)
    if isinstance(value, np.ndarray) and not np.issubdtype(value.dtype, np.number):
        return copy.deepcopy(value)
    rule = profile.rule_for(path)
    if rule is None:
        return copy.deepcopy(value)
    return _apply_rule(
        rule,
        value,
        path,
        rng,
        group,
        factors,
        edge_probability=profile.boundary_edge_probability,
    )

def _segments(path: str) -> list[tuple[str, int | None]]:
    """Split ``arm.links[0].mass`` into ``[("arm", None), ("links", 0), ("mass", None)]``."""
    result = []
    for part in path.split("."):
        if part.endswith("]") and "[" in part:
            name, index = part[:-1].split("[", 1)
            result.append((name, int(index)))
        else:
            result.append((part, None))
    return result

def _lookup(root: Any, path: str) -> Any:
    node = root
    for name, index in _segments(path):
        node = getattr(node, name)
        if index is not None:
            node = node[index]
    return node

def _has_path(root: Any, path: str) -> bool:
    node = root
    for name, index in _segments(path):
        if not hasattr(node, name):
            return False
        node = getattr(node, name)
        if index is not None:
            if not isinstance(node, (list, tuple)) or index >= len(node):
                return False
            node = node[index]
    return True

def _assign(root: Any, path: str, value: Any) -> None:
    segments = _segments(path)
    node = root
    for name, index in segments[:-1]:
        node = getattr(node, name)
        if index is not None:
            node = node[index]
    name, index = segments[-1]
    if index is not None:
        raise ValueError(f"cannot assign into a tuple element at {path}")
    setattr(node, name, value)

def _apply_couplings(
    sampled: Any,
    nominal: Any,
    profile: RandomizationProfile,
    factors: MutableMapping[str, float],
) -> None:
    """Re-derive parameters that are physically implied by others."""
    for coupling in profile.couplings:
        paths = [
            path
            for path in (
                coupling.target,
                coupling.scales_with_mass,
                coupling.scales_with_length_squared,
            )
            if path
        ]
        if not all(_has_path(sampled, path) for path in paths):

            continue
        scale = 1.0
        if coupling.scales_with_mass:
            nominal_mass = float(_lookup(nominal, coupling.scales_with_mass))
            if nominal_mass > 0.0:
                scale *= float(_lookup(sampled, coupling.scales_with_mass)) / nominal_mass
        if coupling.scales_with_length_squared:
            nominal_length = float(_lookup(nominal, coupling.scales_with_length_squared))
            if nominal_length > 0.0:
                ratio = float(_lookup(sampled, coupling.scales_with_length_squared)) / nominal_length
                scale *= ratio * ratio
        if scale == 1.0:
            continue
        current = _lookup(sampled, coupling.target)
        _assign(sampled, coupling.target, np.asarray(current, dtype=np.float64) * scale)
        factors[f"{coupling.target}::coupled"] = float(scale)

def _check_feasible(parameters: Any, guards: Feasibility) -> None:
    'Reject domains that cannot be flown before spending a run on them.'
    required = ("airframe", "propulsion", "arm", "payload", "simulation", "thrust_to_weight")
    if not all(hasattr(parameters, name) for name in required):
        return
    from phy_simulator.models import CoupledDynamics
    from phy_simulator.state import AerialManipulatorState

    gravity = float(parameters.simulation.gravity)
    dynamics = CoupledDynamics(parameters)
    if gravity > 0.0:
        ratio = parameters.thrust_to_weight(loaded=True)
        if ratio < guards.minimum_loaded_thrust_to_weight:
            raise ValueError(f"loaded thrust-to-weight {ratio:.3f} is too low")
        _, throttle, _ = dynamics.propulsion.hover_state(parameters.loaded_mass)
        if float(np.max(throttle)) >= guards.maximum_hover_throttle:
            raise ValueError(f"hover throttle {float(np.max(throttle)):.3f} leaves no control authority")

    if parameters.payload.enabled and parameters.arm.enabled:
        required_hold = 1.1 * float(parameters.payload.mass) * gravity
        if parameters.gripper.maximum_holding_force < required_hold:
            raise ValueError("gripper cannot support the nominal payload weight with a 10% margin")
        if parameters.payload.dimensions[1] > parameters.gripper.maximum_opening:
            raise ValueError("payload does not fit inside the gripper")
    arm = parameters.arm
    if not arm.enabled:
        return
    lower, upper = arm.lower_limits, arm.upper_limits
    payload = bool(parameters.payload.enabled)
    worst_gravity = np.zeros(2)
    for first in np.linspace(0.0, 1.0, 5):
        for second in np.linspace(0.0, 1.0, 5):
            state = AerialManipulatorState(
                joint_position=lower + np.asarray([first, second]) * (upper - lower),
                payload_present=False, payload_attached=False,
            )
            mass_matrix, generalized_gravity = dynamics.control_terms(state)
            worst_gravity = np.maximum(worst_gravity, np.abs(generalized_gravity[6:8]))
            condition = float(np.linalg.cond(mass_matrix))
            if not np.isfinite(condition) or condition >= guards.maximum_mass_matrix_condition:
                raise ValueError(f"mass matrix condition {condition:.3e} is invalid")
    if payload:
        state = AerialManipulatorState(joint_position=arm.home_position, payload_present=True, payload_attached=True)
        _, loaded_gravity = dynamics.control_terms(state)
        worst_gravity = np.maximum(worst_gravity, np.abs(loaded_gravity[6:8]))
    available = np.asarray([joint.servo.maximum_torque for joint in arm.joints])
    if gravity > 0.0 and np.any(available <= guards.joint_gravity_torque_margin * worst_gravity):
        raise ValueError(
            f"servo torque {available} lacks margin over unloaded workspace / loaded home gravity torque {worst_gravity}"
        )

class DomainRandomizer:
    """Sample exact-nominal, in-distribution, and boundary domains."""

    MODES = ("nominal", "paper_broad", "id_narrow")

    def __init__(
        self,
        *,
        mode: str = "paper_broad",
        mixture: Mapping[str, float] | None = None,
        profile: RandomizationProfile | None = None,
    ) -> None:
        self.profile = profile if profile is not None else load_profile(mode)
        self.mode = self.profile.name if profile is not None else mode
        self.mixture = _validate_mixture(
            mixture if mixture is not None else self.profile.mixture
        )

    def sample(
        self,
        nominal_parameters: Any,
        seed: int,
        *,
        group: str | None = None,
    ) -> RandomizationSample:
        """Clone and randomize ``nominal_parameters`` deterministically."""
        rng = np.random.default_rng(int(seed))
        if group is not None:
            if group not in GROUPS:
                raise ValueError(f"group must be one of {list(GROUPS)}")
            selected = group
        elif self.mixture["exact_nominal"] >= 1.0:
            selected = "exact_nominal"
        else:
            probabilities = np.asarray([self.mixture[label] for label in GROUPS])
            selected = str(rng.choice(GROUPS, p=probabilities))

        guards = self.profile.feasibility
        factors: dict[str, float] = {}
        sampled: Any = None
        last_error: ValueError | None = None
        for _ in range(max(1, guards.maximum_attempts)):
            factors = {}
            sampled = _transform(nominal_parameters, "", rng, selected, self.profile, factors)
            if selected != "exact_nominal":
                _apply_couplings(sampled, nominal_parameters, self.profile, factors)
            try:
                names, values = flatten_numeric(sampled)
                if not np.all(np.isfinite(values)):
                    bad = names[int(np.flatnonzero(~np.isfinite(values))[0])]
                    raise ValueError(f"randomization produced non-finite parameter {bad}")
                sampled.validate()
                _check_feasible(sampled, guards)
            except ValueError as error:
                if selected == "exact_nominal":
                    raise ValueError(f"nominal domain is infeasible: {error}") from error
                last_error = error
                continue
            break
        else:
            raise ValueError(
                f"could not sample a feasible {selected} domain in "
                f"{guards.maximum_attempts} attempts"
            ) from last_error
        assert sampled is not None

        names, values = flatten_numeric(sampled)
        identity = {
            "profile": self.profile.name,
            "group": selected,
            "parameters": {name: float(value) for name, value in zip(names, values)},
        }
        digest = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        return RandomizationSample(
            parameters=sampled,
            group=selected,
            group_id=f"domgrp-{digest}",
            mode=self.mode,
            seed=int(seed),
            parameter_names=names,
            parameter_values=values,
            factors=factors,
        )

def deterministic_mixture_group(index: int, cycle: int = 20) -> str:
    """Low-variance mixture assignment for batch planning.

    Avoids the accidental absence of nominal or boundary data in a small batch.
    """
    if cycle < 20:
        raise ValueError("cycle must be at least 20 to represent the default mixture")
    slot = int(index) % cycle
    nominal_count = max(1, round(0.10 * cycle))
    boundary_count = max(1, round(0.15 * cycle))
    if slot < nominal_count:
        return "exact_nominal"
    if slot >= cycle - boundary_count:
        return "boundary"
    return "id"
