'Trajectory export: one pickle-free NPZ per trajectory plus a JSONL manifest.'

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

SCHEMA_VERSION = "aerial-manipulator-trajectory-v8"
SUPPORTED_SCHEMAS = tuple(f"aerial-manipulator-trajectory-v{i}" for i in (4, 5, 6, 7, 8))

BRANCH_FIELDS = ("branch_start_row", "branch_kind", "branch_states", "branch_observations",
                 "branch_observation_time", "branch_actions_requested", "branch_actuator_outputs",
                 "branch_accelerations")

__all__ = ["SCHEMA_VERSION", "TrajectoryRecord", "append_manifest", "load_trajectory", "save_trajectory"]

def _names(values: Sequence[str]) -> NDArray[np.str_]:
    return np.asarray(tuple(values), dtype=np.str_)

def _finite(name: str, value: Any) -> None:
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values at {tuple(np.argwhere(~np.isfinite(array))[0])}")

@dataclass
class TrajectoryRecord:
    trajectory_id: str
    scenario: str
    time: FloatArray
    states: FloatArray
    observations: FloatArray
    observation_time: FloatArray
    controller_targets: FloatArray
    references: FloatArray
    controller_target_names: Sequence[str]
    reference_names: Sequence[str]
    event_labels: NDArray[np.int8]
    actions_requested: FloatArray
    actions_applied: FloatArray
    actions_requested_sequence: FloatArray
    actions_applied_sequence: FloatArray
    actuator_outputs: FloatArray
    accelerations: FloatArray
    payload_properties: FloatArray
    physical_parameters: FloatArray
    state_names: Sequence[str]
    observation_names: Sequence[str]
    event_label_names: Sequence[str]
    action_names: Sequence[str]
    action_units: Sequence[str]
    actuator_output_names: Sequence[str]
    acceleration_names: Sequence[str]
    payload_property_names: Sequence[str]
    physical_parameter_names: Sequence[str]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    actions_baseline_sequence: FloatArray | None = None
    action_perturbations_sequence: FloatArray | None = None
    motor_commands_requested_sequence: FloatArray | None = None
    motor_commands_applied_sequence: FloatArray | None = None
    controller_feedback_states: FloatArray | None = None
    controller_position_integrals: FloatArray | None = None
    branch_start_row: NDArray | None = None
    branch_kind: NDArray | None = None
    branch_states: FloatArray | None = None
    branch_observations: FloatArray | None = None
    branch_observation_time: FloatArray | None = None
    branch_actions_requested: FloatArray | None = None
    branch_actuator_outputs: FloatArray | None = None
    branch_accelerations: FloatArray | None = None

    def _validate_branches(self) -> None:
        present = [getattr(self, name) is not None for name in BRANCH_FIELDS]
        if not any(present):
            return
        if not all(present):
            raise ValueError("branch arrays must be stored together")
        start = np.asarray(self.branch_start_row)
        count = start.size
        transitions = self.time.size - 1
        if start.ndim != 1 or count == 0 or np.any(start < 0) or np.any(start > transitions):
            raise ValueError("branch start rows must index main rows")
        states, observations = np.asarray(self.branch_states), np.asarray(self.branch_observations)
        steps = states.shape[1] - 1 if states.ndim == 3 else -1
        expected = {"branch_kind": (count,), "branch_states": (count, steps + 1, len(tuple(self.state_names))),
                    "branch_observations": (count, steps + 1, len(tuple(self.observation_names))),
                    "branch_observation_time": (count, steps + 1),
                    "branch_actions_requested": (count, steps, len(tuple(self.action_names))),
                    "branch_actuator_outputs": (count, steps, len(tuple(self.actuator_output_names))),
                    "branch_accelerations": (count, steps, len(tuple(self.acceleration_names)))}
        for name, shape in expected.items():
            value = np.asarray(getattr(self, name))
            if steps < 1 or value.shape != shape:
                raise ValueError(f"{name} has shape {value.shape}; expected {shape}")
            _finite(name, value)

        main_states = np.asarray(self.states)[start]
        if not np.allclose(states[:, 0], main_states, rtol=1e-6, atol=1e-5):
            raise ValueError("branch row 0 must equal the main state it starts from")
        if not np.allclose(observations[:, 0], np.asarray(self.observations)[start], rtol=1e-6, atol=1e-5):
            raise ValueError("branch row 0 must equal the main observation it starts from")
        times = np.asarray(self.branch_observation_time)
        if np.any(np.diff(times, axis=1) < -1e-9) or not np.allclose(times[:, 0], np.asarray(self.observation_time)[start]):
            raise ValueError("branch observation timestamps must be monotone and start at the main row")

    def validate(self) -> None:
        self.time = np.asarray(self.time, dtype=np.float64)
        if self.time.ndim != 1 or self.time.size < 2 or not np.all(np.diff(self.time) > 0.0):
            raise ValueError("time must be a strictly increasing 1-D array with at least two samples")
        rows = self.time.size
        transitions = rows - 1
        tables = {
            "states": (self.states, rows, self.state_names),
            "observations": (self.observations, rows, self.observation_names),
            "event_labels": (self.event_labels, rows, self.event_label_names),
            "actions_requested": (self.actions_requested, transitions, self.action_names),
            "actions_applied": (self.actions_applied, transitions, self.action_names),
            "actuator_outputs": (self.actuator_outputs, transitions, self.actuator_output_names),
            "accelerations": (self.accelerations, transitions, self.acceleration_names),
        }
        for name, (value, expected_rows, names) in tables.items():
            array = np.asarray(value)
            if array.ndim != 2 or array.shape[0] != expected_rows or array.shape[1] != len(tuple(names)):
                raise ValueError(
                    f"{name} has shape {array.shape}; expected ({expected_rows}, {len(tuple(names))})"
                )
        for name in ("actions_requested_sequence", "actions_applied_sequence"):
            array = np.asarray(getattr(self, name))
            if array.ndim != 3 or array.shape[0] != transitions or array.shape[2] != len(tuple(self.action_names)):
                raise ValueError(f"{name} has shape {array.shape}; expected ({transitions}, K, 7)")
        for name, names in (("controller_targets", self.controller_target_names), ("references", self.reference_names)):
            array = np.asarray(getattr(self, name))
            if array.shape != (transitions, self.actions_requested_sequence.shape[1], len(names)):
                raise ValueError(f"{name} has inconsistent control-clock shape {array.shape}")
        for kind in ("requested", "applied"):
            sequence = np.asarray(getattr(self, f"actions_{kind}_sequence"))
            if sequence.shape[1] < 1 or not np.allclose(sequence.mean(axis=1), getattr(self, f"actions_{kind}"), atol=1e-12):
                raise ValueError(f"actions_{kind} must equal the full sequence mean")
        if self.actions_baseline_sequence is not None or self.action_perturbations_sequence is not None:
            for name in ("actions_baseline_sequence", "action_perturbations_sequence"):
                value = getattr(self,name)
                if np.asarray(value).shape != np.asarray(self.actions_requested_sequence).shape:
                    raise ValueError(f"{name} must have the requested-command sequence shape")
                _finite(name,value)
            if not np.allclose(self.actions_baseline_sequence+self.action_perturbations_sequence,
                               self.actions_requested_sequence, atol=1e-12, rtol=0):
                raise ValueError("requested commands must equal baseline plus recorded perturbations")
        stamps = np.asarray(self.observation_time)
        if stamps.shape != self.time.shape or np.any(stamps > self.time + 1e-9) or np.any(np.diff(stamps) < -1e-9):
            raise ValueError("observation timestamps must be monotone and no later than delivery time")
        if len(tuple(self.action_units)) != len(tuple(self.action_names)):
            raise ValueError("action_units must have one entry per action")
        if self.metadata.get("action_interface") == "body_rate_thrust":
            from .flight_stack import RATE_ACTION_NAMES
            from .sensor_streams import FLIGHT_OBSERVATION_NAMES, SENSOR_AGE_NAMES
            if tuple(self.action_names) != RATE_ACTION_NAMES or tuple(self.observation_names) != FLIGHT_OBSERVATION_NAMES:
                raise ValueError("rate/thrust archive has incompatible channel names")
            for name in ("motor_commands_requested_sequence", "motor_commands_applied_sequence"):
                value = np.asarray(getattr(self, name))
                if value.shape != np.asarray(self.actions_applied_sequence).shape:
                    raise ValueError(f"{name} must contain each physics-step actuator command")
                _finite(name, value)
                if np.any(value[..., :4] < 0) or np.any(value[..., :4] > 1):
                    raise ValueError("motor commands must be in [0,1]")
            for name, width in (("controller_feedback_states", 10), ("controller_position_integrals", 3)):
                value = np.asarray(getattr(self, name))
                if value.shape != (transitions, self.actions_requested_sequence.shape[1], width):
                    raise ValueError(f"{name} has incorrect control-clock shape")
                _finite(name, value)
            ages = np.asarray(self.observations)[:, -len(SENSOR_AGE_NAMES):]
            if np.any(ages < -1e-9) or np.any(ages > self.time[:, None] + 1e-9):
                raise ValueError("sensor ages must represent causal acquisitions")
            sample_times = self.time[:, None] - ages
            if np.any(np.diff(sample_times, axis=0) < -1e-9):
                raise ValueError("sensor acquisition timestamps must be monotone")
            if not np.allclose(sample_times.min(axis=1), self.observation_time, atol=1e-9, rtol=0):
                raise ValueError("observation_time must be the oldest delivered sensor acquisition")
        if np.asarray(self.payload_properties).size != len(tuple(self.payload_property_names)):
            raise ValueError("payload_properties does not match its names")
        if np.asarray(self.physical_parameters).size != len(tuple(self.physical_parameter_names)):
            raise ValueError("physical_parameters does not match its names")
        labels = np.asarray(self.event_labels)
        if not np.all(np.isin(labels, (0, 1))):
            raise ValueError("event_labels must be binary")
        for name in ("observation_time", "controller_targets", "references", "event_labels", "time", "states", "observations", "actions_requested", "actions_applied",
                     "actions_requested_sequence", "actions_applied_sequence", "actuator_outputs",
                     "accelerations", "payload_properties", "physical_parameters"):
            _finite(name, getattr(self, name))
        self._validate_branches()

    def as_npz(self) -> dict[str, np.ndarray]:
        self.validate()
        if self.actions_baseline_sequence is None or self.action_perturbations_sequence is None:
            raise ValueError("export requires baseline commands and perturbations")
        arrays: dict[str, np.ndarray] = {
            "actions_baseline_sequence": np.asarray(self.actions_baseline_sequence,dtype=np.float64),
            "action_perturbations_sequence": np.asarray(self.action_perturbations_sequence,dtype=np.float64),
            "schema_version": np.asarray(SCHEMA_VERSION),
            "trajectory_id": np.asarray(self.trajectory_id),
            "scenario": np.asarray(self.scenario),
            "metadata_json": np.asarray(json.dumps(dict(self.metadata), sort_keys=True, separators=(",", ":"), allow_nan=False)),
            "observation_time": np.asarray(self.observation_time, dtype=np.float64),
            "controller_targets": np.asarray(self.controller_targets, dtype=np.float64),
            "references": np.asarray(self.references, dtype=np.float64),
            "controller_target_names": _names(self.controller_target_names),
            "reference_names": _names(self.reference_names),
            "time": np.asarray(self.time, dtype=np.float64),
            "states": np.asarray(self.states, dtype=np.float64),
            "observations": np.asarray(self.observations, dtype=np.float64),
            "event_labels": np.asarray(self.event_labels, dtype=np.int8),
            "actions_requested": np.asarray(self.actions_requested, dtype=np.float64),
            "actions_applied": np.asarray(self.actions_applied, dtype=np.float64),
            "actions_requested_sequence": np.asarray(self.actions_requested_sequence, dtype=np.float64),
            "actions_applied_sequence": np.asarray(self.actions_applied_sequence, dtype=np.float64),
            "actuator_outputs": np.asarray(self.actuator_outputs, dtype=np.float64),
            "accelerations": np.asarray(self.accelerations, dtype=np.float64),
            "payload_properties": np.asarray(self.payload_properties, dtype=np.float64),
            "physical_parameters": np.asarray(self.physical_parameters, dtype=np.float64),
            "state_names": _names(self.state_names),
            "observation_names": _names(self.observation_names),
            "event_label_names": _names(self.event_label_names),
            "action_names": _names(self.action_names),
            "action_units": _names(self.action_units),
            "actuator_output_names": _names(self.actuator_output_names),
            "acceleration_names": _names(self.acceleration_names),
            "payload_property_names": _names(self.payload_property_names),
            "physical_parameter_names": _names(self.physical_parameter_names),
        }
        for key in ("domain_group", "domain_group_id", "reference_group_id", "reference_id"):
            if key in self.metadata:
                arrays[key] = np.asarray(str(self.metadata[key]))
        for name in ("motor_commands_requested_sequence", "motor_commands_applied_sequence",
                     "controller_feedback_states", "controller_position_integrals"):
            if getattr(self, name) is not None:
                arrays[name] = np.asarray(getattr(self, name), dtype=np.float64)
        if self.motor_commands_requested_sequence is not None:
            from phy_simulator.state import ACTION_NAMES
            arrays["motor_command_names"] = _names(ACTION_NAMES)
        if self.branch_start_row is not None:

            for name in BRANCH_FIELDS:
                value = np.asarray(getattr(self, name))
                arrays[name] = value if value.dtype.kind in "iu" or name == "branch_observation_time" \
                    else value.astype(np.float32)
        return arrays

def save_trajectory(record: TrajectoryRecord, output_dir: Path | str) -> tuple[Path, dict[str, Any]]:
    """Atomically write one trajectory; never overwrites an existing file."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{record.trajectory_id}.npz"
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing trajectory: {target}")
    arrays = record.as_npz()
    with tempfile.NamedTemporaryFile(mode="w+b", suffix=".npz", prefix=f".{record.trajectory_id}-",
                                     dir=directory, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.link(temporary, target)  # atomic creation; fails if another writer already created it
    finally:
        temporary.unlink(missing_ok=True)
    entry: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "trajectory_id": record.trajectory_id,
        "scenario": record.scenario,
        "path": target.name,
        "num_transitions": int(record.time.size - 1),
        "duration_s": float(record.time[-1] - record.time[0]),
    }
    entry.update({key: value for key, value in record.metadata.items() if not isinstance(value, (list, dict))})
    return target, entry

def append_manifest(entry: Mapping[str, Any], manifest_path: Path | str) -> None:
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(entry), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())

def load_trajectory(path: Path | str) -> dict[str, np.ndarray]:
    """Load one trajectory without enabling pickle deserialization."""
    with np.load(Path(path), allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    version = str(data.get("schema_version", ""))
    if version not in SUPPORTED_SCHEMAS:
        raise ValueError(f"unsupported schema {version!r}; expected {SCHEMA_VERSION!r}")
    from dataclasses import fields
    optional = {"motor_commands_requested_sequence", "motor_commands_applied_sequence",
                "controller_feedback_states", "controller_position_integrals", *BRANCH_FIELDS} - data.keys()
    if version == SUPPORTED_SCHEMAS[0]:
        optional |= {"actions_baseline_sequence", "action_perturbations_sequence"}
    arguments = {field.name: data[field.name] for field in fields(TrajectoryRecord)
                 if field.name != "metadata" and field.name not in optional}
    arguments["trajectory_id"] = str(data["trajectory_id"])
    arguments["scenario"] = str(data["scenario"])
    arguments["metadata"] = json.loads(str(data["metadata_json"]))
    TrajectoryRecord(**arguments).validate()
    return data
