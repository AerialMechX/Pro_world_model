"""Trajectory loading, held-out splits, normalization, and training windows.

Time alignment: observation row ``p`` is at
``time[p]`` and action row ``p`` drives ``[time[p], time[p+1])``.  A window
anchored at observation ``t`` uses::

    observations  x[t-H+1 .. t+U]    (H + U rows)
    actions       a[t-H   .. t+U-1]  (H + U rows)

so sequence position ``i`` pairs observation ``x[p]`` with ``a[p-1]``, the
command that led to it.  The context encoder reads positions ``0..H-1`` (state
history ``X_t`` and action history ``a_{t-H..t-1}``), the predictor rolls
forward on ``a[t .. t+U-1]`` (positions ``H..H+U-1``), and the target for
horizon ``k`` encodes positions ``k..k+H-1``: the same 40-step window shifted
to end at ``t+k``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .utils import atomic_write_json, resolve_path

__all__ = ["DataBundle", "EpisodeStore", "Normalizer", "WindowBatcher", "EpochSampler", "assign_splits",
           "THRUST_CONSTANTS", "archive_observations", "canonical_attitude", "discover_episodes", "prepare_data",
           "probe_columns", "raw_columns", "select_observations", "window_anchors"]

# Simulator decisions, never encoder inputs .
PRIVILEGED_OBSERVATIONS = ("payload_attached", "gripper_contact", "payload_present")
# v5 archives called the perception validity flag `payload_present`.
LEGACY_OBSERVATION_RENAMES = {"payload_present": "payload_detected"}
DELTA_PREFIX = "delta_position_world_"
SPLITS = ("train", "val", "test")


# --------------------------------------------------------------- discovery
def discover_episodes(data_config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Manifest entries of every usable episode in the configured runs, in a fixed order."""
    if not data_config["runs"]:
        raise ValueError("data.runs is empty; point it at one or more datagen run directories")
    entries: list[dict[str, Any]] = []
    interfaces = set()
    for run in data_config["runs"]:
        root = resolve_path(run)
        run_config = json.loads((root / "run_config.json").read_text())
        interface = run_config.get("action_interface", "motor_throttle")
        interfaces.add(interface)
        expected = data_config.get("action_interface")
        if expected is not None and interface != expected:
            raise ValueError(f"{root}: expected {expected} commands, found {interface}; generate a matching dataset")
        if len(interfaces) > 1:
            raise ValueError("cannot mix motor-throttle and rate/thrust action interfaces in one world model")
        manifest = root / run_config.get("manifest_name", "manifest.jsonl")
        for line in manifest.read_text().splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            status = entry.get("episode_status", "success")
            if status in data_config["exclude_status"]:
                continue
            if not data_config["include_failed_tasks"] and not entry.get("task_success", True):
                continue
            key = f"{run_config['run_fingerprint'][:16]}/{entry['trajectory_id']}"
            entries.append({
                "run": str(root),
                "path": str(root / entry["path"]),
                "trajectory_id": entry["trajectory_id"],
                "run_fingerprint": run_config["run_fingerprint"],
                "schema_version": run_config["schema_version"],
                "action_interface": interface,
                "scenario": entry.get("scenario", "unknown"),
                # Nominal hardware is shared by construction: linking it would put every nominal episode into
                # one split. Reference groups still link.
                "domain_group_id": (key if entry.get("domain_group") == "exact_nominal"
                                    else entry.get("domain_group_id") or key),
                # datagen names a reference group by scenario and index only, so runs with different
                # seeds reuse the names for different references: the master seed makes the id unique.
                "reference_group_id": (f"{run_config.get('seed')}/{entry['reference_group_id']}"
                                       if entry.get("reference_group_id") else key),
                "task_success": bool(entry.get("task_success", True)),
                "episode_status": status,
                "transitions": int(entry["num_transitions"]),
                "branches": int(entry.get("num_branches", 0)),
                "branch_steps": int(entry.get("branch_steps", 0)),
            })
    entries.sort(key=lambda item: (item["run"], item["trajectory_id"]))
    limit = data_config.get("max_trajectories")
    if limit:
        entries = entries[: int(limit)]
    if not entries:
        raise ValueError("no usable episodes in data.runs after filtering")
    return entries


def select_observations(available: Sequence[str], include: Sequence[str] | None,
                        exclude: Sequence[str]) -> list[str]:
    names = [LEGACY_OBSERVATION_RENAMES.get(name, name) for name in available]
    if include is not None:   # an empty list is a model without a state branch
        requested = list(include)
    else:
        requested = [name for name in names if name not in exclude and name not in PRIVILEGED_OBSERVATIONS]
    privileged = sorted(set(requested) & set(PRIVILEGED_OBSERVATIONS))
    if privileged:
        raise ValueError(f"simulator-only channels cannot be encoder inputs: {privileged}")
    missing = [name for name in requested if name not in names]
    if missing:
        raise ValueError(f"observation channels not in the data: {missing}")
    return requested


QUATERNION = ("quaternion_w", "quaternion_x", "quaternion_y", "quaternion_z")
ATTITUDE = ("attitude_w", "attitude_x", "attitude_y", "attitude_z")
POSITION = ("position_world_x", "position_world_y", "position_world_z")
PAYLOAD_POSITION = ("payload_position_world_x", "payload_position_world_y", "payload_position_world_z")
VELOCITY = ("linear_velocity_world_x", "linear_velocity_world_y", "linear_velocity_world_z")
AXES = {"x": 0, "y": 1, "z": 2}
# Raw columns summed from `actuator_outputs` instead of read from `states`.
ACTUATOR_SUMS = {"collective_thrust": tuple(f"rotor_thrust_{rotor}" for rotor in range(4))}
# Per-rotor thrust constants k_i (N per (rad/s)^2) of the episode's hardware, T_i = k_i w_i^2 away from the
# ground, from `physical_parameters`; loaded with `collective_thrust` for a physics-based thrust estimate.
THRUST_CONSTANTS = tuple(f"rotor_thrust_constant_{rotor}" for rotor in range(4))


def canonical_attitude(observations: np.ndarray, names: Sequence[str]) -> np.ndarray:
    """Observation rows with the attitude quaternion on the ``w >= 0`` hemisphere.

    ``q`` and ``-q`` are the same attitude.  The simulator keeps the sign
    continuous within an episode, so after a turn past 180 deg it logs
    ``w < 0``; an encoder reading raw ``attitude_*`` channels would otherwise
    see two encodings of one attitude.  Rows are unchanged without all four
    channels.
    """
    if not all(name in names for name in ATTITUDE):
        return observations
    columns = [list(names).index(name) for name in ATTITUDE]
    flip = observations[:, columns[0]] < 0.0
    if not flip.any():
        return observations
    result = np.array(observations, copy=True)
    result[np.ix_(flip, columns)] *= -1.0
    return result


def archive_observations(archive: Mapping[str, np.ndarray], names: Sequence[str]) -> np.ndarray:
    """The ``names`` observation channels of one archive (legacy names accepted), attitude canonical."""
    available = [LEGACY_OBSERVATION_RENAMES.get(str(n), str(n)) for n in archive["observation_names"]]
    return canonical_attitude(archive["observations"][:, [available.index(n) for n in names]], names)


def probe_columns(targets: Sequence[str], state_names: Sequence[str]) -> tuple[list[str], list[tuple]]:
    """Raw state columns needed for the probe targets, and one (kind, axis, columns) per target.

    Besides any ``states`` column, targets can be derived per window:

    * ``delta_position_world_{x,y,z}``: displacement since the window start;
    * ``delta_position_heading_{x,y,z}``: the same in the heading frame, the
      world frame turned by the yaw at the window start;
    * ``velocity_heading_{x,y,z}``: world velocity in that heading frame;
    * ``gravity_body_{x,y,z}``: the world up axis in body axes (tilt);
    * ``yaw_change``: yaw relative to the window start, wrapped to (-pi, pi];
    * ``payload_position_body_{x,y,z}``: payload centre relative to the body
      origin, in body axes; zero while the episode has no payload.

    ``collective_thrust`` (N) is the sum of the four rotor thrusts over the log
    interval that ends at the observation (see :func:`raw_columns`).  It also
    loads the episode's :data:`THRUST_CONSTANTS` as extra raw columns (after
    the targets' own columns); they are not targets.

    Heading-frame and body-frame targets do not depend on absolute heading,
    which a dynamics latent has no reason to encode.
    """
    raw: list[str] = []

    def need(*columns: str) -> tuple[int, ...]:
        for column in columns:
            if column not in state_names and column not in ACTUATOR_SUMS and column not in THRUST_CONSTANTS:
                raise ValueError(f"a probe target needs state column {column!r}, which is not in the data")
            if column not in raw:
                raw.append(column)
        return tuple(raw.index(column) for column in columns)

    spec: list[tuple] = []
    for name in targets:
        prefix, _, axis = name.rpartition("_")
        if name.startswith(DELTA_PREFIX) and axis in AXES:
            spec.append(("delta", None, need(f"position_world_{axis}")))
        elif prefix == "delta_position_heading" and axis in AXES:
            spec.append(("heading_delta", AXES[axis], need(*POSITION, *QUATERNION)))
        elif prefix == "velocity_heading" and axis in AXES:
            spec.append(("heading_velocity", AXES[axis], need(*VELOCITY, *QUATERNION)))
        elif prefix == "gravity_body" and axis in AXES:
            spec.append(("gravity_body", AXES[axis], need(*QUATERNION)))
        elif name == "yaw_change":
            spec.append(("yaw_change", None, need(*QUATERNION)))
        elif prefix == "payload_position_body" and axis in AXES:
            spec.append(("payload_body", AXES[axis], need(*PAYLOAD_POSITION, *POSITION, *QUATERNION, "payload_present")))
        else:
            spec.append(("value", None, need(name)))
    if "collective_thrust" in targets:
        need(*THRUST_CONSTANTS)
    return raw, spec


# ------------------------------------------------------------------- store
@dataclass
class EpisodeStore:
    """Selected channels of every episode, concatenated row-wise (in memory or memory-mapped)."""

    observations: np.ndarray        # (sum(N_e + 1), D_obs)
    actions: np.ndarray             # (sum(N_e), D_act)
    probe_raw: np.ndarray           # (sum(N_e + 1), D_raw)
    observation_offsets: np.ndarray
    action_offsets: np.ndarray
    transitions: np.ndarray
    observation_names: list[str]
    action_names: list[str]
    probe_raw_names: list[str]
    # Segment -> episode (entry) index. Episodes come first and are their own
    # parents; branched segments follow, each its parent's history plus the branch.
    parents: np.ndarray | None = None
    # Camera frames of the original episodes, indexed by image_offsets.
    images: np.ndarray | None = None
    image_offsets: np.ndarray | None = None
    frame_stride: int = 1

    def __post_init__(self) -> None:
        if self.parents is None:
            self.parents = np.arange(self.transitions.size, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.transitions.size)

    @property
    def branch_segments(self) -> np.ndarray:
        return np.flatnonzero(self.parents != np.arange(self.parents.size))


def _load_archive(path: str) -> dict[str, np.ndarray]:
    # The repository loader validates schema, shapes, and finiteness.
    from datagen.export import load_trajectory

    return load_trajectory(path)


def _episode_arrays(task) -> dict:
    """Selected channels of one archive and of its branched segments (worker process)."""
    path, observation_names, raw_names, action_key, action_names, rows, branched, history = task[:8]
    pad_short = bool(task[8]) if len(task) > 8 else False   # data.pad_short_branch_history
    archive = _load_archive(path)
    names = [LEGACY_OBSERVATION_RENAMES.get(str(n), str(n)) for n in archive["observation_names"]]
    if [str(n) for n in archive["action_names"]] != action_names:
        raise ValueError(f"action channels differ in {path}")
    if archive["observations"].shape[0] != rows + 1:
        raise ValueError(f"manifest length disagrees with archive: {path}")
    columns = [names.index(n) for n in observation_names]
    raw = raw_columns(archive, raw_names)
    episode_actions = archive[action_key]
    branches = []
    if branched:
        if action_key != "actions_requested":
            raise ValueError("branched segments store requested commands only; use data.actions: actions_requested")
        for b, first in enumerate(np.asarray(archive["branch_start_row"], dtype=np.int64)):
            pad = max(0, int(history - first))
            if pad and (not pad_short or first < 1):
                raise ValueError(f"{path}: branch {b} starts before a full history")
            view = {**archive, "states": archive["branch_states"][b],
                    "actuator_outputs": archive["branch_actuator_outputs"][b]}
            lead = lambda rows: np.concatenate((np.repeat(rows[:1], pad, axis=0), rows)) if pad else rows
            start = first - history + pad
            branches.append((
                canonical_attitude(np.concatenate((lead(archive["observations"][start:first + 1][:, columns]),
                                                    archive["branch_observations"][b, 1:][:, columns])),
                                   observation_names).astype(np.float32),
                np.concatenate((lead(raw[start:first + 1]), raw_columns(view, raw_names)[1:])).astype(np.float32),
                np.concatenate((lead(episode_actions[start:first]),
                                archive["branch_actions_requested"][b])).astype(np.float32)))
    return {"observations": archive_observations(archive, observation_names).astype(np.float32),
            "raw": raw.astype(np.float32),
            "actions": episode_actions.astype(np.float32), "branches": branches}


def _map_episodes(tasks):
    """Archives in order; worker processes for large selections (decompression dominates)."""
    workers = max(1, int(os.environ.get("JEPA_DATA_WORKERS", min(12, os.cpu_count() or 1))))
    if len(tasks) < 64 or workers == 1:
        yield from map(_episode_arrays, tasks)
        return
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=multiprocessing.get_context("forkserver")) as pool:
        yield from pool.map(_episode_arrays, tasks, chunksize=8)


def raw_columns(archive: Mapping[str, np.ndarray], names: Sequence[str]) -> np.ndarray:
    """Probe raw columns of one archive, one row per observation.

    ``states`` columns are read directly.  An :data:`ACTUATOR_SUMS` column is
    summed from ``actuator_outputs``, whose row ``p`` is the mean over the log
    interval ``[time[p], time[p+1])``; observation row ``p`` gets the interval
    that ends there, row ``p - 1`` (row 0, which no window uses as a target,
    repeats the first interval).  :data:`THRUST_CONSTANTS` are constant per
    episode: ``thrust_coefficient * thrust_variation[i] * air_density / reference_air_density``.
    """
    state_names = [str(n) for n in archive["state_names"]]
    rows = archive["states"].shape[0]
    columns = []
    for name in names:
        if name in state_names:
            columns.append(archive["states"][:, state_names.index(name)])
            continue
        if name in THRUST_CONSTANTS:
            parameters = dict(zip((str(n) for n in archive["physical_parameter_names"]),
                                  archive["physical_parameters"]))
            needed = ("propulsion.propeller.thrust_coefficient", f"propulsion.thrust_variation[{name[-1]}]",
                      "disturbance.air_density", "propulsion.propeller.reference_air_density")
            missing = [key for key in needed if key not in parameters]
            if missing:
                raise ValueError(f"{name} needs physical parameters {missing}, which are not in the data")
            coefficient, variation, density, reference = (float(parameters[key]) for key in needed)
            columns.append(np.full(rows, coefficient * variation * density / reference))
            continue
        outputs = [str(n) for n in archive["actuator_output_names"]]
        missing = [part for part in ACTUATOR_SUMS[name] if part not in outputs]
        if missing:
            raise ValueError(f"probe target {name!r} needs actuator outputs {missing}, which are not in the data")
        interval = archive["actuator_outputs"][:, [outputs.index(part) for part in ACTUATOR_SUMS[name]]].sum(axis=1)
        columns.append(np.concatenate((interval[:1], interval)))
    return np.stack(columns, axis=1) if columns else np.zeros((rows, 0))


def _selection_key(entries: Sequence[Mapping[str, Any]], selection: Mapping[str, Any]) -> str:
    payload = {
        "episodes": [[entry["run_fingerprint"], entry["trajectory_id"]] for entry in entries],
        "selection": selection,
        "format": "aerial-jepa-cache-v2",   # v2: canonical attitude sign
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _open_cached(directory: Path, key: str) -> EpisodeStore | None:
    index_path = directory / "index.json"
    if not index_path.exists():
        return None
    index = json.loads(index_path.read_text())
    if index.get("key") != key:
        return None
    # JEPA_CACHE_IN_RAM=1 reads the arrays into memory instead of memory-mapping them: on a parallel
    # filesystem every random window gather from a memmap is a network round trip.
    mmap_mode = None if os.environ.get("JEPA_CACHE_IN_RAM", "0") == "1" else "r"
    arrays = {name: np.load(directory / f"{name}.npy", mmap_mode=mmap_mode)
              for name in ("observations", "actions", "probe_raw")}
    return EpisodeStore(
        arrays["observations"], arrays["actions"], arrays["probe_raw"],
        np.asarray(index["observation_offsets"], dtype=np.int64), np.asarray(index["action_offsets"], dtype=np.int64),
        np.asarray(index["transitions"], dtype=np.int64), index["observation_names"], index["action_names"],
        index["probe_raw_names"],
        np.asarray(index["parents"], dtype=np.int64) if "parents" in index else None,
    )


def build_store(entries: Sequence[Mapping[str, Any]], data_config: Mapping[str, Any],
                probe_targets: Sequence[str]) -> tuple[EpisodeStore, list[tuple]]:
    """Load (or memory-map a cached copy of) the selected channels of every episode."""
    # The repository loader validates schema, shapes, and finiteness.
    from datagen.export import load_trajectory

    first = load_trajectory(entries[0]["path"])
    observation_names = select_observations([str(n) for n in first["observation_names"]],
                                            data_config["observation_include"], data_config["observation_exclude"])
    action_names = [str(n) for n in first["action_names"]]
    raw_names, spec = probe_columns(probe_targets, [str(n) for n in first["state_names"]])
    selection = {"observations": observation_names, "actions": data_config["actions"], "probe_raw": raw_names}
    branched = data_config.get("branches", "none") != "none"
    history = int(data_config["history"])
    pad_short = bool(data_config.get("pad_short_branch_history", False))
    if branched:
        selection["branch_history"] = history
        if pad_short:   # only when set, so the keys of existing caches stay the same
            selection["pad_short_branch_history"] = True
    key = _selection_key(entries, selection)

    cache_root = data_config.get("cache_dir")
    directory = resolve_path(cache_root) / key[:24] if cache_root else None
    if directory is not None:
        cached = _open_cached(directory, key)
        if cached is not None:
            return cached, spec

    parents = np.arange(len(entries), dtype=np.int64)
    if branched:
        branch_parents = [index for index, entry in enumerate(entries) for _ in range(entry.get("branches", 0))]
        parents = np.concatenate((parents, np.asarray(branch_parents, dtype=np.int64)))
        branch_transitions = [history + entries[index]["branch_steps"] for index in branch_parents]
    else:
        branch_transitions = []
    transitions = np.asarray([entry["transitions"] for entry in entries] + branch_transitions, dtype=np.int64)
    observation_rows = int(np.sum(transitions + 1))
    action_rows = int(np.sum(transitions))
    if directory is not None:
        directory.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{directory.name}-", dir=directory.parent))
        open_array = lambda name, shape: np.lib.format.open_memmap(staging / f"{name}.npy", mode="w+",
                                                                    dtype=np.float32, shape=shape)
    else:
        staging = None
        open_array = lambda name, shape: np.empty(shape, dtype=np.float32)
    observations = open_array("observations", (observation_rows, len(observation_names)))
    actions = open_array("actions", (action_rows, len(action_names)))
    probe_raw = open_array("probe_raw", (observation_rows, len(raw_names)))
    observation_offsets = np.concatenate(([0], np.cumsum(transitions + 1)[:-1])).astype(np.int64)
    action_offsets = np.concatenate(([0], np.cumsum(transitions)[:-1])).astype(np.int64)

    tasks = [(entry["path"], observation_names, raw_names, data_config["actions"], action_names,
              int(transitions[index]), branched and bool(entry.get("branches", 0)), history, pad_short)
             for index, entry in enumerate(entries)]
    segment = len(entries)
    for index, episode in enumerate(_map_episodes(tasks)):
        start = observation_offsets[index]
        observations[start:start + len(episode["observations"])] = episode["observations"]
        probe_raw[start:start + len(episode["raw"])] = episode["raw"]
        actions[action_offsets[index]: action_offsets[index] + len(episode["actions"])] = episode["actions"]
        for branch_observations, branch_raw, branch_actions in episode["branches"]:
            if len(branch_actions) != transitions[segment]:
                raise ValueError(f"{entries[index]['path']}: branch length disagrees with the manifest")
            o, a = observation_offsets[segment], action_offsets[segment]
            observations[o:o + len(branch_observations)] = branch_observations
            probe_raw[o:o + len(branch_raw)] = branch_raw
            actions[a:a + len(branch_actions)] = branch_actions
            segment += 1
        if (index + 1) % 2000 == 0:
            print(f"  cached {index + 1}/{len(entries)} episodes", flush=True)

    if staging is not None:
        for array in (observations, actions, probe_raw):
            array.flush()
        atomic_write_json({
            "key": key, "observation_offsets": observation_offsets.tolist(),
            "action_offsets": action_offsets.tolist(), "transitions": transitions.tolist(),
            "observation_names": observation_names, "action_names": action_names, "probe_raw_names": raw_names,
            "trajectories": [entry["trajectory_id"] for entry in entries], "parents": parents.tolist(),
        }, staging / "index.json")
        try:
            os.replace(staging, directory)
        except OSError:
            # Another process finished the same cache first; use theirs.
            shutil.rmtree(staging, ignore_errors=True)
        cached = _open_cached(directory, key)
        if cached is None:
            raise RuntimeError(f"cache at {directory} does not match this data selection; delete it and retry")
        return cached, spec
    return EpisodeStore(observations, actions, probe_raw, observation_offsets, action_offsets, transitions,
                        observation_names, action_names, raw_names, parents), spec


def load_images(entries: Sequence[Mapping[str, Any]], streams: Sequence[str],
                cache_root: str | None) -> tuple[np.ndarray, np.ndarray, int]:
    """``(frames, offsets, stride)``: uint8 frames (sum(N_e // stride + 1), 3 * len(streams), h, w) of every
    episode, streams stacked as channels.

    Episodes follow the store's order.  datagen renders the frame of log row
    ``k`` from ``states[k]`` and records rows 0, stride, 2 * stride, ...; frame
    ``f`` of an episode is its row ``f * stride`` and sits at ``offsets[e] + f``.
    Decoded once into a memory-mapped ``.npy`` under ``cache_root``.
    """
    from PIL import Image

    visions = {run: json.loads((Path(run) / "run_config.json").read_text()).get("vision")
               for run in sorted({entry["run"] for entry in entries})}
    strides = set()
    for run, vision in visions.items():
        if vision is None:
            raise ValueError(f"data.images is set but {run} was generated without cameras")
        strides.add(int(vision.get("frame_stride", 1)))   # older recordings have a frame per row
    if len(strides) != 1:
        raise ValueError(f"runs have different camera rates (frame strides {sorted(strides)})")
    stride = strides.pop()
    counts = np.array([entry["transitions"] // stride + 1 for entry in entries], dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(counts)[:-1]))
    key = hashlib.sha256(json.dumps({
        "episodes": [[entry["run_fingerprint"], entry["trajectory_id"]] for entry in entries],
        "streams": list(streams), "format": "aerial-jepa-images-v2"}, sort_keys=True).encode()).hexdigest()
    path = resolve_path(cache_root) / f"images-{key[:24]}.npy" if cache_root else None
    if path is not None and path.exists():
        return np.load(path, mmap_mode="r"), offsets, stride
    sizes = set()
    for run, vision in visions.items():
        unknown = [name for name in streams if name not in vision["streams"] or not name.endswith("_rgb")]
        if unknown:
            raise ValueError(f"data.images.streams must be RGB streams of {run}; not usable: {unknown}")
        sizes.add((vision["intrinsics"]["height"], vision["intrinsics"]["width"]))
    if len(sizes) != 1:
        raise ValueError(f"runs have different image sizes: {sorted(sizes)}")
    shape = (int(counts.sum()), 3 * len(streams), *sizes.pop())
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.with_name(f".{path.name}.{os.getpid()}")
        images = np.lib.format.open_memmap(staging, mode="w+", dtype=np.uint8, shape=shape)
    else:
        images = np.empty(shape, dtype=np.uint8)
    row = 0
    for entry in entries:
        frames = Path(entry["run"]) / "frames" / entry["trajectory_id"]
        for index in range(0, entry["transitions"] + 1, stride):
            for position, stream in enumerate(streams):
                with Image.open(frames / stream / f"{index:06d}.png") as image:
                    images[row, 3 * position: 3 * position + 3] = np.asarray(image).transpose(2, 0, 1)
            row += 1
    if path is None:
        return images, offsets, stride
    images.flush()
    del images
    os.replace(staging, path)
    return np.load(path, mmap_mode="r"), offsets, stride


# ------------------------------------------------------------------ splits
def assign_splits(entries: Sequence[Mapping[str, Any]], fractions: Sequence[float], seed: int,
                  heldout_runs: Sequence[str] = ()) -> dict[str, list[int]]:
    """Leakage-free train/val/test split.

    Episodes that share a sampled hardware domain or a reference are linked,
    and every linked component goes to one split, so a held-out episode never
    shares its sampled hardware or its reference with a training episode.
    ``exact_nominal`` episodes are not linked by hardware (``discover_episodes``
    gives each its own domain group): nominal hardware is shared by construction.
    Components are ordered by a seeded hash and filled into test, then val, then train.
    Episodes of ``heldout_runs`` (``entry["run"]``) are test data as a whole
    and are left out of that procedure.
    """
    if heldout_runs:
        held = [index for index, entry in enumerate(entries) if entry["run"] in heldout_runs]
        rest = [index for index in range(len(entries)) if index not in set(held)]
        splits = assign_splits([entries[index] for index in rest], fractions, seed)
        splits = {name: [rest[index] for index in members] for name, members in splits.items()}
        splits["test"] = sorted(splits["test"] + held)
        return splits
    count = len(entries)
    parent = list(range(count))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for key in ("domain_group_id", "reference_group_id"):
        first: dict[str, int] = {}
        for index, entry in enumerate(entries):
            group = entry[key]
            if group in first:
                parent[find(index)] = find(first[group])
            else:
                first[group] = index
    components: dict[int, list[int]] = defaultdict(list)
    for index in range(count):
        components[find(index)].append(index)

    def order(members: list[int]) -> str:
        name = min(f"{entries[i]['run_fingerprint']}/{entries[i]['trajectory_id']}" for i in members)
        return hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()

    ordered = sorted(components.values(), key=order)
    splits: dict[str, list[int]] = {name: [] for name in SPLITS}
    wanted = {"test": fractions[2] * count, "val": fractions[1] * count}
    for members in ordered:
        if fractions[2] > 0 and len(splits["test"]) < wanted["test"]:
            target = "test"
        elif fractions[1] > 0 and len(splits["val"]) < wanted["val"]:
            target = "val"
        else:
            target = "train"
        splits[target].extend(members)
    if not splits["train"]:
        # Too few independent components: keep training data, give up held-out ones.
        for donor in ("val", "test"):
            if splits[donor]:
                last = next(c for c in reversed(ordered) if c[0] in splits[donor])
                splits[donor] = [i for i in splits[donor] if i not in last]
                splits["train"].extend(last)
                break
    for name in SPLITS:
        splits[name].sort()
    return splits


def window_anchors(store: EpisodeStore, episodes: Sequence[int], history: int, horizon: int,
                   stride: int, first: int | None = None) -> np.ndarray:
    """(episode, anchor) pairs whose full window lies inside one episode. ``first`` (data.first_anchor) below
    ``history`` lets windows start earlier; their rows before the episode start repeat its first row (WindowBatcher)."""
    rows = []
    first = history if first is None else int(first)
    for episode in episodes:
        last = int(store.transitions[episode]) - horizon
        if last < first:
            continue
        anchors = np.arange(first, last + 1, stride, dtype=np.int64)
        rows.append(np.stack((np.full_like(anchors, episode), anchors), axis=1))
    return np.concatenate(rows) if rows else np.zeros((0, 2), dtype=np.int64)


# ----------------------------------------------------------- normalization
def _yaw(raw: np.ndarray, columns: Sequence[int]) -> np.ndarray:
    w, x, y, z = (raw[..., index] for index in columns)
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _probe_values(raw: np.ndarray, spec: Sequence[tuple]) -> np.ndarray:
    """Probe targets from raw rows (..., U+1, D_raw); row 0 is the window start."""
    # Keep the input precision: statistics are computed from float64 values.
    values = np.empty(raw.shape[:-1] + (len(spec),), dtype=raw.dtype)
    for column, (kind, axis, sources) in enumerate(spec):
        if kind == "value":
            values[..., column] = raw[..., sources[0]]
        elif kind == "delta":
            values[..., column] = raw[..., sources[0]] - raw[..., :1, sources[0]]
        elif kind in ("heading_delta", "heading_velocity"):
            vector = [raw[..., i] - raw[..., :1, i] if kind == "heading_delta" else raw[..., i] for i in sources[:3]]
            start_yaw = _yaw(raw[..., :1, :], sources[3:])
            cosine, sine = np.cos(start_yaw), np.sin(start_yaw)
            rotated = (cosine * vector[0] + sine * vector[1], -sine * vector[0] + cosine * vector[1], vector[2])
            values[..., column] = rotated[axis]
        elif kind == "gravity_body":
            w, x, y, z = (raw[..., i] for i in sources)
            # Third row of the body-to-world rotation: world up in body axes.
            up = (2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y))
            values[..., column] = up[axis]
        elif kind == "payload_body":
            offset = np.stack([raw[..., sources[i]] - raw[..., sources[3 + i]] for i in range(3)], axis=-1)
            w, vector = raw[..., sources[6]][..., None], np.stack([raw[..., i] for i in sources[7:10]], axis=-1)
            # World to body: rotate by the conjugate of the body quaternion.
            cross = np.cross(vector, offset)
            body = offset - 2.0 * w * cross + 2.0 * np.cross(vector, cross)
            values[..., column] = body[..., axis] * raw[..., sources[10]]
        elif kind == "yaw_change":
            yaw = _yaw(raw, sources)
            values[..., column] = np.mod(yaw - yaw[..., :1] + np.pi, 2.0 * np.pi) - np.pi
        else:
            raise ValueError(f"unknown probe target kind {kind!r}")
    return values


@dataclass
class Normalizer:
    observation_mean: np.ndarray
    observation_std: np.ndarray
    action_mean: np.ndarray
    action_std: np.ndarray
    probe_mean: np.ndarray
    probe_std: np.ndarray

    @staticmethod
    def _std(values: np.ndarray) -> np.ndarray:
        std = values.std(axis=0)
        return np.where(std > 1e-6, std, 1.0).astype(np.float32)

    @staticmethod
    def _accumulate(state: list, values: np.ndarray) -> list:
        """Combine (count, mean, sum of squared deviations) with a new block (Chan et al.).

        The plain sum-of-squares formula cancels catastrophically for channels
        with a large mean and a small spread, such as a quaternion w near 1.
        """
        count = values.shape[0]
        if count == 0:
            return state
        mean = values.mean(axis=0)
        squares = np.square(values - mean).sum(axis=0)
        if state[0] == 0:
            return [count, mean, squares]
        total = state[0] + count
        delta = mean - state[1]
        return [total, state[1] + delta * count / total, state[2] + squares + delta * delta * state[0] * count / total]

    @staticmethod
    def _finish(state: list) -> tuple[np.ndarray, np.ndarray]:
        std = np.sqrt(state[2] / state[0])
        return state[1].astype(np.float32), np.where(std > 1e-6, std, 1.0).astype(np.float32)

    @classmethod
    def fit(cls, store: EpisodeStore, episodes: Sequence[int], anchors: np.ndarray, horizon: int,
            spec: Sequence[tuple], max_windows: int = 4096, history: int | None = None) -> "Normalizer":
        """Statistics of the training split, combined episode by episode in float64."""
        observations, actions = [0, 0.0, 0.0], [0, 0.0, 0.0]
        for episode in episodes if history is None else []:
            first_row, transitions = int(store.observation_offsets[episode]), int(store.transitions[episode])
            first_action = int(store.action_offsets[episode])
            observations = cls._accumulate(observations, np.asarray(
                store.observations[first_row: first_row + transitions + 1], dtype=np.float64))
            actions = cls._accumulate(actions, np.asarray(
                store.actions[first_action: first_action + transitions], dtype=np.float64))
        picked = anchors[np.linspace(0, len(anchors) - 1, min(max_windows, len(anchors))).astype(int)]
        if history is not None:
            # Fit only on accepted windows; rejected intervals must not set the scale.
            for chunk in np.array_split(picked, max(1, (len(picked) + 127) // 128)):
                obs_rows = (store.observation_offsets[chunk[:, 0]] + chunk[:, 1])[:, None] + np.arange(-history, horizon + 1)
                act_rows = (store.action_offsets[chunk[:, 0]] + chunk[:, 1])[:, None] + np.arange(-history, horizon)
                observations = cls._accumulate(observations, np.asarray(store.observations[obs_rows], dtype=np.float64).reshape(-1, store.observations.shape[-1]))
                actions = cls._accumulate(actions, np.asarray(store.actions[act_rows], dtype=np.float64).reshape(-1, store.actions.shape[-1]))
        rows = (store.observation_offsets[picked[:, 0]] + picked[:, 1])[:, None] + np.arange(horizon + 1)[None]
        probe = _probe_values(np.asarray(store.probe_raw[rows], dtype=np.float64), spec).reshape(-1, len(spec))
        return cls(*cls._finish(observations), *cls._finish(actions), *cls._finish(cls._accumulate([0, 0.0, 0.0], probe)))

    def to_dict(self) -> dict[str, list[float]]:
        return {name: getattr(self, name).astype(float).tolist() for name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data: Mapping[str, Sequence[float]]) -> "Normalizer":
        return cls(**{name: np.asarray(data[name], dtype=np.float32) for name in cls.__dataclass_fields__})


# ----------------------------------------------------------------- batches
class WindowBatcher:
    """Gathers normalized windows for (episode, anchor) pairs as tensors."""

    def __init__(self, store: EpisodeStore, normalizer: Normalizer, history: int, horizon: int,
                 spec: Sequence[tuple], device: torch.device) -> None:
        self.store, self.normalizer = store, normalizer
        self.history, self.horizon, self.spec, self.device = history, horizon, list(spec), device

    def raw(self, anchors: np.ndarray) -> dict[str, np.ndarray]:
        episode, anchor = anchors[:, 0], anchors[:, 1]
        H, U = self.history, self.horizon
        # Rows before the segment start (anchors below H, data.first_anchor) repeat its first row; for anchors >= H
        # the clamp changes nothing.
        observation_rows = (self.store.observation_offsets[episode][:, None]
                            + np.maximum((anchor - H + 1)[:, None] + np.arange(H + U)[None], 0))
        action_rows = (self.store.action_offsets[episode][:, None]
                       + np.maximum((anchor - H)[:, None] + np.arange(H + U)[None], 0))
        probe_rows = (self.store.observation_offsets[episode] + anchor)[:, None] + np.arange(U + 1)[None]
        raw = np.asarray(self.store.probe_raw[probe_rows], dtype=np.float32)
        frames = {}
        if self.store.images is not None:
            # The window ending at row r sees the F latest frames at or before r (frames r // s - F + 1 .. r // s).
            s = self.store.frame_stride
            F = H // s
            first = self.store.image_offsets[episode] + anchor // s - F + 1
            frames = {"images": self.store.images[first[:, None] + np.arange(F + U // s)[None]],
                      "image_index": F - 1 + ((anchor % s)[:, None] + np.arange(U + 1)[None]) // s}
        return frames | {
            "observations": np.asarray(self.store.observations[observation_rows], dtype=np.float32),
            "actions": np.asarray(self.store.actions[action_rows], dtype=np.float32),
            "probe": _probe_values(raw, self.spec),
            # Raw probe columns at the window start (``store.probe_raw_names``), unnormalized.
            "start": raw[:, 0],
        }

    def __call__(self, anchors: np.ndarray) -> dict[str, torch.Tensor]:
        raw = self.raw(anchors)
        n = self.normalizer
        tensors = {
            "observations": (raw["observations"] - n.observation_mean) / n.observation_std,
            "actions": (raw["actions"] - n.action_mean) / n.action_std,
            "probe": (raw["probe"] - n.probe_mean) / n.probe_std,
            "probe_start": raw["start"],
        }
        batch = {name: torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32)).to(self.device)
                 for name, value in tensors.items()}
        if "images" in raw:
            # uint8 (B, F + U // s, C, h, w) in time order; image_index (B, U + 1) is the position of the last
            # frame of the window for horizon k.
            batch["images"] = torch.from_numpy(np.ascontiguousarray(raw["images"])).to(self.device)
            batch["image_index"] = torch.from_numpy(raw["image_index"]).to(self.device)
        return batch


class EpochSampler:
    """Seeded shuffled passes over a fixed set of items; its state is checkpointed."""

    def __init__(self, count: int, batch_size: int, seed: int) -> None:
        if count < 1:
            raise ValueError("no training windows; use longer episodes or a shorter history/horizon")
        self.count, self.batch_size = count, batch_size
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(count)
        self.position = 0

    def next(self) -> np.ndarray:
        picked = []
        needed = self.batch_size
        while needed:
            if self.position >= self.count:
                self.order, self.position = self.rng.permutation(self.count), 0
            take = min(needed, self.count - self.position)
            picked.append(self.order[self.position: self.position + take])
            self.position += take
            needed -= take
        return np.concatenate(picked)

    def state_dict(self) -> dict[str, Any]:
        return {"rng": self.rng.bit_generator.state, "order": self.order.tolist(), "position": self.position}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.rng.bit_generator.state = state["rng"]
        self.order = np.asarray(state["order"], dtype=np.int64)
        self.position = int(state["position"])


# ------------------------------------------------------------------ bundle
@dataclass
class DataBundle:
    store: EpisodeStore
    entries: list[dict[str, Any]]
    splits: dict[str, list[int]]
    anchors: dict[str, np.ndarray]
    normalizer: Normalizer
    probe_targets: list[str]
    probe_spec: list[tuple]
    fingerprint: str
    history: int
    horizon: int
    summary: dict[str, Any] = field(default_factory=dict)

    def batcher(self, device: torch.device) -> WindowBatcher:
        return WindowBatcher(self.store, self.normalizer, self.history, self.horizon, self.probe_spec, device)


def prepare_data(config: Mapping[str, Any], run_dir: Path | None = None,
                 normalizer: Normalizer | None = None) -> DataBundle:
    """Discover, load, split, and window the configured runs.

    ``normalizer`` is reused when given (probing and evaluation use the one
    fitted at pretraining); otherwise it is fitted on the training split.
    """
    data_config = config["data"]
    history, horizon = int(data_config["history"]), int(data_config["horizon"])
    entries = discover_episodes(data_config)
    probe_targets = list(config["probe"]["targets"])
    streams = data_config["images"]["streams"] if data_config.get("images") else None
    branch_mode = data_config.get("branches", "none")
    if streams and branch_mode != "none":
        raise ValueError("camera frames are available for full episodes only; use data.branches: none with images")
    store, spec = build_store(entries, data_config, probe_targets)
    if streams:
        store.images, store.image_offsets, store.frame_stride = load_images(entries, streams, data_config.get("cache_dir"))
        if history % store.frame_stride or horizon % store.frame_stride:
            raise ValueError(f"data.history and data.horizon must be multiples of the frame stride {store.frame_stride}")
    heldout = [str(resolve_path(run)) for run in data_config.get("heldout_runs") or ()]
    if set(heldout) - {entry["run"] for entry in entries}:
        raise ValueError("data.heldout_runs must be runs listed in data.runs")
    splits = assign_splits(entries, data_config["split"]["fractions"], int(data_config["split"]["seed"]), heldout)
    first_anchor = data_config.get("first_anchor")
    if first_anchor is not None and streams:
        raise ValueError("data.first_anchor is not supported with camera frames")
    anchors = {
        name: window_anchors(store, members, history, horizon,
                             data_config["train_stride"] if name == "train" else data_config["eval_stride"],
                             first_anchor)
        for name, members in splits.items()
    }
    if branch_mode != "none":
        segments = store.branch_segments
        for name, members in splits.items():
            if branch_mode == "all" or name == "train":
                picked = segments[np.isin(store.parents[segments], members)]
                extra = window_anchors(store, picked, history, horizon, 1)
                if name == "train":
                    extra = np.repeat(extra, int(data_config.get("branch_repeat", 1)), axis=0)
                anchors[name] = np.concatenate((anchors[name], extra)) if len(extra) else anchors[name]
    quality_fingerprints = None
    if data_config.get("quality_windows"):
        from .quality import quality_windows
        splits, anchors, quality_fingerprints = quality_windows(entries, store, data_config)
    if normalizer is None:
        normalizer = Normalizer.fit(store, splits["train"], anchors["train"], horizon, spec,
                                    history=history if quality_fingerprints is not None else None)
    # Identifies what the world model sees; probe targets are excluded because
    # only the prober depends on them.
    identity = {
        "episodes": [[e["run_fingerprint"], e["trajectory_id"]] for e in entries],
        "splits": splits, "observations": store.observation_names, "actions": data_config["actions"],
        "history": history, "horizon": horizon,
    }
    if streams:
        identity["images"] = streams
    if first_anchor is not None:
        identity["first_anchor"] = int(first_anchor)
    if branch_mode != "none":
        identity["branches"] = branch_mode
    if quality_fingerprints is not None:
        identity["quality_fingerprints"] = quality_fingerprints
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    summary = {
        "fingerprint": fingerprint,
        "quality_fingerprints": quality_fingerprints,
        "runs": sorted({entry["run"] for entry in entries}),
        "run_fingerprints": sorted({entry["run_fingerprint"] for entry in entries}),
        "observation_names": store.observation_names,
        "action_names": store.action_names,
        "probe_targets": probe_targets,
        "history": history, "horizon": horizon,
        "branches": branch_mode,
        "splits": {name: {"episodes": len(members), "windows": int(len(anchors[name])),
                          "trajectories": [entries[i]["trajectory_id"] for i in members],
                          "scenarios": sorted({entries[i]["scenario"] for i in members})}
                   for name, members in splits.items()},
    }
    bundle = DataBundle(store, entries, splits, anchors, normalizer, probe_targets, spec, fingerprint,
                        history, horizon, summary)
    if run_dir is not None:
        atomic_write_json(summary, Path(run_dir) / "data_index.json")
    return bundle
