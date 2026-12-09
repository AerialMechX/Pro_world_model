'Configuration for the JEPA latent world model.'

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

__all__ = ["DEFAULTS", "PACKAGE_ROOT", "REPOSITORY_ROOT", "apply_overrides", "load_config", "run_directory",
           "save_config", "validate_config"]

PACKAGE_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = PACKAGE_ROOT.parent

DEFAULT_PROBE_TARGETS = [

    "delta_position_heading_x", "delta_position_heading_y", "delta_position_heading_z",
    "velocity_heading_x", "velocity_heading_y", "velocity_heading_z",

    "gravity_body_x", "gravity_body_y", "yaw_change",
    "angular_velocity_body_x", "angular_velocity_body_y", "angular_velocity_body_z",
    "joint_1_position", "joint_2_position", "joint_1_velocity", "joint_2_velocity",
    "gripper_opening", "payload_attached",
]

DEFAULTS: dict[str, Any] = {
    "name": "jepa",
    "seed": 0,

    "run_dir": None,
    "device": "auto",

    "num_threads": 4,
    "deterministic": True,
    "data": {

        "runs": [],

        "observation_include": None,
        "observation_exclude": ["position_world_x", "position_world_y"],

        "actions": "actions_requested",

        "action_interface": None,
        "history": 40,        # H: past steps seen by the context encoder (PDF: 40)
        "horizon": 80,        # U: recursive rollout length (PDF: 80)
        "train_stride": 2,    # spacing of window anchors in training trajectories
        "eval_stride": 10,    # spacing of window anchors for validation/test
        "split": {"fractions": [0.8, 0.1, 0.1], "seed": 0},
        "split_file": None,
        "exclude_status": ["numerical_error"],

        "branches": "none",

        "branch_repeat": 1,
        "include_failed_tasks": True,

        "quality_windows": None,
        "max_trajectories": None,

        "cache_dir": "JEPA/cache",
    },
    "model": {
        "latent_dim": 64,
        "state_tcn": {"channels": [32, 64, 64, 64, 64], "kernel_size": 3, "dilations": None,
                      "convs_per_block": 2, "dropout": 0.0},
        "action_tcn": {"channels": [16, 32, 32, 32, 32], "kernel_size": 3, "dilations": None,
                       "convs_per_block": 2, "dropout": 0.0},
        "context_mlp": {"hidden": [128]},

        "latent_norm": "layernorm",

        # type: residual_mlp (uses `hidden`), gru (residual GRU, `gru_hidden`) or gru_latent

        "predictor": {"type": "residual_mlp", "hidden": [256, 256], "action_embedding": 32, "output_norm": "none",
                      "gru_hidden": 128, "gru_update_bias": 3.0},

        "target_encoder": "shared",
        "ema_momentum": [0.99, 0.999],

        "target_chunk": 8192,
    },
    "pretrain": {
        "steps": 20000,
        "batch_size": 128,
        "lr": 1.0e-3,
        "min_lr": 1.0e-5,
        "warmup_steps": 1000,
        "weight_decay": 1.0e-5,
        "grad_clip": 0.5,

        "rollout_curriculum": {"start": 10, "ramp_fraction": 0.3},
        "sigreg": {
            "weight": 20.0,
            "projections": 128,
            "knots": 17,
            "t_max": 3.0,

            "apply_to": ["context"],

            "rollout_steps": 8,
        },
        "log_every": 50,
        "eval_every": 1000,
        "eval_batches": 20,
        "checkpoint_every": 1000,
        "keep_checkpoints": 3,
    },
    "probe": {
        "targets": DEFAULT_PROBE_TARGETS,
        "hidden": [256, 256],

        "train_on": "both",
        "steps": 5000,
        "batch_size": 128,
        "lr": 1.0e-3,
        "min_lr": 1.0e-5,
        "warmup_steps": 200,
        "weight_decay": 1.0e-5,
        "grad_clip": 1.0,
        "log_every": 50,
        "eval_every": 500,
        "eval_batches": 20,
        "checkpoint_every": 1000,
        "keep_checkpoints": 3,
    },

    "control_probe": {

        "type": "kinematic",
        "targets": ["angular_velocity_body_x", "angular_velocity_body_y", "angular_velocity_body_z",
                    "joint_1_position", "joint_2_position", "joint_1_velocity", "joint_2_velocity",
                    "collective_thrust"],
        "hidden": [256, 256],

        "joint_kinematics": False,

        "known_thrust_fraction": 0.75,
        "train_on": "both",
        "steps": 12000,
        "batch_size": 256,
        "lr": 1.0e-3,
        "min_lr": 1.0e-5,
        "warmup_steps": 300,
        "weight_decay": 1.0e-5,
        "grad_clip": 1.0,
        "log_every": 100,
        "eval_every": 1000,
        "eval_batches": 16,
        "checkpoint_every": 1000,
        "keep_checkpoints": 2,
    },

    "policy": {

        "use_latent": True,
        "hidden": [256, 256],

        "augment_fraction": 0.5,
        "augment_position_m": 0.8,
        "augment_velocity_mps": 1.0,
        "augment_yaw_rad": 0.3,
        "augment_integral_ms": 0.3,

        "chunk": 1,
        "preview_steps": [],
        "first_step_weight": 3.0,

        "relative_steps": True,
        "steps": 12000,
        "batch_size": 512,
        "lr": 1.0e-3,
        "min_lr": 1.0e-5,
        "warmup_steps": 300,
        "weight_decay": 1.0e-5,
        "grad_clip": 1.0,
        "log_every": 100,
        "eval_every": 1000,
        "eval_batches": 16,
        "checkpoint_every": 1000,
        "keep_checkpoints": 2,
    },
    "evaluate": {
        "split": "test",
        "max_windows": 4096,
        "batch_size": 128,
        "report_horizons": [1, 10, 20, 40, 80],
    },
    "visualize": {
        "split": "test",
        "num_windows": 4,
        "channels": ["delta_position_heading_x", "delta_position_heading_z", "velocity_heading_x",
                     "angular_velocity_body_y", "joint_1_position", "gripper_opening"],
    },
}

def _merge(base: dict[str, Any], update: Mapping[str, Any], path: str = "") -> dict[str, Any]:
    for key, value in update.items():
        where = f"{path}{key}"
        if key not in base:
            raise KeyError(f"unknown configuration key: {where}")
        if isinstance(base[key], dict) and isinstance(value, Mapping):
            _merge(base[key], value, where + ".")
        else:
            base[key] = copy.deepcopy(value)
    return base

def apply_overrides(config: dict[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    """Apply ``section.key=value`` strings; values are parsed as YAML."""
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must look like section.key=value: {item!r}")
        dotted, raw = item.split("=", 1)
        keys = dotted.strip().split(".")
        node = config
        for key in keys[:-1]:
            if key not in node or not isinstance(node[key], dict):
                raise KeyError(f"unknown configuration section in override: {dotted}")
            node = node[key]
        if keys[-1] not in node:
            raise KeyError(f"unknown configuration key in override: {dotted}")
        node[keys[-1]] = yaml.safe_load(raw)
    return config

def load_config(path: str | Path | None, overrides: Iterable[str] = ()) -> dict[str, Any]:
    config = copy.deepcopy(DEFAULTS)
    if path is not None:
        loaded = yaml.safe_load(Path(path).read_text()) or {}
        if not isinstance(loaded, Mapping):
            raise ValueError(f"{path} must contain a mapping")
        _merge(config, loaded)
    apply_overrides(config, overrides)
    validate_config(config)
    return config

def _positive_int(value: Any, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")

def validate_config(config: Mapping[str, Any]) -> None:
    data, model = config["data"], config["model"]
    for name in ("history", "horizon", "train_stride", "eval_stride"):
        _positive_int(data[name], f"data.{name}")
    if data["actions"] not in ("actions_requested", "actions_applied"):
        raise ValueError("data.actions must be actions_requested or actions_applied")
    if data["action_interface"] not in (None, "motor_throttle", "body_rate_thrust"):
        raise ValueError("data.action_interface must be motor_throttle, body_rate_thrust or null")
    if data.get("branches", "none") not in ("none", "train", "all"):
        raise ValueError("data.branches must be none, train or all")
    _positive_int(data.get("branch_repeat", 1), "data.branch_repeat")
    fractions = data["split"]["fractions"]
    if len(fractions) != 3 or any(f < 0 for f in fractions) or abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("data.split.fractions must be three non-negative numbers summing to 1")
    _positive_int(model["latent_dim"], "model.latent_dim")
    for tcn in ("state_tcn", "action_tcn"):
        spec = model[tcn]
        if not spec["channels"]:
            raise ValueError(f"model.{tcn}.channels must not be empty")
        if spec["dilations"] is not None and len(spec["dilations"]) != len(spec["channels"]):
            raise ValueError(f"model.{tcn}.dilations needs one entry per channel block")
        _positive_int(spec["kernel_size"], f"model.{tcn}.kernel_size")
        _positive_int(spec["convs_per_block"], f"model.{tcn}.convs_per_block")
    if model["latent_norm"] not in ("layernorm", "none"):
        raise ValueError("model.latent_norm must be layernorm or none")
    if model["target_encoder"] not in ("ema", "shared"):
        raise ValueError("model.target_encoder must be ema or shared")
    if model["predictor"]["type"] not in ("residual_mlp", "gru", "gru_latent"):
        raise ValueError("model.predictor.type must be residual_mlp, gru or gru_latent")
    _positive_int(model["predictor"]["gru_hidden"], "model.predictor.gru_hidden")
    low, high = model["ema_momentum"]
    if not 0.0 <= low <= high <= 1.0:
        raise ValueError("model.ema_momentum must be [start, end] with 0 <= start <= end <= 1")
    for stage in ("pretrain", "probe", "control_probe", "policy"):
        spec = config[stage]
        for name in ("steps", "batch_size", "log_every", "eval_every", "eval_batches", "checkpoint_every",
                     "keep_checkpoints"):
            _positive_int(spec[name], f"{stage}.{name}")
        if not 0 < spec["min_lr"] <= spec["lr"]:
            raise ValueError(f"{stage}.min_lr must be positive and at most {stage}.lr")
    curriculum = config["pretrain"]["rollout_curriculum"]
    _positive_int(curriculum["start"], "pretrain.rollout_curriculum.start")
    if not 0.0 <= curriculum["ramp_fraction"] <= 1.0:
        raise ValueError("pretrain.rollout_curriculum.ramp_fraction must lie in [0, 1]")
    sigreg = config["pretrain"]["sigreg"]
    if sigreg["weight"] < 0:
        raise ValueError("pretrain.sigreg.weight must be non-negative")
    if set(sigreg["apply_to"]) - {"context", "rollout"}:
        raise ValueError("pretrain.sigreg.apply_to may contain only context and rollout")
    _positive_int(sigreg["knots"], "pretrain.sigreg.knots")
    if sigreg["knots"] < 2:
        raise ValueError("pretrain.sigreg.knots must be at least 2")
    if config["probe"]["train_on"] not in ("rollout", "encoded", "both"):
        raise ValueError("probe.train_on must be rollout, encoded or both")
    if not config["probe"]["targets"]:
        raise ValueError("probe.targets must not be empty")
    control = config["control_probe"]
    if control["type"] not in ("kinematic", "mlp"):
        raise ValueError("control_probe.type must be kinematic or mlp")
    if control["train_on"] not in ("rollout", "encoded", "both"):
        raise ValueError("control_probe.train_on must be rollout, encoded or both")
    if not control["targets"]:
        raise ValueError("control_probe.targets must not be empty")
    if not 0.0 <= control["known_thrust_fraction"] <= 1.0:
        raise ValueError("control_probe.known_thrust_fraction must lie in [0, 1]")
    policy = config["policy"]
    _positive_int(policy["chunk"], "policy.chunk")
    steps = list(policy["preview_steps"])
    for step in steps:
        _positive_int(step, "policy.preview_steps entries")
    if steps != sorted(set(steps)):
        raise ValueError("policy.preview_steps must be strictly increasing")
    if max([policy["chunk"] - 1, *steps]) > config["data"]["horizon"]:
        raise ValueError("policy.chunk - 1 and policy.preview_steps must not exceed data.horizon")
    if not policy["first_step_weight"] > 0:
        raise ValueError("policy.first_step_weight must be positive")
    if not isinstance(policy["relative_steps"], bool):
        raise ValueError("policy.relative_steps must be true or false")
    if config["evaluate"]["split"] not in ("train", "val", "test"):
        raise ValueError("evaluate.split must be train, val or test")

def run_directory(config: Mapping[str, Any], override: str | Path | None = None) -> Path:
    if override is not None:
        return Path(override)
    if config.get("run_dir"):
        return Path(config["run_dir"])
    return REPOSITORY_ROOT / "JEPA" / "runs" / str(config["name"])

def save_config(config: Mapping[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(dict(config), sort_keys=False))
