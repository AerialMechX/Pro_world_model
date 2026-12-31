"""Configuration for the JEPA latent world model.

A run is described by one YAML file merged over :data:`DEFAULTS`.  Single keys
can be overridden from the command line with ``--set section.key=value`` (the
value is parsed as YAML).  The fully resolved configuration is written into
every run directory, so a run can always be reproduced from its own folder.
"""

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
    # Heading frame: world axes turned by the yaw at the window start, so the
    # targets do not depend on absolute position or heading (see data.py).
    "delta_position_heading_x", "delta_position_heading_y", "delta_position_heading_z",
    "velocity_heading_x", "velocity_heading_y", "velocity_heading_z",
    # Tilt: the world up axis in body axes.  Its z part, the cosine of the
    # tilt, barely varies and adds nothing to x and y, so it is left out.
    "gravity_body_x", "gravity_body_y", "yaw_change",
    "angular_velocity_body_x", "angular_velocity_body_y", "angular_velocity_body_z",
    "joint_1_position", "joint_2_position", "joint_1_velocity", "joint_2_velocity",
    "gripper_opening", "payload_attached",
]

DEFAULTS: dict[str, Any] = {
    "name": "jepa",
    "seed": 0,
    # Run directory; default runs/<name>.
    "run_dir": None,
    "device": "auto",
    # Hard cap on this process's CUDA memory as a fraction of the card (None: no
    # cap).  On a shared GPU a run then fails itself instead of starving others.
    "gpu_memory_fraction": None,
    # Fixed thread count: CPU reductions can round differently with more threads.
    "num_threads": 4,
    "deterministic": True,
    "data": {
        # One or more datagen run directories (each with run_config.json and manifest.jsonl).
        "runs": [],
        # Encoder input channels from `observations`.  Simulator-only flags are
        # always excluded; world x/y is excluded for translation invariance.
        "observation_include": None,
        "observation_exclude": ["position_world_x", "position_world_y"],
        # `actions_requested` are the commands sent; `actions_applied` include
        # ESC latency and servo-bus sampling.
        "actions": "actions_requested",
        # Set for deployment datasets; reject accidental mixing with motor-command runs.
        "action_interface": None,
        "history": 40,        # H: past steps seen by the context encoder
        "horizon": 80,        # U: recursive rollout length
        "train_stride": 2,    # spacing of window anchors in training trajectories
        "eval_stride": 10,    # spacing of window anchors for validation/test
        "split": {"fractions": [0.8, 0.1, 0.1], "seed": 0},
        "exclude_status": ["numerical_error"],
        # Branched counterfactual segments of schema-v8 runs (same history, other
        # commands): "none", "train" (training windows only) or "all" splits.
        "branches": "none",
        # Training repeats each branch window this often (they are few next to
        # overlapping main-episode windows; sampling is uniform over windows).
        "branch_repeat": 1,
        # A branch that starts before row `history` has too few rows before it for one context window: an error by
        # default; true repeats the episode's first row (and first command) in front of it (needed when the
        # history is longer than the earliest branch start).
        "pad_short_branch_history": False,
        # first_anchor: first window anchor row of an episode; null = history. Below history the
        # rows before the episode start repeat its first row, so a longer history keeps every window of a 40-row
        # model, including short episodes that ended early at a firmware envelope.
        "first_anchor": None,
        "include_failed_tasks": True,
        "quality_windows": None,
        "max_trajectories": None,
        # Camera frames for the image branch: {streams: [front_rgb, down_rgb]},
        # RGB streams of runs recorded with `vision`.  None: no images (all models here).
        "images": None,
        # Runs of `runs` (same spelling) whose episodes are all test data (held-out
        # scenes); the other runs are split by `split`.  None: no such runs.
        "heldout_runs": None,
        # Memory-mapped cache of the selected channels, shared between runs.
        "cache_dir": "cache",
    },
    "model": {
        "latent_dim": 64,
        "state_tcn": {"channels": [32, 64, 64, 64, 64], "kernel_size": 3, "dilations": None,
                      "convs_per_block": 2, "dropout": 0.0},
        "action_tcn": {"channels": [16, 32, 32, 32, 32], "kernel_size": 3, "dilations": None,
                       "convs_per_block": 2, "dropout": 0.0},
        "context_mlp": {"hidden": [128]},
        # `layernorm` (parameter-free) bounds the latent scale; `none` disables it.
        "latent_norm": "layernorm",
        # output_norm: "layernorm" bounds predicted latents like the targets; "none" (earlier runs).
        "predictor": {"type": "residual_mlp", "hidden": [256, 256], "action_embedding": 32,
                      "output_norm": "none", "gru_hidden": 128, "gru_update_bias": 3.0,
                      # ensemble_mlp: independent members (uncertainty); moe_mlp: experts + gate (regimes;
                      # not used here); moe_hidden null = `hidden`.
                      "ensemble_members": 4, "moe_experts": 4, "moe_hidden": None,
                      # parts_mlp: per-part MLPs with messages between the split-readout blocks;
                      # actions: own (each block sees only its part's commands) or all.
                      "parts": {"hidden": [128, 128], "action_embedding": 16, "message": 32, "message_hidden": [64],
                                "code": 8, "actions": "own"}},
        # Context encoder.  `tcn` (default): one TCN over all sensors, one over all commands (common.ContextEncoder).
        # `parts`: structured spatio-temporal encoder (model/split_encoder.py): a TCN per physical part
        # (body / joint_1 / joint_2 / gripper; `parts` null = DEFAULT_PARTS), `time_tokens` tokens per part spaced
        # `token_stride` steps, a payload token, `layers` attention layers (`mask`: alternate | chain | full),
        # readout `pooled` (MLP to latent_dim) or `split` (latent_dim / 4 per part group).
        "encoder": {"type": "tcn", "parts": None, "token_dim": 48,
                    "part_tcn": {"channels": [32, 48, 48, 48, 48], "kernel_size": 3, "dilations": None,
                                 "convs_per_block": 2, "dropout": 0.0},
                    "time_tokens": 1, "token_stride": 8, "payload_tokens": 1, "layers": 2, "heads": 4,
                    "mlp_ratio": 2, "dropout": 0.0, "mask": "alternate", "readout": "pooled",
                    "readout_hidden": [128],
                    # readout_skip: the readout also reads each part's own feature from before the attention
                    # layers (pooled: all parts; split: each group its own part).
                    "readout_skip": False,
                    # group_dims (split / hybrid): latent size per part group in group order
                    # [body, joint_1, joint_2, gripper+payload]; null = equal. global_dim (hybrid only): size of the
                    # global TCN slice in front of the part blocks (model/hybrid.py).
                    "group_dims": None, "global_dim": 32},
        # anchor_head: a linear map from the context latent to the newest normalized observation, trained with
        # pretrain.state_anchor.weight (keeps the state readable in the latent).  Not used at inference.
        "anchor_head": False,
        # history_dropout: in training only, with probability p per sample the context window's
        # rows older than the newest `keep` are set to 0 (= the normalized mean), so the recent rows must carry the
        # state on their own and the older rows are used only where they add something. Targets keep the full
        # window. Off (p 0) by default; no effect at inference.
        "history_dropout": {"p": 0.0, "keep": 40},
        # `shared`: the context encoder produces the targets under a
        # stop-gradient (SkyJEPA / LeJEPA), so the predictor reads and reaches
        # one latent space.  `ema`: a separate target encoder f_phi kept as an
        # exponential moving average of the context encoder (I-JEPA).  The EMA target can lag near its collapsed initialization.
        "target_encoder": "shared",
        "ema_momentum": [0.99, 0.999],
        # Windows encoded per target-encoder call; bounds memory.
        "target_chunk": 8192,
        # Image branch (a CNN per frame and a TCN over the window's frames; not used here):
        # {channels: [32, 64, 128, 128], feature_dim: 64, chunk: 128,
        #  tcn: {channels: [64, 64], kernel_size: 3, dilations: null, convs_per_block: 2, dropout: 0.0}};
        # needs data.images.
        "image": None,
        # LayerNorm on each branch's features before they are concatenated for the context MLP.
        "branch_norm": False,
    },
    "pretrain": {
        "steps": 20000,
        "batch_size": 128,
        "lr": 1.0e-3,
        "min_lr": 1.0e-5,
        "warmup_steps": 1000,
        "weight_decay": 1.0e-5,
        "grad_clip": 0.5,
        # Rollout length grows linearly from `start` to the full horizon.
        "rollout_curriculum": {"start": 10, "ramp_fraction": 0.3},
        "sigreg": {
            "weight": 20.0,
            "projections": 128,
            "knots": 17,
            "t_max": 3.0,
            # `context`: the encoder's embeddings (LeJEPA).  `rollout` also
            # regularizes predicted latents (SkyJEPA); with an EMA target it
            # lets the predictor inflate its outputs while targets lag.
            "apply_to": ["context"],
            # Rollout steps (evenly spaced) used when `rollout` is selected.
            "rollout_steps": 8,
            # per_group: also regularize each latent part group on its own (split readout), averaged with the rest.
            "per_group": False,
        },
        # state_anchor.weight > 0 (needs model.anchor_head): + weight x MSE(anchor_head(z_t), o_t), o_t = newest
        # normalized observation of the context window.
        "state_anchor": {"weight": 0.0},
        "log_every": 50,
        "eval_every": 1000,
        "eval_batches": 20,
        "checkpoint_every": 1000,
        "keep_checkpoints": 3,
    },
    "probe": {
        "targets": DEFAULT_PROBE_TARGETS,
        "hidden": [256, 256],
        # `rollout`: predicted latents (what a planner decodes); `encoded`:
        # target-encoder latents of the true windows; `both`.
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
    # Body rates, joint states and collective thrust for a flight stack
    # (not used here); trained on a frozen world model like `probe`.
    "control_probe": {
        # `kinematic`: start from the measured state and integrate changes
        # decoded from the latent rollout and the commands; `mlp`: decode each
        # latent alone.
        "type": "kinematic",
        "targets": ["angular_velocity_body_x", "angular_velocity_body_y", "angular_velocity_body_z",
                    "joint_1_position", "joint_2_position", "joint_1_velocity", "joint_2_velocity",
                    "collective_thrust"],
        "hidden": [256, 256],
        # kinematic only: joint angles integrate the decoded joint rates.
        "joint_kinematics": False,
        # Share of training windows given their own rotor thrust constants; the
        # rest get the training average, flagged as unknown (kinematic only).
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
    # JEPA policy head (not used here): body-rate and collective-thrust
    # commands from the frozen world model's latent and the tracking errors to
    # a reference, imitating the data-generation controller.
    "policy": {
        # false: tracking features only (the baseline without the world model).
        "use_latent": True,
        "hidden": [256, 256],
        # Share of training windows whose reference and position-error integral
        # are shifted and relabelled with the controller's commands, and the
        # largest per-window scale of each shift (normal per axis).
        "augment_fraction": 0.5,
        "augment_position_m": 0.8,
        "augment_velocity_mps": 1.0,
        "augment_yaw_rad": 0.3,
        "augment_integral_ms": 0.3,
        # Commands predicted per step: 1 is the current command only; K > 1
        # adds the teacher's next K - 1 commands (10 ms apart). Multi-step
        # heads see the reference ``preview_steps`` control steps ahead, and
        # weight the current command's error ``first_step_weight`` times.
        "chunk": 1,
        "preview_steps": [],
        "first_step_weight": 3.0,
        # Later commands as offsets from the current one: an untrained head
        # holds the current command.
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
    if (data["images"] is None) != (model["image"] is None):
        raise ValueError("data.images and model.image must be set together")
    if data["images"] is not None and (set(data["images"]) != {"streams"} or not data["images"]["streams"]):
        raise ValueError("data.images must be {streams: [...]} with at least one stream")
    if model["image"] is not None:
        if set(model["image"]) != {"channels", "feature_dim", "chunk", "tcn"} or not model["image"]["channels"]:
            raise ValueError("model.image must be {channels: [...], feature_dim: n, chunk: n, tcn: {...}}")
        if set(model["image"]["tcn"]) != set(model["state_tcn"]) or not model["image"]["tcn"]["channels"]:
            raise ValueError(f"model.image.tcn needs the keys of model.state_tcn: {sorted(model['state_tcn'])}")
        for name in ("feature_dim", "chunk"):
            _positive_int(model["image"][name], f"model.image.{name}")
    if model["target_encoder"] not in ("ema", "shared"):
        raise ValueError("model.target_encoder must be ema or shared")
    predictor_types = ("residual_mlp", "gru", "gru_latent", "film_mlp", "ensemble_mlp", "moe_mlp", "parts_mlp")
    if model["predictor"]["type"] not in predictor_types:
        raise ValueError(f"model.predictor.type must be one of {predictor_types}")
    if model["predictor"]["type"] == "parts_mlp":
        if model["encoder"]["type"] != "parts" or model["encoder"]["readout"] != "split":
            raise ValueError("model.predictor.type parts_mlp needs model.encoder.type parts with readout split")
        if model["encoder"]["group_dims"] is not None and len(set(model["encoder"]["group_dims"])) > 1:
            raise ValueError("model.predictor.type parts_mlp needs equal group_dims")
        parts = model["predictor"]["parts"]
        if parts["actions"] not in ("own", "all"):
            raise ValueError("model.predictor.parts.actions must be own or all")
        for name in ("action_embedding", "message", "code"):
            _positive_int(parts[name], f"model.predictor.parts.{name}")
    _positive_int(model["predictor"]["gru_hidden"], "model.predictor.gru_hidden")
    _positive_int(model["predictor"]["ensemble_members"], "model.predictor.ensemble_members")
    _positive_int(model["predictor"]["moe_experts"], "model.predictor.moe_experts")
    encoder = model["encoder"]
    if encoder["type"] not in ("tcn", "parts", "hybrid"):
        raise ValueError("model.encoder.type must be tcn, parts or hybrid")
    if encoder["type"] == "hybrid" and not 0 < int(encoder["global_dim"]) < int(model["latent_dim"]):
        raise ValueError("model.encoder.global_dim must lie strictly between 0 and model.latent_dim")
    if encoder["group_dims"] is not None:
        if encoder["type"] == "tcn" or (encoder["type"] == "parts" and encoder["readout"] != "split"):
            raise ValueError("model.encoder.group_dims needs the split readout (parts) or the hybrid encoder")
        part_latent = int(model["latent_dim"]) - (int(encoder["global_dim"]) if encoder["type"] == "hybrid" else 0)
        if sum(int(d) for d in encoder["group_dims"]) != part_latent:
            raise ValueError(f"model.encoder.group_dims must sum to {part_latent}")
    if encoder["type"] in ("parts", "hybrid"):
        for name in ("token_dim", "time_tokens", "token_stride", "layers", "heads", "mlp_ratio"):
            _positive_int(encoder[name], f"model.encoder.{name}")
        if encoder["payload_tokens"] < 0:
            raise ValueError("model.encoder.payload_tokens must be >= 0")
        if encoder["token_dim"] % encoder["heads"]:
            raise ValueError("model.encoder.token_dim must be divisible by model.encoder.heads")
        if encoder["mask"] not in ("alternate", "chain", "full"):
            raise ValueError("model.encoder.mask must be alternate, chain or full")
        if encoder["readout"] not in ("pooled", "split"):
            raise ValueError("model.encoder.readout must be pooled or split")
        if encoder["token_stride"] * (encoder["time_tokens"] - 1) >= data["history"]:
            raise ValueError("model.encoder time_tokens x token_stride must fit inside data.history")
        if not isinstance(encoder["readout_skip"], bool):
            raise ValueError("model.encoder.readout_skip must be true or false")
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
    if not isinstance(sigreg["per_group"], bool):
        raise ValueError("pretrain.sigreg.per_group must be true or false")
    anchor = config["pretrain"]["state_anchor"]["weight"]
    if anchor < 0:
        raise ValueError("pretrain.state_anchor.weight must be non-negative")
    if anchor > 0 and not model["anchor_head"]:
        raise ValueError("pretrain.state_anchor.weight > 0 needs model.anchor_head: true")
    dropout = model["history_dropout"]
    if not 0.0 <= float(dropout["p"]) < 1.0:
        raise ValueError("model.history_dropout.p must be in [0, 1)")
    if float(dropout["p"]) > 0 and not 1 <= int(dropout["keep"]) < int(config["data"]["history"]):
        raise ValueError("model.history_dropout.keep must be at least 1 and below data.history")
    first_anchor = config["data"]["first_anchor"]
    if first_anchor is not None and not 1 <= int(first_anchor) <= int(config["data"]["history"]):
        raise ValueError("data.first_anchor must be null or between 1 and data.history")
    if not isinstance(config["data"]["pad_short_branch_history"], bool):
        raise ValueError("data.pad_short_branch_history must be true or false")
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
    return REPOSITORY_ROOT / "runs" / str(config["name"])


def save_config(config: Mapping[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(dict(config), sort_keys=False))
