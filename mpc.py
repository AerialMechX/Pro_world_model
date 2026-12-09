from __future__ import annotations
import argparse
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any
import numpy as np
import torch
from torch import nn
import yaml

ROOT = Path(__file__).resolve().parent

DEFAULT_RUN = ROOT / "runs/jepa"

SHEET = Path(os.environ.get("JEPA_GAZEBO_PARAMS", ROOT / "configs/vehicle.json"))

DEFAULT_HARDWARE = "configs/hardware/tarot_real.yaml"

P, V, Q, W, J, JD, F = slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 13), slice(13, 15), slice(15, 17), 17

STATE_SIZE = 18

ACTION_NAMES = ["body_rate_command_x", "body_rate_command_y", "body_rate_command_z", "collective_thrust_command",
                "joint_1_command", "joint_2_command", "gripper_command"]

@dataclass
class MPCConfig:
    dt: float = 0.01
    horizon: int = 40
    replan_steps: int = 4
    candidates: int = 96
    iterations: int = 2
    knots: int = 6
    elite_fraction: float = 0.15
    mass: float = 2.651
    rate_tau: tuple = (0.07, 0.07, 0.10)
    thrust_tau: float = 0.035
    joint_tau: float = 0.12
    command_delay_steps: int = 1
    rate_limit: tuple = (3.0, 3.0, 1.5)
    thrust_limits: tuple = (5.0, 65.0)
    joint_lower: tuple = (0.0, -2.1804)
    joint_upper: tuple = (1.3097, 1.9353)
    command_slew: tuple = (18.0, 18.0, 12.0, 180.0, 1.0, 1.0)
    noise: tuple = (0.28, 0.28, 0.16, 2.0, 0.03, 0.03)
    position_weight: float = 30.0
    velocity_weight: float = 5.0
    yaw_weight: float = 2.0
    ee_weight: float = 35.0
    joint_weight: float = 0.5
    command_weight: float = 0.025
    slew_weight: float = 2.0
    terminal_weight: float = 3.0
    max_tilt_deg: float = 45.0
    max_position_error: float = 1.3
    min_ee_height: float = 0.12
    joint_velocity_limit: float = 2.5
    max_input_age_s: float = 0.15
    age_std_floor_s: float = 0.01
    max_normalized_input: float = 30.0
    residual_gain: float = 1.0
    cuda_graphs: bool = True
    compile_rollout: bool = False

    compile_mode: str = "default"

    precompute_coefficients: bool = False

    learned_device: str | None = None

    learned_backend: str = "torch"

    acados_cond_n: int = 0

    acados_limit_stride: int = 1

    freeze_arm: bool = False

    vertical_weight_scale: float = 1.0
    thrust_slew_scale: float = 1.0
    seed: int = 17

    max_horizontal_speed: float = math.inf
    max_up_speed: float = math.inf
    max_down_speed: float = math.inf
    max_horizontal_acceleration: float = math.inf
    state_rate_limit: tuple = (math.inf, math.inf, math.inf)
    envelope: str = ""
    optimizer: str = "cem"
    temperature: float = 0.1
    uncertainty_weight: float = 0.0

    constraint_grace_steps: int = 0

    recovery: bool = False

    vehicle: str = ""

    solver: str = "sampling"

    solve_delay_steps: int = 0

    acados_iterations: int = 1

    disturbance_tau_s: float = 0.0
    disturbance_limit: float = 3.0      # |estimate| bound per axis, m/s^2

    disturbance_arm_acceleration: str = "model"

    def validate(self):
        if not math.isclose(self.dt, .01):
            raise ValueError("the trained world model requires a 10 ms tick")
        for key in ("horizon", "replan_steps", "candidates", "iterations", "knots"):
            value = getattr(self, key)
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.candidates < 8 or not 2 <= self.knots <= self.horizon:
            raise ValueError("need at least 8 candidates and 2..horizon knots")
        if not 0 < self.elite_fraction < 1 or not 0 <= self.residual_gain <= 1:
            raise ValueError("invalid elite fraction or residual gain")
        if not 0 <= self.command_delay_steps < self.horizon or self.replan_steps > self.horizon:
            raise ValueError("invalid command delay or replanning interval")
        if self.mass <= 0 or self.thrust_tau <= 0 or self.joint_tau <= 0:
            raise ValueError("mass and response time constants must be positive")
        for key in ("max_input_age_s", "age_std_floor_s", "max_normalized_input", "joint_velocity_limit", "max_position_error"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if self.compile_mode not in ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs",
                                     "cuda_graph"):
            raise ValueError("compile_mode must be a torch.compile mode or cuda_graph")
        if not (math.isfinite(self.disturbance_tau_s) and self.disturbance_tau_s >= 0
                and math.isfinite(self.disturbance_limit) and self.disturbance_limit > 0):
            raise ValueError("disturbance_tau_s must be >= 0 and disturbance_limit positive")
        if self.disturbance_arm_acceleration not in ("model", "measured"):
            raise ValueError("disturbance_arm_acceleration must be model or measured")
        if isinstance(self.acados_iterations, bool) or int(self.acados_iterations) != self.acados_iterations \
                or self.acados_iterations < 1:
            raise ValueError("acados_iterations must be a positive integer")
        if not 0 < self.max_tilt_deg < 90 or not math.isfinite(self.min_ee_height):
            raise ValueError("invalid tilt or clearance constraint")
        for key in ("position_weight", "velocity_weight", "yaw_weight", "ee_weight", "joint_weight",
                    "command_weight", "slew_weight", "terminal_weight"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        for key, n in (("rate_tau", 3), ("rate_limit", 3), ("command_slew", 6), ("noise", 6)):
            x = np.asarray(getattr(self, key))
            if x.shape != (n,) or not np.isfinite(x).all() or np.any(x <= 0):
                raise ValueError(f"invalid {key}")
        for lo, hi in ((self.joint_lower, self.joint_upper), ([self.thrust_limits[0]], [self.thrust_limits[1]])):
            if not np.all(np.asarray(lo) < np.asarray(hi)):
                raise ValueError("lower limits must be smaller than upper limits")
        limits = (self.max_horizontal_speed, self.max_up_speed, self.max_down_speed,
                  self.max_horizontal_acceleration, *self.state_rate_limit)
        if len(self.state_rate_limit) != 3 or any(math.isnan(x) or x <= 0 for x in limits):
            raise ValueError("speed, acceleration and predicted-rate limits must be positive")
        if self.optimizer not in ("cem", "mppi"):
            raise ValueError("optimizer must be cem or mppi")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not math.isfinite(self.uncertainty_weight) or self.uncertainty_weight < 0:
            raise ValueError("uncertainty_weight must be finite and nonnegative")
        if isinstance(self.constraint_grace_steps, bool) or int(self.constraint_grace_steps) != self.constraint_grace_steps \
                or not 0 <= self.constraint_grace_steps < self.horizon:
            raise ValueError("constraint_grace_steps must be an integer in [0, horizon)")
        if self.solver not in ("sampling", "acados", "acados_block"):
            raise ValueError("solver must be sampling, acados or acados_block")
        if self.learned_backend not in ("torch", "numba"):
            raise ValueError("learned_backend must be torch or numba")
        if self.learned_backend == "numba" and self.learned_device not in (None, "cpu"):
            raise ValueError("learned_backend numba runs on the CPU (learned_device must be unset or cpu)")
        if isinstance(self.acados_cond_n, bool) or int(self.acados_cond_n) != self.acados_cond_n or self.acados_cond_n < 0:
            raise ValueError("acados_cond_n must be a nonnegative integer")
        if isinstance(self.acados_limit_stride, bool) or int(self.acados_limit_stride) != self.acados_limit_stride \
                or not 1 <= self.acados_limit_stride <= self.replan_steps:
            raise ValueError("acados_limit_stride must be an integer in [1, replan_steps]")
        if not (math.isfinite(self.vertical_weight_scale) and self.vertical_weight_scale > 0
                and math.isfinite(self.thrust_slew_scale) and self.thrust_slew_scale > 0):
            raise ValueError("vertical_weight_scale and thrust_slew_scale must be positive")
        if (self.vertical_weight_scale != 1 or self.thrust_slew_scale != 1) and self.solver not in ("acados", "acados_block"):
            raise ValueError("vertical_weight_scale / thrust_slew_scale need solver acados or acados_block")
        if self.freeze_arm and self.solver not in ("acados", "acados_block"):
            raise ValueError("freeze_arm needs solver acados or acados_block")
        if isinstance(self.solve_delay_steps, bool) or int(self.solve_delay_steps) != self.solve_delay_steps \
                or not 0 <= self.solve_delay_steps < self.horizon:
            raise ValueError("solve_delay_steps must be an integer in [0, horizon)")

ENVELOPE_FIELDS = ("rate_limit", "thrust_limits", "joint_lower", "joint_upper", "joint_velocity_limit",
                   "max_tilt_deg", "max_horizontal_speed", "max_up_speed", "max_down_speed",
                   "max_horizontal_acceleration", "state_rate_limit")

def apply_envelope(data: dict, root: Path = ROOT) -> dict:
    'Fill the limit settings from the named flight envelope (single source of limits).'
    from datagen.envelope import load_envelope
    duplicated = sorted(set(data) & set(ENVELOPE_FIELDS))
    if duplicated:
        raise ValueError(f"limits {duplicated} come from the envelope; remove them from the MPC config")
    path = Path(data["envelope"])
    envelope = load_envelope(path if path.is_absolute() else root / path)
    o, f = envelope.operating, envelope.firmware
    return {**data, "rate_limit": o.body_rate_max_radps, "thrust_limits": o.thrust_limits_n,
            "joint_lower": o.joint_lower_rad, "joint_upper": o.joint_upper_rad,
            "joint_velocity_limit": min(o.joint_speed_max_radps), "max_tilt_deg": o.max_tilt_deg,
            "max_horizontal_speed": o.max_horizontal_speed_mps, "max_up_speed": o.max_up_speed_mps,
            "max_down_speed": o.max_down_speed_mps,
            "max_horizontal_acceleration": o.max_horizontal_acceleration_mps2,
            "state_rate_limit": f.body_rate_max_radps}

def read_config(path: Path | None = None) -> MPCConfig:
    data = yaml.safe_load(path.read_text()) if path else {}
    unknown = set(data or {}) - {f.name for f in fields(MPCConfig)}
    if unknown:
        raise ValueError(f"unknown MPC settings: {sorted(unknown)}")
    if (data or {}).get("envelope"):
        data = apply_envelope(data)
    config = MPCConfig(**(data or {}))
    config.validate()
    return config

def vehicle_path(config: MPCConfig) -> Path:
    if not config.vehicle:
        return SHEET
    path = Path(config.vehicle)
    return path if path.is_absolute() else ROOT / path

def load_vehicle(config: MPCConfig) -> tuple[dict, Path]:
    'The vehicle sheet and the hardware configuration of the plant it describes.'
    path = vehicle_path(config)
    sheet = json.loads(path.read_text())
    total = float(sheet["propulsion"]["total_mass"])
    if not math.isclose(total, config.mass, rel_tol=5e-3):
        raise ValueError(f"MPC mass {config.mass} kg is not the vehicle's {total:.3f} kg ({path}); "
                         "use that vehicle's MPC config")
    return sheet, ROOT / sheet.get("hardware_config", DEFAULT_HARDWARE)

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def same_world_origin(actual: dict, expected: dict) -> bool:

    keys = ("sha256", "step", "age_std_floor_s")
    return all(key in actual and key in expected and actual[key] == expected[key] for key in keys)

def qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return torch.cat((aw * bw - (av * bv).sum(-1, keepdim=True), aw * bv + bw * av + torch.cross(av, bv, dim=-1)), -1)

def rotate(q: torch.Tensor, v: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    xyz = -q[..., 1:] if inverse else q[..., 1:]
    uv = 2 * torch.cross(xyz, v, dim=-1)
    return v + q[..., :1] * uv + torch.cross(xyz, uv, dim=-1)

def qstep(q: torch.Tensor, rate: torch.Tensor, dt: float) -> torch.Tensor:
    half = rate * (dt * .5)
    angle = torch.linalg.vector_norm(half, dim=-1, keepdim=True)
    dq = torch.cat((torch.cos(angle), half * torch.sinc(angle / math.pi)), -1)
    result = qmul(q, dq)
    return result / torch.linalg.vector_norm(result, dim=-1, keepdim=True).clamp_min(1e-8)

def yaw(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

def pitch(vector: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotate a fixed link-frame vector about +y (positive angles turn +x toward -z)."""
    x, y, z = (float(v) for v in vector)
    c, s = torch.cos(angle), torch.sin(angle)
    return torch.stack((x * c + z * s, torch.full_like(angle, y), -x * s + z * c), -1)

def arm_position(joints: torch.Tensor, sheet: dict) -> torch.Tensor:
    """End-effector origin (the grasp centre), not gripper contact point, in body FLU.

    Two pitch joints with level joint frames: shoulder + R(q1) (elbow + R(q2) end_effector).
    """
    q1, q2 = joints.unbind(-1)
    a = sheet["arm"]
    offset = torch.as_tensor(a["shoulder_position"], device=joints.device, dtype=joints.dtype)
    return pitch(a["elbow_position"], q1) + pitch(a["end_effector_position"], q1 + q2) + offset

def end_effector(states: torch.Tensor, sheet: dict) -> torch.Tensor:
    return states[..., P] + rotate(states[..., Q], arm_position(states[..., J], sheet))

def envelope_violations(states: torch.Tensor, config: "MPCConfig") -> torch.Tensor:
    'Nonnegative excess over the speed, acceleration and body-rate limits, per predicted step.'
    velocity = states[..., V]
    window = min(max(1, int(round(.1 / config.dt))), velocity.shape[-2])
    before = torch.cat((velocity[..., :1, :].expand(*velocity.shape[:-2], window, 3), velocity[..., :-window, :]), -2)
    acceleration = (velocity - before) / (window * config.dt)

    rate_excess = torch.stack([torch.relu(states[..., W][..., i].abs() - limit)
                               for i, limit in enumerate(config.state_rate_limit)], -1)
    return torch.cat((
        torch.relu(velocity[..., :2].norm(dim=-1) - config.max_horizontal_speed)[..., None],
        torch.relu(velocity[..., 2] - config.max_up_speed)[..., None],
        torch.relu(-velocity[..., 2] - config.max_down_speed)[..., None],
        torch.relu(acceleration[..., :2].norm(dim=-1) - config.max_horizontal_acceleration)[..., None],
        rate_excess), -1)

def constraint_excess(states: torch.Tensor, config: "MPCConfig", sheet: dict, reference_position: torch.Tensor,
                      lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    'Summed excess over every predicted-state limit after the grace steps; zero means feasible.'
    s = states[..., config.constraint_grace_steps:, :]
    up = 1 - 2 * (s[..., 7] ** 2 + s[..., 8] ** 2)
    error = (s[..., P] - reference_position[..., config.constraint_grace_steps:, :]).norm(dim=-1)
    parts = (torch.relu(math.cos(math.radians(config.max_tilt_deg)) - up).sum(-1),
             torch.relu(error - config.max_position_error).sum(-1),
             torch.relu(config.min_ee_height - end_effector(s, sheet)[..., 2]).sum(-1),
             torch.relu(lower - s[..., J]).sum((-1, -2)) + torch.relu(s[..., J] - upper).sum((-1, -2)),
             torch.relu(s[..., JD].abs() - config.joint_velocity_limit).sum((-1, -2)),
             envelope_violations(s, config).sum((-1, -2)))
    total = sum(parts)
    return torch.where(torch.isfinite(states).all(dim=(-1, -2)), total, torch.full_like(total, float("inf")))

class WorldContext:
    'Frozen JEPA checkpoint with a versioned sensor-age scaling adapter.'
    def __init__(self, run: Path, config: MPCConfig, device: str = "cpu"):
        from JEPA.models import LatentWorldModel
        self.path = run / "checkpoints/pretrain_best.pt"
        self.meta = torch.load(self.path, map_location="cpu", weights_only=False)
        self.device = torch.device(device)
        self.names = list(self.meta["observation_names"])
        self.action_names = list(self.meta["action_names"])
        if self.action_names != ACTION_NAMES:
            raise ValueError("MPC requires a body-rate/thrust JEPA checkpoint")
        self.history = int(self.meta["history"])
        self.model = LatentWorldModel(len(self.names), 7, self.meta["config"]["model"], self.history)
        self.model.load_state_dict(self.meta["model"])
        self.model.to(self.device).eval().requires_grad_(False)
        self.stats = {k: torch.as_tensor(v, dtype=torch.float32, device=self.device)
                      for k, v in self.meta["normalizer"].items()}
        self.age_columns = [i for i, n in enumerate(self.names) if n.endswith("_sample_age_s")]
        self.stats["observation_std"] = self.stats["observation_std"].clone()
        self.stats["observation_std"][self.age_columns] = self.stats["observation_std"][self.age_columns].clamp_min(config.age_std_floor_s)
        self.origin = {"path": str(self.path.resolve()), "sha256": sha256(self.path), "step": self.meta["step"],
                       "age_std_floor_s": config.age_std_floor_s}

    def normalized_actions(self, actions):
        return (actions - self.stats["action_mean"]) / self.stats["action_std"]

    @torch.no_grad()
    def encode(self, observations, actions):
        x = (observations - self.stats["observation_mean"]) / self.stats["observation_std"]
        return self.model.context(x, self.normalized_actions(actions))

    def roll(self, z, actions):
        return self.model.predictor.rollout(z, self.normalized_actions(actions))

    def compile(self, mode: str = "default"):
        """Fuse the encoder's per-operation overhead with torch.compile; same outputs (mpc_acados.py)."""
        if not getattr(self, "compiled", False):
            compiled = torch.compile(self.encode, fullgraph=True, dynamic=False, mode=mode)

            self.encode = (lambda *x: compiled(*x).clone()) if mode == "reduce-overhead" else compiled
            self.compiled = True

class PhysicalCorrection(nn.Module):
    'Residual future rates, specific force and joints on a nominal rollout.'
    def __init__(self, latent_dim=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * latent_dim + 7 + 9 + 1, 96), nn.SiLU(),
                                 nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 8))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("bounds", torch.tensor([1., 1., .7, 3., 3., 3., .35, .35]))

    def forward(self, z0, future_z, normalized_actions, initial_features, seconds):
        B, H = future_z.shape[:2]
        z = z0[:, None].expand(-1, H, -1)
        x = torch.cat((z, future_z - z, normalized_actions,
                       initial_features[:, None].expand(-1, H, -1), seconds.expand(B, -1, -1)), -1)
        return torch.tanh(self.net(x)) * self.bounds * (seconds / .1).clamp(max=1.)

class Dynamics:
    def __init__(self, config: MPCConfig, sheet: dict, device="cpu", world: WorldContext | None = None,
                 correction: PhysicalCorrection | None = None):
        self.c, self.sheet, self.world, self.head = config, sheet, world, correction
        self.device = torch.device(device)
        self.seconds = torch.arange(1, config.horizon + 1, device=self.device, dtype=torch.float32)[None, :, None] * config.dt
        self._response = {}
        self.joint_lower = torch.tensor(config.joint_lower, device=self.device)
        self.joint_upper = torch.tensor(config.joint_upper, device=self.device)
        self.gravity = torch.tensor([0., 0., -9.81], device=self.device)
        for name, tau in (("rates", config.rate_tau), ("thrust", (config.thrust_tau,)), ("joints", (config.joint_tau,))):
            decay = torch.exp(-config.dt / torch.as_tensor(tau, device=self.device, dtype=torch.float32))
            row = torch.arange(config.horizon, device=self.device)
            lag = row[:, None] - row[None, :]
            kernel = (1 - decay) * decay ** lag.clamp_min(0)[..., None] * (lag >= 0)[..., None]
            initial = decay ** (row[:, None] + 1)
            self._response[name] = kernel, initial

    def filtered(self, initial, commands, name):
        kernel, decay = self._response[name]
        return torch.einsum("hkd,bkd->bhd", kernel, commands) + initial[:, None] * decay

    def nominal(self, state, actions, previous):
        delay = self.c.command_delay_steps
        delayed = torch.cat((previous[:, None].expand(-1, delay, -1), actions[:, :self.c.horizon-delay]), 1) if delay else actions
        rates = self.filtered(state[:, W], delayed[..., :3], "rates")
        thrust = self.filtered(state[:, F:F+1], delayed[..., 3:4], "thrust")
        joints = self.filtered(state[:, J], delayed[..., 4:6], "joints")

        nominal_v0 = (delayed[:, 0, 4:6] - state[:, J]) / self.c.joint_tau
        joints = joints + (state[:, JD] - nominal_v0)[:, None] * self.seconds * torch.exp(-self.seconds / self.c.joint_tau)
        joints = torch.maximum(torch.minimum(joints, self.joint_upper), self.joint_lower)
        return rates, thrust, joints

    @staticmethod
    def features(state):
        return torch.cat((state[:, W], rotate(state[:, Q], state[:, V], inverse=True), state[:, J], state[:, F:F+1] / 30.), -1)

    def response(self, state, actions, previous, z0=None, gain=None):
        rates, thrust, joints = self.nominal(state, actions, previous)
        correction = torch.zeros((*actions.shape[:2], 8), device=actions.device)
        if self.head is not None:
            seven = torch.cat((actions, actions.new_full((*actions.shape[:2], 1), -1.)), -1)
            future = self.world.roll(z0, seven)
            correction = self.head(z0, future, self.world.normalized_actions(seven), self.features(state), self.seconds)
            correction = correction * (self.c.residual_gain if gain is None else gain)
        return rates + correction[..., :3], thrust, joints + correction[..., 6:8], correction[..., 3:6]

    def rollout(self, state, actions, previous, z0=None, gain=None):
        rates, thrust, joints, residual_acc = self.response(state, actions, previous, z0, gain)
        p, v, q, w = state[:, P], state[:, V], state[:, Q], state[:, W]
        poses, velocities, attitudes = [], [], []
        gravity = self.gravity
        specific = torch.cat((torch.zeros_like(thrust).expand(-1, -1, 2), thrust / self.c.mass), -1) + residual_acc

        for k in range(self.c.horizon):
            next_q = qstep(q, .5 * (w + rates[:, k]), self.c.dt)
            midpoint_q = (q + next_q)
            midpoint_q = midpoint_q / torch.linalg.vector_norm(midpoint_q, dim=-1, keepdim=True).clamp_min(1e-8)
            acceleration = rotate(midpoint_q, specific[:, k]) + gravity
            p = p + v * self.c.dt + .5 * acceleration * self.c.dt ** 2
            v = v + acceleration * self.c.dt
            q, w = next_q, rates[:, k]
            poses.append(p); velocities.append(v); attitudes.append(q)
        joint_velocity = torch.diff(torch.cat((state[:, None, J], joints), 1), dim=1) / self.c.dt
        return torch.cat((torch.stack(poses, 1), torch.stack(velocities, 1), torch.stack(attitudes, 1),
                          rates, joints, joint_velocity, thrust), -1)

class EnsembleLinear(nn.Module):
    """One independent linear layer per ensemble member: (M, B, in) -> (M, B, out)."""
    def __init__(self, members: int, inputs: int, outputs: int, zero: bool = False):
        super().__init__()
        bound = 1 / math.sqrt(inputs)
        self.weight = nn.Parameter(torch.empty(members, inputs, outputs).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(members, 1, outputs).uniform_(-bound, bound))
        if zero:
            nn.init.zeros_(self.weight)
            nn.init.zeros_(self.bias)

    def forward(self, x):
        return torch.baddbmm(self.bias, x, self.weight)

class WholeBodyProber(nn.Module):
    'Ensemble of physics-structured readouts of action-conditioned JEPA latents.'
    FEATURES = 13
    COEFFICIENTS = 30   # A 3, B 6, C 6, r_w 3, D 6, r_f 3, r_q 2, k_T 1

    def __init__(self, config: MPCConfig, latent_dim: int = 64, members: int = 4, hidden: int = 96,
                 joint_delay_steps: int = 1, joint_frequency: float = 22., joint_damping: float = .9,
                 use_latent: bool = True):
        super().__init__()
        self.members, self.joint_delay, self.delay = int(members), int(joint_delay_steps), int(config.command_delay_steps)

        self.use_latent = bool(use_latent)
        self.dt, self.mass = float(config.dt), float(config.mass)
        inputs = latent_dim + self.FEATURES + 6 + 1
        self.net = nn.Sequential(EnsembleLinear(members, inputs, hidden), nn.SiLU(),
                                 EnsembleLinear(members, hidden, hidden), nn.SiLU(),
                                 EnsembleLinear(members, hidden, self.COEFFICIENTS, zero=True))
        self.register_buffer("bounds", torch.tensor([10.] * 3 + [2.] * 6 + [20.] * 6 + [20.] * 3 + [.3] * 6
                                                    + [3.] * 3 + [40.] * 2 + [.2]))
        self.register_buffer("joint_lower", torch.tensor(config.joint_lower, dtype=torch.float32))
        self.register_buffer("joint_upper", torch.tensor(config.joint_upper, dtype=torch.float32))
        self.register_buffer("gravity", torch.tensor([0., 0., -9.81]))
        repeat = lambda values: torch.log(torch.tensor(values, dtype=torch.float32)).repeat(members, 1)
        self.log_rate_tau = nn.Parameter(repeat(config.rate_tau))
        self.log_thrust_tau = nn.Parameter(repeat([config.thrust_tau]))
        self.log_joint_frequency = nn.Parameter(repeat([joint_frequency] * 2))
        self.log_joint_damping = nn.Parameter(repeat([joint_damping] * 2))

    def settings(self) -> dict:
        return {"members": self.members, "hidden": self.net[0].weight.shape[2], "latent_dim": self.net[0].weight.shape[1]
                - self.FEATURES - 7, "joint_delay_steps": self.joint_delay, "use_latent": self.use_latent}

    def _members(self, x: torch.Tensor, dims: int) -> torch.Tensor:
        """Shared inputs (no member axis) are broadcast to every member."""
        return x.unsqueeze(0).expand(self.members, *x.shape) if x.dim() == dims else x

    @staticmethod
    def _delayed(commands, previous, delay):
        if not delay:
            return commands
        return torch.cat((previous.unsqueeze(-2).expand(*previous.shape[:-1], delay, previous.shape[-1]),
                          commands[..., :commands.shape[-2] - delay, :]), -2)

    def forward(self, state, actions, previous, future_z, normalized, coefficients: bool = False):
        'state (N,18), actions (N,H,6), previous (N,6), future_z (N,H,D), normalized (N,H,6).'
        state, actions, previous = self._members(state, 2), self._members(actions, 3), self._members(previous, 2)
        future_z, normalized = self._members(future_z, 3), self._members(normalized, 3)
        if not self.use_latent:
            future_z = torch.zeros_like(future_z)
        M, N, H = actions.shape[:3]
        dt = self.dt
        rate_command = self._delayed(actions[..., :4], previous[..., :4], self.delay)
        joint_command = self._delayed(actions[..., 4:6], previous[..., 4:6], self.joint_delay)
        p, v, q, w = state[..., P], state[..., V], state[..., Q], state[..., W]
        j, jd, thrust = state[..., J], state[..., JD], state[..., F:F + 1]
        j0 = j
        tau = torch.exp(self.log_rate_tau)[:, None]
        alpha = 1 - torch.exp(-dt / torch.exp(self.log_thrust_tau))[:, None]
        wn = torch.exp(self.log_joint_frequency)[:, None]
        zeta = torch.exp(self.log_joint_damping)[:, None]
        outputs, used = [], []
        for k in range(H):
            body_velocity = rotate(q, v, inverse=True)
            features = torch.cat((torch.sin(j), torch.cos(j), jd / 2, w, body_velocity / 2, thrust / 30.), -1)
            x = torch.cat((future_z[:, :, k], features, normalized[:, :, k], features.new_full((M, N, 1), k / H)), -1)
            c = torch.tanh(self.net(x)) * self.bounds
            used.append(c)
            A, B, C, r_w = c[..., 0:3], c[..., 3:9].unflatten(-1, (3, 2)), c[..., 9:15].unflatten(-1, (3, 2)), c[..., 15:18]
            D, r_f, r_q, k_t = c[..., 18:24].unflatten(-1, (3, 2)), c[..., 24:27], c[..., 27:29], c[..., 29:30]
            qdd = wn ** 2 * (joint_command[:, :, k] - j) - 2 * zeta * wn * jd + r_q
            next_jd = jd + qdd * dt
            next_j = torch.maximum(torch.minimum(j + next_jd * dt, self.joint_upper), self.joint_lower)
            next_jd = (next_j - j) / dt
            error = rate_command[:, :, k, :3] - w
            wdot = (error / tau + A * error + (B @ qdd[..., None]).squeeze(-1)
                    + (C @ (j - j0)[..., None]).squeeze(-1) + r_w)
            next_w = w + wdot * dt
            next_thrust = thrust + (rate_command[:, :, k, 3:4] - thrust) * alpha
            force = (torch.cat((torch.zeros_like(r_f[..., :2]), (1 + k_t) * next_thrust / self.mass), -1)
                     + (D @ qdd[..., None]).squeeze(-1) + r_f)
            next_q = qstep(q, .5 * (w + next_w), dt)
            midpoint = q + next_q
            midpoint = midpoint / torch.linalg.vector_norm(midpoint, dim=-1, keepdim=True).clamp_min(1e-8)
            acceleration = rotate(midpoint, force) + self.gravity
            p = p + v * dt + .5 * acceleration * dt ** 2
            v = v + acceleration * dt
            q, w, j, jd, thrust = next_q, next_w, next_j, next_jd, next_thrust
            outputs.append(torch.cat((p, v, q, w, j, jd, thrust), -1))
        return (torch.stack(outputs, 2), torch.stack(used, 2)) if coefficients else torch.stack(outputs, 2)

class WholeBodyDynamics:
    'MPC rollout contract for a frozen JEPA world and a WholeBodyProber ensemble.'
    def __init__(self, config: MPCConfig, world: WorldContext, prober: WholeBodyProber):
        self.c, self.world, self.head = config, world, prober
        self.members = prober.members

    def rollout(self, state, actions, previous, z0=None, gain=None):
        seven = torch.cat((actions, actions.new_full((*actions.shape[:2], 1), -1.)), -1)
        future = self.world.roll(z0, seven)
        return self.head(state, actions, previous, future, self.world.normalized_actions(seven)[..., :6])

class MPC:
    def __init__(self, config: MPCConfig, sheet: dict, world: WorldContext | None = None,
                 correction: PhysicalCorrection | None = None, device="cpu", dynamics=None):
        config.validate()
        self.c, self.sheet, self.world = config, sheet, world
        self.device = torch.device(device)
        self.sheet = {**sheet, "arm": {**sheet["arm"], "shoulder_position": torch.tensor(sheet["arm"]["shoulder_position"], device=self.device)}}

        self.dynamics = dynamics if dynamics is not None else Dynamics(config, sheet, device, world, correction)
        self.model = ("nominal" if self.dynamics.head is None
                      else "wholebody" if isinstance(self.dynamics, WholeBodyDynamics) else "jepa")

        self.evaluate = (torch.compile(self._evaluate, fullgraph=True, dynamic=False) if config.compile_rollout
                         else self._evaluate)
        self.generator = torch.Generator(device=self.device).manual_seed(config.seed)
        self.last_plan = None
        self.population = None
        self._graph = None
        self.lower = torch.tensor([-x for x in config.rate_limit] + [config.thrust_limits[0], *config.joint_lower], device=self.device)
        self.upper = torch.tensor([*config.rate_limit, config.thrust_limits[1], *config.joint_upper], device=self.device)
        self.slew = torch.tensor(config.command_slew, device=self.device) * config.dt
        self.scale = torch.tensor([1., 1., .5, 10., .5, .5], device=self.device)

    def reset(self):
        self.last_plan = None

    def bound(self, actions, previous):
        out, before = [], previous
        for k in range(0, self.c.horizon, self.c.replan_steps):
            current = torch.maximum(torch.minimum(actions[:, k], self.upper), self.lower)
            slew = self.slew * self.c.replan_steps
            current = before + torch.maximum(torch.minimum(current - before, slew), -slew)
            current = torch.maximum(torch.minimum(current, self.upper), self.lower)
            out.append(current[:, None].expand(-1, min(self.c.replan_steps, self.c.horizon-k), -1))
            before = current
        return torch.cat(out, 1)

    def score(self, predictions, candidates, reference, previous):
        'Cost of each candidate; an ensemble must be feasible under every member.'
        if predictions.dim() == 3:
            costs, feasible = self.cost(predictions, candidates, reference, previous)
            return predictions, costs, feasible
        members, count = predictions.shape[:2]
        flat = predictions.reshape(members * count, *predictions.shape[2:])
        costs, feasible = self.cost(flat, candidates.repeat(members, 1, 1), reference, previous.repeat(members, 1))
        feasible = feasible.reshape(members, count).all(0)
        spread = end_effector(predictions, self.sheet).std(0).square().sum(-1).mean(-1)
        self.excess = self.excess.reshape(members, count).mean(0)
        self.raw_cost = self.raw_cost.reshape(members, count).mean(0) + self.c.uncertainty_weight * spread
        total = costs.reshape(members, count).mean(0) + self.c.uncertainty_weight * spread
        return predictions.mean(0), total.masked_fill(~feasible, float("inf")), feasible

    def _evaluate(self, state, candidates, previous, reference, latent):
        predictions = self.dynamics.rollout(state, candidates, previous, latent)
        predictions, costs, feasible = self.score(predictions, candidates, reference, previous)
        return predictions, costs, feasible, self.excess, self.raw_cost

    def predict_cost(self, state, candidates, previous, reference, latent):
        'Predicted states, costs and feasibility of a population; sets ``excess`` and ``raw_cost``.'
        inputs = (state, candidates, previous, reference, latent)
        if self.device.type != "cuda" or not self.c.cuda_graphs:
            *outputs, self.excess, self.raw_cost = self.evaluate(*inputs)
            return tuple(outputs)
        if self._graph is None:
            self._static = [x.clone().contiguous() if x is not None else None for x in inputs]
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.evaluate(*self._static)
            torch.cuda.current_stream().wait_stream(stream)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._graph_outputs = self.evaluate(*self._static)
        for destination, source in zip(self._static, inputs):
            if destination is not None:
                destination.copy_(source)
        self._graph.replay()
        *outputs, self.excess, self.raw_cost = self._graph_outputs
        return tuple(outputs)

    def seed_plan(self, state, reference, previous):
        from datagen.teacher import teacher_commands

        s = state.detach().cpu().numpy()
        ref = reference.detach().cpu().numpy()
        elapsed = np.arange(self.c.horizon)[:, None] * self.c.dt
        rows = np.zeros((self.c.horizon, 24), np.float32)
        rows[:, :3] = s[P] + s[V] * elapsed
        rows[:, 3:6], rows[:, 6:10] = s[V], s[Q]
        rows[:, 10:21] = ref[:, :11]
        command = teacher_commands(rows, np.full(self.c.horizon, self.c.mass))
        initial = torch.tensor(np.column_stack((command, ref[:, 11:13])), device=self.device, dtype=torch.float32)
        return self.bound(initial[None], previous[None])[0]

    def cost(self, states, actions, reference, previous):
        ref = reference[None]
        pos = (states[..., P] - ref[..., :3]).square().sum(-1)
        vel = (states[..., V] - ref[..., 3:6]).square().sum(-1)
        yaw_error = yaw(states[..., Q]) - ref[..., 9]
        yaw_cost = 2 * (1 - torch.cos(yaw_error))
        target_q = torch.stack((torch.cos(ref[..., 9] / 2), torch.zeros_like(ref[..., 9]),
                                torch.zeros_like(ref[..., 9]), torch.sin(ref[..., 9] / 2)), -1)
        target_ee = ref[..., :3] + rotate(target_q, arm_position(ref[..., 11:13], self.sheet))
        ee = end_effector(states, self.sheet)
        ee_error = (ee - target_ee).square().sum(-1)
        joint_error = (states[..., J] - ref[..., 11:13]).square().sum(-1)
        differences = torch.diff(torch.cat((previous[:, None], actions), 1), dim=1) / self.scale
        effort = ((actions[..., :3]) ** 2).sum(-1)
        tracking = (self.c.position_weight * pos + self.c.velocity_weight * vel + self.c.yaw_weight * yaw_cost
                    + self.c.ee_weight * ee_error + self.c.joint_weight * joint_error)
        total = tracking.mean(-1) + self.c.terminal_weight * tracking[:, -1]
        total = total + self.c.command_weight * effort.mean(-1) + self.c.slew_weight * differences.square().sum(-1).mean(-1)
        self.excess = constraint_excess(states, self.c, self.sheet, ref[..., :3], self.lower[4:6], self.upper[4:6])
        feasible = self.excess <= 0
        self.raw_cost = total
        return total.masked_fill(~feasible, float("inf")), feasible

    @torch.no_grad()
    def prepare(self, state, observations, past_actions, reference, encode=True):
        """Checked inputs: (state, reference, past actions, previous command, latent z0), or None and the
        reason for refusing to plan. Raises ValueError on malformed inputs. ``encode=False``: z0 is None."""
        state = torch.as_tensor(state, device=self.device, dtype=torch.float32).clone()
        reference = torch.as_tensor(reference, device=self.device, dtype=torch.float32)
        past = torch.as_tensor(past_actions, device=self.device, dtype=torch.float32)
        obs = torch.as_tensor(observations, device=self.device, dtype=torch.float32)
        if state.shape != (STATE_SIZE,) or reference.shape != (self.c.horizon, 13):
            raise ValueError("MPC needs one 18-value state and horizon x 13 reference preview")
        if not all(torch.isfinite(x).all() for x in (state, reference, past, obs)):
            raise ValueError("nonfinite MPC input")
        if not .9 < torch.linalg.vector_norm(state[Q]).item() < 1.1:
            raise ValueError("invalid attitude quaternion")
        state[Q] /= torch.linalg.vector_norm(state[Q])
        previous = past[-1, :6]
        z0 = None
        if self.dynamics.head is not None:
            if obs.shape != (self.world.history, len(self.world.names)) or past.shape != (self.world.history, 7):
                raise ValueError("history dimensions do not match JEPA")
            if self.world.age_columns and obs[-1, self.world.age_columns].max() > self.c.max_input_age_s:
                return None, {"reason": "stale_observations", "model": self.model}
            normalized = (obs-self.world.stats["observation_mean"])/self.world.stats["observation_std"]
            magnitude = max(float(normalized.abs().max()), float(self.world.normalized_actions(past).abs().max()))
            if magnitude > self.c.max_normalized_input:
                return None, {"reason": "input_outside_training_scale", "model": self.model,
                              "max_normalized_input": magnitude}
            z0 = self.world.encode(obs[None], past[None]) if encode else None
        return (state, reference, past, previous, z0), None

    @torch.no_grad()
    def plan(self, state, observations, past_actions, reference, now=None):
        """``now`` (the caller's clock) is used by the acados planner's disturbance estimate only."""
        started = time.perf_counter()
        prepared, refusal = self.prepare(state, observations, past_actions, reference)
        if prepared is None:
            return None, refusal
        state, reference, past, previous, z0 = prepared
        baseline = self.seed_plan(state, reference, previous)
        if self.last_plan is None:
            centre = baseline
        else:
            n = self.c.replan_steps
            centre = torch.cat((self.last_plan[n:], self.last_plan[-1:].expand(n, -1)))
        N, H = self.c.candidates, self.c.horizon
        batch_state = state[None].expand(N, -1)
        batch_previous = previous[None].expand(N, -1)
        latent = z0.expand(N, -1) if z0 is not None else None
        mean = torch.zeros((self.c.knots, 6), device=self.device)
        std = torch.tensor(self.c.noise, device=self.device).expand(self.c.knots, -1).clone()
        best_cost, best, best_states = float("inf"), None, None
        baseline_cost, feasible_count = None, 0
        to_knots = lambda x: torch.nn.functional.interpolate(x.transpose(1, 2), size=self.c.knots, mode="linear",
                                                             align_corners=True).transpose(1, 2)
        to_horizon = lambda x: torch.nn.functional.interpolate(x.transpose(1, 2), size=H, mode="linear",
                                                               align_corners=True).transpose(1, 2)
        mppi = self.c.optimizer == "mppi"
        recovery = None
        for iteration in range(self.c.iterations):
            samples = mean + std * torch.randn((N, self.c.knots, 6), generator=self.generator, device=self.device)
            deltas = to_horizon(samples)
            candidates = self.bound(centre[None] + deltas, batch_previous)
            candidates[0] = baseline

            candidates[1] = self.bound(centre[None] + (to_horizon(mean[None])[0] if mppi else 0.), previous[None])[0]
            if best is not None:
                candidates[2] = best
            predictions, costs, feasible = self.predict_cost(batch_state, candidates, batch_previous, reference, latent)
            feasible_count += int(feasible.sum())
            if baseline_cost is None:
                baseline_cost = float(costs[0])
            index = int(costs.argmin())
            value = float(costs[index])
            if value < best_cost:
                best_cost, best, best_states = value, candidates[index].clone(), predictions[index].clone()
            self.population = (candidates, costs, feasible)
            eligible = torch.where(feasible)[0]
            if not len(eligible):
                if self.c.recovery:

                    tied = torch.where(self.excess <= self.excess.min() + 1e-9)[0]
                    index = int(tied[torch.argmin(torch.nan_to_num(self.raw_cost[tied], nan=float("inf")))])
                    if recovery is None or float(self.excess[index]) < recovery[0]:
                        recovery = (float(self.excess[index]), candidates[index].clone(), predictions[index].clone())
                break
            if mppi:

                values = costs[eligible]
                spread = (values.median() - values.min()).clamp_min(1e-9) * self.c.temperature
                weights = torch.softmax(-(values - values.min()) / spread, 0)
                mean = (weights[:, None, None] * to_knots(candidates[eligible] - centre)).sum(0)
                continue
            elite_count = min(len(eligible), max(2, int(N * self.c.elite_fraction)))
            elite = eligible[torch.topk(costs[eligible], elite_count, largest=False).indices]

            offsets = to_knots(candidates[elite] - centre)
            mean = offsets.mean(0)
            std = offsets.std(0, unbiased=False).clamp_min(torch.tensor(self.c.noise, device=self.device) * .08)
        if mppi and best is not None:
            final = self.bound(centre[None] + to_horizon(mean[None]), previous[None])
            predicted, cost, _ = self.predict_cost(batch_state[:1], final, batch_previous[:1], reference,
                                                   latent[:1] if latent is not None else None)

            if math.isfinite(float(cost[0])) and float(cost[0]) <= 1.05 * best_cost:
                best_cost, best, best_states = float(cost[0]), final[0].clone(), predicted[0].clone()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1000
        info = {"model": self.model, "solve_ms": elapsed,
                "feasible_candidates": feasible_count, "predicted_cost": best_cost if math.isfinite(best_cost) else None,
                "baseline_cost": baseline_cost if baseline_cost is not None and math.isfinite(baseline_cost) else None}
        if best is None and recovery is not None:
            self.last_plan = recovery[1]
            info.update(reason="recovery", constraint_excess=recovery[0], plan=recovery[1].cpu().numpy(),
                        predicted_states=recovery[2].cpu().numpy())
            return recovery[1][0].cpu().numpy(), info
        if best is None:
            info["reason"] = "no_feasible_sequence"
            info["constraint_diagnostics"] = {
                "initial_joint_velocity": state[JD].cpu().tolist(),
                "least_max_joint_velocity": float(predictions[..., JD].abs().amax(dim=(1, 2)).min()),
                "least_max_position_error": float((predictions[..., P]-reference[None, :, :3]).norm(dim=-1).amax(-1).min()),
                "best_min_ee_height": float(end_effector(predictions, self.sheet)[..., 2].amin(-1).max()),
                "largest_min_tilt_cosine": float((1-2*(predictions[..., 7]**2+predictions[..., 8]**2)).amin(-1).max())}
            return None, info
        self.last_plan = best
        info["reason"] = "ok"
        info["plan"] = best.cpu().numpy()
        info["predicted_states"] = best_states.cpu().numpy()
        return best[0].cpu().numpy(), info

def state_from_inputs(observations: np.ndarray, actions: np.ndarray, position_velocity_quaternion: np.ndarray,
                      names: list[str], config: MPCConfig) -> np.ndarray:
    row = dict(zip(names, observations[-1]))
    state = np.zeros(STATE_SIZE, np.float32)
    state[:10] = position_velocity_quaternion
    state[W] = [row[f"gyroscope_{axis}"] for axis in "xyz"]
    state[J] = [math.atan2(row[f"sin_joint_{j}"], row[f"cos_joint_{j}"]) for j in (1, 2)]
    state[JD] = [row[f"joint_{j}_velocity"] for j in (1, 2)]
    thrust = float(actions[0, 3])
    decay = math.exp(-config.dt / config.thrust_tau)
    for command in actions[:, 3]:
        thrust = decay * thrust + (1 - decay) * float(command)
    state[F] = thrust
    return state

def load_head(path: Path, world: WorldContext, config: MPCConfig):
    checkpoint = torch.load(path, map_location=world.device, weights_only=False)
    if not same_world_origin(checkpoint["world_origin"], world.origin):
        raise ValueError("physical head belongs to a different JEPA checkpoint or age adapter")
    for name in ("horizon", "dt", "mass", "rate_tau", "thrust_tau", "joint_tau", "command_delay_steps"):
        if np.any(np.asarray(checkpoint["config"][name]) != np.asarray(getattr(config, name))):
            raise ValueError(f"physical head nominal dynamics mismatch: {name}")
    head = PhysicalCorrection(world.model.latent_dim).to(world.device)
    head.load_state_dict(checkpoint["head"])
    head.eval().requires_grad_(False)
    return head, checkpoint

def make_planner(model, checkpoint, world, config, sheet, device):
    if model == "nominal":
        if config.solver != "sampling":
            raise ValueError("The nominal model requires solver: sampling")
        return MPC(config, sheet, world, None, device), None
    if model != "wholebody" or checkpoint is None:
        raise ValueError("wholebody requires a prober checkpoint")
    prober = load_wholebody(checkpoint, world, config)[0]
    if config.solver == "acados":
        from mpc_acados import AcadosWholeBodyMPC
        return AcadosWholeBodyMPC(config, sheet, world, prober, device), checkpoint
    if config.solver == "acados_block":
        from mpc_acados_block import AcadosBlockMPC
        return AcadosBlockMPC(config, sheet, world, prober, device), checkpoint
    return MPC(config, sheet, world, device=device,
               dynamics=WholeBodyDynamics(config, world, prober)), checkpoint

def _datagen_episode(path: Path, names: list[str], config: MPCConfig):
    with np.load(path, allow_pickle=False) as data:
        onames, snames = data["observation_names"].tolist(), data["state_names"].tolist()
        all_obs, raw = data["observations"].copy(), data["states"].copy()
        obs = all_obs[:, [onames.index(n) for n in names]]
        actions = data["actions_requested"].copy()
        state = np.zeros((len(raw), STATE_SIZE), np.float32)
        columns = ([f"position_world_{a}" for a in "xyz"] + [f"linear_velocity_world_{a}" for a in "xyz"]
                   + [f"quaternion_{a}" for a in "wxyz"] + [f"angular_velocity_body_{a}" for a in "xyz"]
                   + [f"joint_{j}_position" for j in (1, 2)] + [f"joint_{j}_velocity" for j in (1, 2)])
        state[:, :17] = raw[:, [snames.index(n) for n in columns]]
        outputs, out_names = data["actuator_outputs"], data["actuator_output_names"].tolist()
        thrust = outputs[:, [out_names.index(f"rotor_thrust_{j}") for j in range(4)]].sum(-1)
        state[1:, F], state[0, F] = thrust, thrust[0]
        observed = state.copy()
        observed[:, P] = all_obs[:, [onames.index(f"position_world_{a}") for a in "xyz"]]
        observed[:, Q] = all_obs[:, [onames.index(f"attitude_{a}") for a in "wxyz"]]
        body_velocity = all_obs[:, [onames.index(f"linear_velocity_body_{a}") for a in "xyz"]]
        observed[:, V] = rotate(torch.tensor(observed[:, Q]), torch.tensor(body_velocity, dtype=torch.float32)).numpy()
        observed[:, W] = all_obs[:, [onames.index(f"gyroscope_{a}") for a in "xyz"]]
        for j in (1, 2):
            observed[:, 12+j] = np.arctan2(all_obs[:, onames.index(f"sin_joint_{j}")], all_obs[:, onames.index(f"cos_joint_{j}")])
            observed[:, 14+j] = all_obs[:, onames.index(f"joint_{j}_velocity")]

        value, decay = float(actions[0, 3]), math.exp(-config.dt/config.thrust_tau)
        observed[0, F] = value
        for k, action in enumerate(actions):
            value = decay * value + (1-decay) * action[3]
            observed[k+1, F] = value
        acceleration = data["accelerations"][:, :3].astype(np.float32)
        midpoint = state[:-1, Q] + state[1:, Q]
        midpoint /= np.linalg.norm(midpoint, axis=-1, keepdims=True)
        specific = rotate(torch.tensor(midpoint), torch.tensor(acceleration - [0., 0., -9.81], dtype=torch.float32), inverse=True).numpy()
        return obs.astype(np.float32), actions.astype(np.float32), observed, state, specific


WHOLEBODY_SCALE = (.05, .2, .05, .2, .05, .5)

BRANCH_ROLES = ("main", "planner_noise", "arm_only", "base_only")   # role 0 = main continuation at a snapshot

def _truth_rows(states, state_names, outputs, output_names):
    """(rows, 18) simulator truth in planner layout; thrust from the interval ending at each row."""
    names = [str(n) for n in state_names]
    columns = ([f"position_world_{a}" for a in "xyz"] + [f"linear_velocity_world_{a}" for a in "xyz"]
               + [f"quaternion_{a}" for a in "wxyz"] + [f"angular_velocity_body_{a}" for a in "xyz"]
               + [f"joint_{j}_position" for j in (1, 2)] + [f"joint_{j}_velocity" for j in (1, 2)])
    truth = np.zeros((len(states), STATE_SIZE), np.float32)
    truth[:, :17] = states[:, [names.index(n) for n in columns]]
    out_names = [str(n) for n in output_names]
    thrust = outputs[:, [out_names.index(f"rotor_thrust_{j}") for j in range(4)]].sum(-1)
    truth[1:, F], truth[0, F] = thrust, thrust[0]
    return truth

def _wholebody_windows(task):
    'Windows of one archive, numpy only (runs in worker processes).'
    path, names, config, stride, horizon = task[:5]
    quality_digest = task[5] if len(task) > 5 else None
    quality_main, quality_branches = None, None
    if quality_digest:
        if horizon > 80:
            raise ValueError("quality labels cover at most 80 future steps")
        label_path = Path(path).parent / "quality" / "windows" / (Path(path).stem + ".npz")
        if hashlib.sha256(label_path.read_bytes()).hexdigest() != quality_digest:
            raise ValueError(f"quality labels changed: {label_path}")
        with np.load(label_path, allow_pickle=False) as labels:
            quality_main = set(map(int, labels["anchors"][labels["dynamics"]]))
            quality_branches = labels["branch_dynamics"].copy()
    obs, actions, observed, truth, _ = _datagen_episode(Path(path), names, config)
    H = 40
    rows = len(actions)
    anchors = list(range(H, rows - horizon, stride))
    if quality_main is not None:
        anchors = [a for a in anchors if a in quality_main]
    roles, groups = [-1] * len(anchors), [-1] * len(anchors)
    branch = {}
    with np.load(path, allow_pickle=False) as data:
        if "branch_start_row" in data.files:
            branch = {key: data[key] for key in ("branch_start_row", "branch_kind", "branch_states",
                                                  "branch_actions_requested", "branch_actuator_outputs")}
            state_names, output_names = data["state_names"], data["actuator_output_names"]
    starts = sorted(set(int(r) for r in branch.get("branch_start_row", []) if H <= r <= rows - horizon))
    if quality_main is not None:
        starts = [a for a in starts if a in quality_main]
    for group, start in enumerate(starts):
        anchors.append(start); roles.append(0); groups.append(group)
    future = [actions[a:a + horizon] for a in anchors]
    target = [truth[a + 1:a + horizon + 1] for a in anchors]
    initial = [observed[a] for a in anchors]
    history = [a for a in anchors]
    for b, start in enumerate(branch.get("branch_start_row", [])):
        start = int(start)
        if quality_branches is not None and not quality_branches[b]:
            continue
        if start not in starts or branch["branch_actions_requested"].shape[1] < horizon:
            continue
        future.append(branch["branch_actions_requested"][b, :horizon].astype(np.float32))
        btruth = _truth_rows(branch["branch_states"][b].astype(np.float64), state_names,
                             branch["branch_actuator_outputs"][b].astype(np.float64), output_names)
        target.append(btruth[1:horizon + 1])
        initial.append(observed[start])
        history.append(start)
        roles.append(1 + int(branch["branch_kind"][b]))
        groups.append(starts.index(start))
    if not future:   # stopped too early (e.g. at a firmware limit) for one full window
        return None
    history = np.asarray(history, np.int64)
    result = {"future": np.stack(future).astype(np.float32), "truth": np.stack(target).astype(np.float32),
              "state": np.stack(initial).astype(np.float32), "previous": actions[history - 1, :6].astype(np.float32),
              "role": np.asarray(roles, np.int8), "group": np.asarray(groups, np.int32)}
    result["observations"] = obs[history[:, None] + np.arange(-H + 1, 1)].astype(np.float32)
    result["past"] = actions[history[:, None] + np.arange(-H, 0)].astype(np.float32)
    return result

def make_wholebody_cache(world, config, split, output, stride=40, max_episodes=None, secondary_episodes=0,
                         keep_history=False, workers=12, seed=None, holdout=None):
    "Episode-separated whole-body windows from the JEPA run's split, with branches."
    import multiprocessing
    run = world.path.parent.parent
    index = json.loads((run / "data_index.json").read_text())
    selected = index["splits"][split]["trajectories"]
    if holdout is not None:
        other = set(json.loads(Path(holdout).read_text())["splits"][split]["trajectories"])
        selected = [name for name in selected if name in other]
    roots = [Path(p) for p in index["runs"]]
    def branched(root):
        settings = json.loads((root / "run_config.json").read_text()).get("collection", {})
        return settings.get("mode") == "planner_mix"
    located = {}
    for root in roots:
        for name in selected:
            if name not in located and (root / f"{name}.npz").exists():
                located[name] = root
    primary = [name for name in selected if branched(located[name])]
    secondary = [name for name in selected if not branched(located[name])]
    rng = np.random.default_rng(config.seed if seed is None else seed)
    if max_episodes is not None and len(primary) > max_episodes:
        primary = [primary[i] for i in sorted(rng.choice(len(primary), max_episodes, replace=False))]
    secondary = ([secondary[i] for i in sorted(rng.choice(len(secondary), min(secondary_episodes, len(secondary)),
                                                          replace=False))] if secondary_episodes else [])
    chosen = primary + secondary
    identity = {"world": world.origin, "config": asdict(config), "split": split, "stride": stride, "schema": 1,
                "dataset_fingerprint": index["fingerprint"], "trajectories": chosen, "keep_history": keep_history,
                "holdout": str(holdout) if holdout is not None else None}
    quality_rows = {}
    if index.get("quality_fingerprints"):
        identity["quality_fingerprints"] = index["quality_fingerprints"]
        for root in roots:
            for line in (root / "quality" / "manifest.jsonl").read_text().splitlines():
                row = json.loads(line)
                quality_rows[str(root / (row["trajectory_id"] + ".npz"))] = row["labels_sha256"]
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    cache = output / f"wholebody_{split}_{digest}.pt"
    if cache.exists():
        return torch.load(cache, map_location="cpu", weights_only=False)
    tasks = [(str(located[name] / f"{name}.npz"), world.names, config, stride, config.horizon,
              quality_rows[str(located[name] / f"{name}.npz")] if quality_rows else None) for name in chosen]

    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        parts = [part for part in pool.map(_wholebody_windows, tasks, chunksize=4) if part is not None]
    collected = {key: [] for key in ("future", "truth", "state", "previous", "role", "group", "episode")}
    if keep_history:
        collected.update(observations=[], past=[])
    offset = 0
    for number, part in enumerate(parts):
        for key in ("future", "truth", "state", "previous", "role"):
            collected[key].append(part[key])
        group = part["group"].astype(np.int64)
        collected["group"].append(np.where(group >= 0, group + offset, -1))
        offset += int(group.max()) + 1 if (group >= 0).any() else 0
        collected["episode"].append(np.full(len(group), number, np.int32))
        if keep_history:
            collected["observations"].append(part["observations"])
            collected["past"].append(part["past"])
    data = {key: torch.from_numpy(np.concatenate(value)) for key, value in collected.items()}
    histories = data["observations"] if keep_history else torch.from_numpy(np.concatenate([p["observations"] for p in parts]))
    pasts = data["past"] if keep_history else torch.from_numpy(np.concatenate([p["past"] for p in parts]))
    del parts
    z0, future_z = [], []
    with torch.no_grad():
        for start in range(0, len(histories), 4096):
            sl = slice(start, start + 4096)
            z = world.encode(histories[sl].to(world.device), pasts[sl].to(world.device))
            z0.append(z.cpu())
            future_z.append(world.roll(z, data["future"][sl].to(world.device)).half().cpu())
            if start // 4096 % 20 == 0:
                print(f"wholebody cache {split}: encoded {start + len(z)} windows", flush=True)
    data.update(z0=torch.cat(z0), future_z=torch.cat(future_z), identity=identity)

    partner = torch.full((len(data["role"]),), -1, dtype=torch.long)
    mains = {int(g): i for i, (g, r) in enumerate(zip(data["group"].tolist(), data["role"].tolist())) if r == 0}
    for i, (g, r) in enumerate(zip(data["group"].tolist(), data["role"].tolist())):
        if r > 0 and int(g) in mains:
            partner[i] = mains[int(g)]
    data["partner"] = partner
    torch.save(data, cache)
    return data

def wholebody_errors(predicted, truth):
    """Scaled errors (..., H, 17): position, velocity, attitude, rates, joints, joint speeds."""
    s = WHOLEBODY_SCALE
    relative = qmul(torch.cat((truth[..., Q][..., :1], -truth[..., Q][..., 1:]), -1), predicted[..., Q])
    attitude = 2 * relative[..., 1:] * torch.sign(relative[..., :1] + 1e-12)
    return torch.cat(((predicted[..., P] - truth[..., P]) / s[0], (predicted[..., V] - truth[..., V]) / s[1],
                      attitude / s[2], (predicted[..., W] - truth[..., W]) / s[3],
                      (predicted[..., J] - truth[..., J]) / s[4], (predicted[..., JD] - truth[..., JD]) / s[5]), -1)

def _wholebody_batch(data, indices, world, device):
    future = data["future"][indices].to(device)
    return (data["state"][indices].to(device), future[..., :6], data["previous"][indices].to(device),
            data["future_z"][indices].to(device).float(), world.normalized_actions(future)[..., :6],
            data["truth"][indices].to(device))

def wholebody_loss(prober, data, indices, partners, world, device, pair_weight=1.):
    'Absolute rollout error plus the error in branch-minus-main differences.'
    flat = torch.cat((indices, partners, data["partner"][partners]), 1)
    state, actions, previous, future_z, normalized, truth = _wholebody_batch(data, flat, world, device)
    predicted = prober(state, actions, previous, future_z, normalized)
    errors = wholebody_errors(predicted, truth)
    absolute = torch.nn.functional.smooth_l1_loss(errors, torch.zeros_like(errors))
    B, Pn = indices.shape[1], partners.shape[1]
    if not Pn:
        return absolute, absolute.detach(), torch.zeros(())
    difference = errors[:, B:B + Pn] - errors[:, B + Pn:]
    pair = torch.nn.functional.smooth_l1_loss(difference, torch.zeros_like(difference))
    return absolute + pair_weight * pair, absolute.detach(), pair.detach()

def load_wholebody(path, world, config):
    checkpoint = torch.load(path, map_location=world.device, weights_only=False)
    if not same_world_origin(checkpoint["world_origin"], world.origin):
        raise ValueError("whole-body prober belongs to a different JEPA checkpoint or age adapter")
    for name in ("dt", "mass", "rate_tau", "thrust_tau", "command_delay_steps", "joint_lower", "joint_upper"):
        if np.any(np.asarray(checkpoint["config"][name]) != np.asarray(getattr(config, name))):
            raise ValueError(f"whole-body prober nominal dynamics mismatch: {name}")
    prober = WholeBodyProber(config, **{k: v for k, v in checkpoint["settings"].items()}).to(world.device)
    prober.load_state_dict(checkpoint["prober"])
    prober.eval().requires_grad_(False)
    return prober, checkpoint

@torch.no_grad()
def evaluate_wholebody(models, data, config, device, batch_size=512):
    'Same report as ``prediction_test.json`` for several models, plus branch effects.'
    steps = sorted(set(k for k in (5, 10, 20, 40) if k <= config.horizon))
    rows = torch.tensor(steps) - 1
    role = data["role"]
    main = torch.where(role <= 0)[0]
    branches = torch.where((role > 0) & (data["partner"] >= 0))[0]
    report = {"windows": int(len(main)), "branch_windows": int(len(branches)),
              "episodes": int(len(torch.unique(data["episode"]))), "horizons": {}, "branch_effects": {}}
    sums = {name: torch.zeros(len(steps), STATE_SIZE) for name in [*models, "hold"]}
    for start in range(0, len(main), batch_size):
        index = main[start:start + batch_size]
        state, actions, previous = data["state"][index].to(device), data["future"][index, :, :6].to(device), data["previous"][index].to(device)
        truth = data["truth"][index].to(device)
        for name in [*models, "hold"]:
            values = state[:, None].expand_as(truth) if name == "hold" else models[name](state, actions, previous, index)
            error = values[:, rows] - truth[:, rows]
            same = ((values[:, rows, Q] * truth[:, rows, Q]).sum(-1, keepdim=True) >= 0).float() * 2 - 1
            error[..., Q] = values[:, rows, Q] * same - truth[:, rows, Q]
            sums[name] += error.square().sum(0).cpu()
    for j, k in enumerate(steps):
        horizon = report["horizons"][f"{k * config.dt:.2f}s"] = {}
        for name, value in sums.items():
            mse = value[j] / max(len(main), 1)
            horizon[name] = {"position_rmse_m": float(mse[P].sum().sqrt()), "velocity_rmse_mps": float(mse[V].sum().sqrt()),
                             "rate_rmse_radps": mse[W].sqrt().tolist(), "joint_rmse_rad": mse[J].sqrt().tolist()}

    for kind in range(1, len(BRANCH_ROLES)):
        index = branches[role[branches] == kind]
        if not len(index):
            continue
        partner = data["partner"][index]
        totals = {name: torch.zeros(len(steps), STATE_SIZE) for name in models}
        true_sq = torch.zeros(len(steps), STATE_SIZE)
        for start in range(0, len(index), batch_size):
            b, m = index[start:start + batch_size], partner[start:start + batch_size]
            true_effect = (data["truth"][b] - data["truth"][m])[:, rows]
            true_sq += true_effect.square().sum(0)
            for name, model in models.items():
                predicted = [model(data["state"][x].to(device), data["future"][x, :, :6].to(device),
                                   data["previous"][x].to(device), x).cpu() for x in (b, m)]
                effect = (predicted[0] - predicted[1])[:, rows]
                totals[name] += (effect - true_effect).square().sum(0)
        effects = report["branch_effects"][BRANCH_ROLES[kind]] = {"windows": int(len(index))}
        for j, k in enumerate(steps):
            entry = effects[f"{k * config.dt:.2f}s"] = {"true_rms": {
                "position_m": float((true_sq[j][P].sum() / len(index)).sqrt()),
                "rate_radps": (true_sq[j][W] / len(index)).sqrt().tolist(),
                "joint_rad": (true_sq[j][J] / len(index)).sqrt().tolist()}}
            for name, value in totals.items():
                entry[name] = {"position_effect_rmse_m": float((value[j][P].sum() / len(index)).sqrt()),
                               "rate_effect_rmse_radps": (value[j][W] / len(index)).sqrt().tolist(),
                               "joint_effect_rmse_rad": (value[j][J] / len(index)).sqrt().tolist()}
    return report

def wholebody_models(config, sheet, device, world=None, prober=None, old_world=None, old_head=None, data=None):
    """Prediction functions for evaluate_wholebody: nominal, whole-body ensemble mean, previous head."""
    nominal = Dynamics(config, sheet, device)
    models = {"nominal": lambda s, a, p, rows: nominal.rollout(s, a, p)}
    if prober is not None:
        dynamics = WholeBodyDynamics(config, world, prober)
        def wholebody(s, a, p, rows):
            seven = torch.cat((a, a.new_full((*a.shape[:2], 1), -1.)), -1)
            predicted = prober(s, a, p, data["future_z"][rows].to(device).float(),
                               world.normalized_actions(seven)[..., :6]).mean(0)
            predicted[..., Q] = predicted[..., Q] / predicted[..., Q].norm(dim=-1, keepdim=True)
            return predicted
        models["wholebody"] = wholebody
    if old_head is not None:
        previous_head = Dynamics(config, sheet, device, old_world, old_head)
        def previous(s, a, p, rows):
            z0 = old_world.encode(data["observations"][rows].to(device), data["past"][rows].to(device))
            return previous_head.rollout(s, a, p, z0)
        models["previous_head"] = previous
    return models

def train_wholebody(args, config, device):
    """Fit a WholeBodyProber ensemble on a frozen JEPA world (new data, branches included)."""
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "wholebody_best.pt"
    if checkpoint_path.exists():
        raise FileExistsError(f"{checkpoint_path} exists; use another --output to preserve the experiment")
    world = WorldContext(args.run, config, device)
    torch.manual_seed(config.seed)
    train = make_wholebody_cache(world, config, "train", output, args.cache_stride, args.train_episodes,
                                 args.secondary_episodes)
    validation = make_wholebody_cache(world, config, "val", output, args.cache_stride, args.eval_episodes, 0,
                                      keep_history=True)
    prober = WholeBodyProber(config, world.model.latent_dim, args.members, args.hidden, args.joint_delay,
                             use_latent=not args.no_latent).to(device)
    optimizer = torch.optim.AdamW(prober.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1., (step + 1) / 200) * (
        .02 + .98 * .5 * (1 + math.cos(math.pi * min(1., step / args.steps)))))
    branch_windows = torch.where((train["role"] > 0) & (train["partner"] >= 0))[0]
    generator = torch.Generator().manual_seed(config.seed)
    count, M = len(train["role"]), prober.members
    pairs = args.pairs if len(branch_windows) else 0
    print(f"whole-body training: {count} windows, {len(branch_windows)} branch windows, {M} members", flush=True)

    def validate():
        prober.eval()
        values = []
        index = torch.arange(len(validation["role"]))
        vbranches = torch.where((validation["role"] > 0) & (validation["partner"] >= 0))[0]
        with torch.no_grad():
            for start in range(0, len(index), 256):
                rows = index[start:start + 256][None].expand(M, -1)
                chunk = vbranches[start // 256 * 64:(start // 256 + 1) * 64]
                loss, absolute, pair = wholebody_loss(prober, validation, rows, chunk[None].expand(M, -1),
                                                      world, device, args.pair_weight)
                values.append((float(absolute), float(pair), len(rows[0])))
        prober.train()
        weight = sum(v[2] for v in values)
        absolute = sum(v[0] * v[2] for v in values) / weight
        pair = sum(v[1] * v[2] for v in values) / weight
        return absolute + args.pair_weight * pair, absolute, pair

    best, selected = validate()[0], 0
    def save(step, metrics):
        torch.save({"format": 1, "prober": prober.state_dict(), "settings": prober.settings(), "config": asdict(config),
                    "world_origin": world.origin, "step": step, "validation": metrics, "data": train["identity"],
                    "objective": "scaled rollout error plus branch-minus-main effect error"}, checkpoint_path)
    save(0, {"objective": best})
    started = time.perf_counter()
    with (output / "train.jsonl").open("w") as log:
        for step in range(1, args.steps + 1):
            indices = torch.randint(count, (M, args.batch_size), generator=generator)
            partners = branch_windows[torch.randint(len(branch_windows), (M, pairs), generator=generator)] \
                if pairs else torch.zeros((M, 0), dtype=torch.long)
            loss, absolute, pair = wholebody_loss(prober, train, indices, partners, world, device, args.pair_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prober.parameters(), 1.)
            optimizer.step()
            schedule.step()
            if step % args.eval_every == 0 or step == args.steps:
                value, v_absolute, v_pair = validate()
                if value < best:
                    best, selected = value, step
                    save(step, {"objective": value, "absolute": v_absolute, "pair": v_pair})
                row = {"step": step, "loss": float(loss.detach()), "absolute": float(absolute), "pair": float(pair),
                       "validation": value, "validation_absolute": v_absolute, "validation_pair": v_pair,
                       "best": best, "selected_step": selected, "elapsed_s": time.perf_counter() - started}
                log.write(json.dumps(row) + "\n"); log.flush()
                print(json.dumps(row), flush=True)
    prober, _ = load_wholebody(checkpoint_path, world, config)
    (output / "config.resolved.yaml").write_text(yaml.safe_dump(asdict(config), sort_keys=False))
    print(f"saved {checkpoint_path}; selected step {selected}", flush=True)
    return evaluate_wholebody_command(args, config, device, prober=prober, world=world)

def evaluate_wholebody_command(args, config, device, prober=None, world=None):
    """Held-out report for nominal, the whole-body ensemble and (optionally) the earlier head."""
    sheet, _ = load_vehicle(config)
    world = world or WorldContext(args.run, config, device)
    if prober is None:
        prober, _ = load_wholebody(args.checkpoint or args.output / "wholebody_best.pt", world, config)
    old_world = old_head = None
    if args.compare_physical:
        old_world = WorldContext(args.compare_run, config, device)
        old_head, _ = load_head(args.compare_physical, old_world, config)
    tag = f"_{args.report_tag}" if args.report_tag else ""
    for split in ("val", "test"):
        data = make_wholebody_cache(world, config, split, args.output, args.cache_stride, args.eval_episodes,
                                    args.secondary_episodes if args.report_tag else 0, keep_history=True,
                                    holdout=args.holdout_index)
        models = wholebody_models(config, sheet, device, world, prober, old_world, old_head, data)
        report = evaluate_wholebody(models, data, config, device)
        report.update(world_origin=world.origin, trajectories=len(data["identity"]["trajectories"]))
        if old_head is not None:
            report["previous_head"] = {"physical": str(args.compare_physical), "world": old_world.origin}
        path = args.output / f"wholebody_prediction_{split}{tag}.json"
        path.write_text(json.dumps(report, indent=2))
        print(f"wrote {path}", flush=True)
    return 0


def simulate(args, config, device):
    """Closed loop on the training simulator: the planner flies the collection's plant through its rate loop.

    ``--latency-steps``: ticks from a plan request until its command acts (the onboard answer time).
    ``--actuation-delay``: further ticks between the command history and the plant (transport, actuators),
    which the planner does not see. A run fails if the planner gives no command or the vehicle leaves 2 m.
    """
    from collections import deque
    from dataclasses import replace
    from datagen.config import GenerationConfig, Rates
    from datagen.exploration import ExplorationConfig
    from datagen.flight_stack import RateThrustCommand
    from datagen.randomization import DomainRandomizer
    from datagen.runner import _Episode
    from datagen.scenarios import make_scenario
    from phy_simulator.compiled import CompiledAerialManipulatorSimulator
    from phy_simulator.config import load_system

    sheet, hardware = load_vehicle(config)
    nominal = load_system(hardware)
    generation = GenerationConfig.from_mapping(yaml.safe_load(args.datagen_config.read_text()))
    stack = replace(generation.flight_stack, gain_scale_range=(1., 1.), yaw_gain_scale_range=(1., 1.))
    params, domain = nominal, {"group": "nominal"}
    if args.domain != "nominal":
        sample = DomainRandomizer(mode=generation.randomization_profile).sample(nominal, args.domain_seed,
                                                                               group=args.domain)
        params, domain = sample.parameters, {"group": args.domain, "seed": args.domain_seed}
    rates = Rates()
    episode = _Episode(params, simulator_seed=config.seed, controller_seed=config.seed, rates=rates,
                       exploration=ExplorationConfig(enabled=False), simulator_class=CompiledAerialManipulatorSimulator,
                       action_interface="body_rate_thrust", flight_stack=stack, nominal_parameters=nominal)
    scenario = make_scenario(args.scenario, seed=config.seed, duration_s=max(10., args.duration), model_parameters=params)
    episode.reset(scenario, config.seed)
    world = WorldContext(args.run, config, device)
    planner, _ = make_planner(args.model, args.checkpoint or args.output / "wholebody_best.pt", world, config, sheet,
                              device)
    columns = [episode.observation_names.index(n) for n in world.names]
    observations, actions = deque(maxlen=world.history), deque(maxlen=world.history)
    previous = np.r_[np.zeros(3), config.mass * 9.81, episode.simulator.state.servo_goal, -1.]
    plant_mass = float(params.dry_mass)

    def true_state():
        s = episode.simulator.state
        return np.r_[s.position_world, s.linear_velocity_world, s.quaternion_wxyz, s.angular_velocity_body,
                     s.joint_position, s.joint_velocity, np.sum(episode.simulator.last_info.rotor_thrusts)]

    def preview(t):
        samples = [scenario.reference.sample(t + (k + 1) * config.dt) for k in range(config.horizon)]
        return np.stack([np.r_[s.position, s.velocity, s.acceleration, s.yaw, s.yaw_rate, s.joint_position]
                         for s in samples])

    def current():
        feedback = episode.sensors.estimated_state(episode.simulator.state.time, episode.imu_rotation)
        inputs = np.r_[feedback.position_world, feedback.linear_velocity_world, feedback.quaternion_wxyz]
        return state_from_inputs(np.array(observations), np.array(actions), inputs, world.names, config)

    def step(command):
        episode.rate_controller.submit(command, episode.simulator.state.time)
        for _ in range(rates.physics_per_control):
            if args.push is not None and args.push[0] <= episode.simulator.state.time < args.push[0] + args.push[1]:
                episode.simulator.state.linear_velocity_world = (episode.simulator.state.linear_velocity_world
                                                                 + np.asarray(args.push[2:5]) / plant_mass * rates.physics_dt)
            episode.step(RateThrustCommand(command))

    records, failures, solve_ms = [], [], []
    last, pending, actuation = previous[:6].copy(), deque(), deque()
    for k in range(int(round(args.duration / config.dt))):
        t = episode.simulator.state.time
        observations.append(episode.observe()[columns])
        actions.append(previous.copy())
        sample = scenario.reference.sample(t)
        if t < .6:                                  # the collection teacher flies the start
            command = episode.action(sample).as_vector()
        else:
            if k % config.replan_steps == 0:
                chosen, info = planner.plan(current(), np.array(observations), np.array(actions), preview(t), now=t)
                if hasattr(planner, "prepare_next"):
                    planner.prepare_next()
                solve_ms.append(info.get("solve_ms", 0.))
                if chosen is None:
                    failures.append({"time": t, "reason": info["reason"]})
                    chosen = episode.action(sample).as_vector()[:6]
                pending.append((k + args.latency_steps, chosen))
            while pending and k >= pending[0][0]:
                last = pending.popleft()[1]
            command = np.r_[last, -1.]
        plant_command = command
        if args.actuation_delay > 0 and t >= .6:
            actuation.append(command)
            plant_command = actuation.popleft() if len(actuation) > args.actuation_delay else actuation[0]
        step(plant_command)
        previous = command
        records.append(np.r_[t + config.dt, true_state(), sample.position, sample.joint_position, command])
        if np.linalg.norm(episode.simulator.state.position_world - sample.position) > 2.:
            failures.append({"time": t, "reason": "tracking_envelope"})
            break
    rows = np.asarray(records)
    flying = rows[:, 0] > 2.
    error = np.linalg.norm(rows[flying, 1:4] - rows[flying, 19:22], axis=1)
    result = {"scenario": args.scenario, "plant": domain, "seed": config.seed, "latency_steps": args.latency_steps,
              "actuation_delay": args.actuation_delay, "push": args.push, "seconds": len(rows) * config.dt,
              "failed": bool(failures), "failures": failures,
              "position_rmse_cm": 100 * float(np.sqrt(np.mean(error ** 2))) if len(error) else None,
              "position_max_cm": 100 * float(error.max()) if len(error) else None,
              "solve_ms_p50_p95_max": np.percentile(solve_ms, [50, 95, 100]).tolist() if solve_ms else []}
    name = f"{args.scenario}_{domain['group']}{args.domain_seed if args.domain != 'nominal' else ''}_s{config.seed}" \
           f"_L{args.latency_steps}_A{args.actuation_delay}{'_push' if args.push else ''}"
    args.sim_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.sim_dir / f"{name}.npz", rows=rows)
    (args.sim_dir / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    return int(result["failed"])


def benchmark_inputs(world, config):
    observations = np.tile(np.array(world.meta["normalizer"]["observation_mean"]), (world.history, 1)).astype(np.float32)
    past = np.tile([0., 0., 0., config.mass * 9.81, .66, -.12, -1.], (world.history, 1)).astype(np.float32)
    inputs = np.array([0., 0., 1.5, 0., 0., 0., 1., 0., 0., 0.], np.float32)
    state = state_from_inputs(observations, past, inputs, world.names, config)
    state[W], state[J], state[JD] = 0., [.66, -.12], 0.
    reference = np.tile([.1, .1, 1.5, 0., 0., 0., 0., 0., 0., 0., 0., .66, -.12], (config.horizon, 1))
    return state, observations, past, reference


def main(argv=None):
    parser = argparse.ArgumentParser(description="Whole-body prober training and JEPA-based MPC")
    parser.add_argument("command", choices=("train-prober", "evaluate-prober", "serve", "benchmark", "simulate"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/mpc.yaml")
    parser.add_argument("--run", type=Path, default=ROOT / "runs/jepa")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/prober")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--train-episodes", type=int, default=4800)
    parser.add_argument("--eval-episodes", type=int, default=300)
    parser.add_argument("--cache-stride", type=int, default=40)
    parser.add_argument("--members", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--joint-delay", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--pairs", type=int, default=64)
    parser.add_argument("--pair-weight", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--model", choices=("nominal", "wholebody"), default="wholebody")
    parser.add_argument("--port", type=int, default=5765)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--min-answer-ms", type=float, default=0.0)
    simulation = parser.add_argument_group("simulate")
    simulation.add_argument("--scenario", default="simultaneous_vehicle_arm_motion",
                            help="reference, e.g. hover_free_flight (arm parked) or simultaneous_vehicle_arm_motion")
    simulation.add_argument("--domain", choices=("nominal", "id", "boundary"), default="nominal",
                            help="nominal plant or a randomized one from the collection profile")
    simulation.add_argument("--domain-seed", type=int, default=0)
    simulation.add_argument("--seed", type=int, help="scenario and simulator seed (default: the config's)")
    simulation.add_argument("--duration", type=float, default=12.0)
    simulation.add_argument("--latency-steps", type=int, default=3,
                            help="ticks from a plan request until its command acts (3: ~15 ms onboard answers)")
    simulation.add_argument("--actuation-delay", type=int, default=0,
                            help="extra ticks between the command history and the plant, unseen by the planner")
    simulation.add_argument("--push", type=float, nargs=5, metavar=("TIME", "DURATION", "FX", "FY", "FZ"),
                            help="world-frame force (N) on the vehicle from TIME for DURATION s")
    simulation.add_argument("--datagen-config", type=Path, default=ROOT / "configs/datagen.yaml",
                            help="plant flight stack and randomization profile")
    simulation.add_argument("--sim-dir", type=Path, default=ROOT / "runs/simulate")
    parser.set_defaults(no_latent=False, secondary_episodes=0, compare_physical=None,
                        compare_run=None, report_tag=None, holdout_index=None)
    args = parser.parse_args(argv)
    for name in ("steps", "batch_size", "train_episodes", "eval_episodes", "cache_stride", "members", "hidden", "eval_every"):
        if getattr(args, name) < 1:
            parser.error(f"{name.replace('_', '-')} must be positive")
    config = read_config(args.config)
    if args.seed is not None:
        config.seed = args.seed
    device = args.device
    if device == "auto":
        device = "cpu" if args.command in ("serve", "benchmark", "simulate") else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(args.threads or (8 if args.command.endswith("prober") else 1))
    torch.manual_seed(config.seed)
    if args.command == "train-prober":
        return train_wholebody(args, config, device)
    if args.command == "evaluate-prober":
        return evaluate_wholebody_command(args, config, device)
    if args.command == "serve":
        from sim2sim.mpc_jepa_server import serve
        return serve(args, config, device)
    if args.command == "simulate":
        return simulate(args, config, device)
    sheet, _ = load_vehicle(config)
    world = WorldContext(args.run, config, device)
    checkpoint = args.checkpoint or args.output / "wholebody_best.pt"
    planner, _ = make_planner(args.model, checkpoint, world, config, sheet, device)
    elapsed = []
    for i in range(13):
        action, info = planner.plan(*benchmark_inputs(world, config))
        if action is None:
            raise RuntimeError(info)
        if i >= 3:
            elapsed.append(info["solve_ms"])
    print(json.dumps({"solve_ms": dict(zip(("p50", "p95", "max"),
          map(float, np.percentile(elapsed, [50, 95, 100])))),
          "deadline_ms": config.dt * config.replan_steps * 1000}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
