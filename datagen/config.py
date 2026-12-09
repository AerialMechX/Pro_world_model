"""Run configuration for data generation: rates, seeds, envelopes, config paths."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from phy_simulator.config import DEFAULT_HARDWARE_CONFIG, DEFAULT_SIMULATION_CONFIG

from .scenarios import SCENARIO_NAMES, PickupVariation
from .collection import CollectionConfig
from .exploration import ExplorationConfig
from .flight_stack import FlightStackConfig

__all__ = ["BACKENDS", "DEFAULT_CONFIG", "FeasibilityLimits", "GenerationConfig", "Rates", "SeedBundle",
           "reference_seed_for", "seeds_for"]

BACKENDS = ("numpy", "numba")

DEFAULT_CONFIG: dict[str, Any] = {
    "output_dir": "generated_data/run",
    "hardware_config": str(DEFAULT_HARDWARE_CONFIG),
    "simulation_config": str(DEFAULT_SIMULATION_CONFIG),
    "num_trajectories": 16,
    "duration_s": 8.0,
    "seed": 2026,
    "scenarios": list(SCENARIO_NAMES),

    "rates": {"physics_hz": 500, "control_hz": 100, "log_hz": 100},
    "randomization": {"profile": "paper_broad", "mixture": None, "group_size": 4},

    "reference_group_size": 1,
    "max_attempts": 3,
    "manifest_name": "manifest.jsonl",
    "workers": 0,
    "resume": False,
    "limits": {},
    "backend": "numpy",
}

@dataclass(frozen=True)
class Rates:
    physics_hz: int = 500
    control_hz: int = 100
    log_hz: int = 100

    @property
    def physics_dt(self) -> float:
        return 1.0 / self.physics_hz

    @property
    def physics_per_control(self) -> int:
        return self.physics_hz // self.control_hz

    @property
    def physics_per_log(self) -> int:
        return self.physics_hz // self.log_hz

    @property
    def actions_per_log(self) -> int:
        'Distinct held commands inside one logged transition (1 by default).'
        return self.control_hz // self.log_hz

    def validate(self) -> None:
        if min(self.physics_hz, self.control_hz, self.log_hz) <= 0:
            raise ValueError("all rates must be positive")
        if self.physics_hz % self.control_hz != 0:
            raise ValueError("physics_hz must be divisible by control_hz")
        if self.control_hz % self.log_hz != 0:
            raise ValueError("control_hz must be divisible by log_hz")

@dataclass(frozen=True)
class SeedBundle:
    domain: int
    reference: int
    simulator: int
    controller: int

def seeds_for(master_seed: int, group_index: int, trajectory_index: int, attempt: int) -> SeedBundle:
    sequence = np.random.SeedSequence(int(master_seed), spawn_key=(int(group_index), int(trajectory_index), int(attempt)))
    return SeedBundle(*(int(value) for value in sequence.generate_state(4, dtype=np.uint32)))

def reference_seed_for(master_seed: int, scenario: str, reference_index: int, reference_copy: int,
                       attempt: int) -> int:
    'Reference seed shared only by the same scenario, reference group, and copy.'
    code = int.from_bytes(hashlib.sha256(scenario.encode("utf-8")).digest()[:4], "little")
    sequence = np.random.SeedSequence(
        int(master_seed), spawn_key=(1, code, int(reference_index), int(reference_copy), int(attempt)))
    return int(sequence.generate_state(1, dtype=np.uint32)[0])

@dataclass(frozen=True)
class FeasibilityLimits:
    """Envelope a trajectory must stay inside to be kept."""

    min_altitude_m: float = 0.05
    max_altitude_m: float = 10.0
    max_linear_speed_mps: float = 15.0
    max_angular_speed_radps: float = 15.0
    max_joint_speed_radps: float = 12.0
    joint_limit_tolerance_rad: float = 0.12
    max_motor_command_slew_rms_per_s: float = 4.0

    max_tilt_deg: float = 180.0
    max_up_speed_mps: float = 1.0e9
    max_down_speed_mps: float = 1.0e9

    def __post_init__(self) -> None:
        if not np.isfinite(self.max_motor_command_slew_rms_per_s) or self.max_motor_command_slew_rms_per_s <= 0:
            raise ValueError("max_motor_command_slew_rms_per_s must be finite and positive")

@dataclass(frozen=True)
class GenerationConfig:
    output_dir: Path
    hardware_config: Path
    simulation_config: Path
    num_trajectories: int
    duration_s: float
    seed: int
    scenarios: tuple[str, ...]
    rates: Rates
    randomization_profile: str
    randomization_mixture: Mapping[str, float] | None
    domain_group_size: int
    reference_group_size: int
    max_attempts: int
    manifest_name: str
    workers: int = 0
    resume: bool = False
    limits: FeasibilityLimits = field(default_factory=FeasibilityLimits)
    pickup: PickupVariation = field(default_factory=PickupVariation)
    exploration: ExplorationConfig = field(default_factory=ExplorationConfig)
    action_interface: str = "motor_throttle"
    flight_stack: FlightStackConfig = field(default_factory=FlightStackConfig)
    keep_failed_episodes: bool = True
    fail_on_episode_error: bool = False
    backend: str = "numpy"
    collection: CollectionConfig = field(default_factory=CollectionConfig)

    heading_range_rad: float = 0.0
    reference_generator: str = "fourier"

    hover_altitude_m: tuple[float, float] | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "GenerationConfig":
        merged = dict(DEFAULT_CONFIG)
        merged.update(value)
        rates = merged.get("rates") or {}
        randomization = merged.get("randomization") or {}
        mixture = randomization.get("mixture")
        config = cls(
            output_dir=Path(merged["output_dir"]),
            hardware_config=Path(merged["hardware_config"]),
            simulation_config=Path(merged["simulation_config"]),
            num_trajectories=int(merged["num_trajectories"]),
            duration_s=float(merged["duration_s"]),
            seed=int(merged["seed"]),
            scenarios=tuple(merged["scenarios"]),
            rates=Rates(int(rates.get("physics_hz", 500)), int(rates.get("control_hz", 100)), int(rates.get("log_hz", 100))),
            randomization_profile=str(randomization.get("profile", "paper_broad")),
            randomization_mixture=dict(mixture) if mixture else None,
            domain_group_size=int(randomization.get("group_size", 4)),
            reference_group_size=int(merged.get("reference_group_size", 1)),
            max_attempts=int(merged.get("max_attempts", 3)),
            manifest_name=str(merged.get("manifest_name", "manifest.jsonl")),
            workers=int(merged.get("workers", 0)),
            resume=bool(merged.get("resume", False)),
            limits=FeasibilityLimits(**dict(merged.get("limits") or {})),
            pickup=PickupVariation(**dict(merged.get("pickup") or {})),
            exploration=ExplorationConfig(**dict(merged.get("exploration") or {})),
            action_interface=str(merged.get("action_interface", "motor_throttle")),
            flight_stack=FlightStackConfig(**dict(merged.get("flight_stack") or {})),
            keep_failed_episodes=bool(merged.get("keep_failed_episodes", True)),
            fail_on_episode_error=bool(merged.get("fail_on_episode_error", False)),
            backend=str(merged.get("backend", "numpy")),
            collection=CollectionConfig(**dict(merged.get("collection") or {})),
            heading_range_rad=float(merged.get("heading_range_rad", 0.0)),
            reference_generator=str(merged.get("reference_generator", "fourier")),
            hover_altitude_m=(tuple(float(v) for v in merged["hover_altitude_m"])
                              if merged.get("hover_altitude_m") is not None else None),
        )
        config.validate()
        return config

    def validate(self) -> None:
        self.rates.validate()
        if self.reference_generator not in ("fourier", "periodic_gp"):
            raise ValueError("reference_generator must be fourier or periodic_gp")
        if not 0. <= self.heading_range_rad <= np.pi:
            raise ValueError("heading_range_rad must be in [0, pi]")
        if self.hover_altitude_m is not None and not (len(self.hover_altitude_m) == 2
                                                      and 0. < self.hover_altitude_m[0] <= self.hover_altitude_m[1]):
            raise ValueError("hover_altitude_m must be [low, high] with 0 < low <= high")
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        if self.action_interface not in ("motor_throttle", "body_rate_thrust"):
            raise ValueError("action_interface must be motor_throttle or body_rate_thrust")
        if self.action_interface == "body_rate_thrust":
            self.flight_stack.check_rates(self.rates.physics_hz)
        self.exploration.check_rates(self.rates.control_hz)
        if self.num_trajectories < 1:
            raise ValueError("num_trajectories must be positive")
        if not np.isfinite(self.duration_s) or self.duration_s < 1.0:
            raise ValueError("duration_s must be at least 1.0")
        steps = self.duration_s * self.rates.physics_hz
        if not np.isclose(steps, round(steps)) or int(round(steps)) % self.rates.physics_per_log:
            raise ValueError("duration_s must contain whole physics steps and whole log intervals")
        if not self.scenarios or any(name not in SCENARIO_NAMES for name in self.scenarios):
            raise ValueError(f"scenarios must be selected from {SCENARIO_NAMES}")
        if any(name in ("grasping", "pick_and_place", "table_grasping", "table_pick_and_place") for name in self.scenarios) and self.duration_s < 8:
            raise ValueError("pickup scenarios require duration_s >= 8")
        if self.domain_group_size < 1 or self.reference_group_size < 1 or self.max_attempts < 1:
            raise ValueError("group sizes and max_attempts must be positive")
        if self.workers < 0:
            raise ValueError("workers must be non-negative (0 selects all cores)")
        for path in (self.hardware_config, self.simulation_config):
            if not path.is_file():
                raise ValueError(f"configuration file not found: {path}")
        if Path(self.manifest_name).name != self.manifest_name or not self.manifest_name.endswith(".jsonl"):
            raise ValueError("manifest_name must be a JSONL filename without directories")
        if self.collection.planner_mix():
            if self.action_interface != "body_rate_thrust" or self.rates.control_hz != self.rates.log_hz:
                raise ValueError("planner_mix collection needs body_rate_thrust commands logged at the control rate")
            self.collection.load_envelope()

    @property
    def resolved_workers(self) -> int:
        return self.workers if self.workers > 0 else max(1, os.cpu_count() or 1)

    def serializable(self) -> dict[str, Any]:
        return {
            "output_dir": str(self.output_dir),
            "hardware_config": str(self.hardware_config),
            "simulation_config": str(self.simulation_config),
            "num_trajectories": self.num_trajectories,
            "duration_s": self.duration_s,
            "seed": self.seed,
            "scenarios": list(self.scenarios),
            "rates": asdict(self.rates),
            "randomization": {
                "profile": self.randomization_profile,
                "mixture": dict(self.randomization_mixture) if self.randomization_mixture else None,
                "group_size": self.domain_group_size,
            },
            "reference_group_size": self.reference_group_size,
            "max_attempts": self.max_attempts,
            "manifest_name": self.manifest_name,
            "workers": self.workers,
            "resume": self.resume,
            "limits": asdict(self.limits),
            "pickup": asdict(self.pickup), "exploration": asdict(self.exploration),
            "action_interface": self.action_interface,
            "flight_stack": asdict(self.flight_stack),
            "keep_failed_episodes": self.keep_failed_episodes,
            "fail_on_episode_error": self.fail_on_episode_error,
            "backend": self.backend,
            "heading_range_rad": self.heading_range_rad,
            "reference_generator": self.reference_generator,
            **({"hover_altitude_m": list(self.hover_altitude_m)} if self.hover_altitude_m is not None else {}),
            **({"collection": self.collection.serializable()} if self.collection.planner_mix() else {}),
        }
