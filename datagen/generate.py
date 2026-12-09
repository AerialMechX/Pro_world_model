"""Command-line entry point for trajectory generation.

    python3 -m datagen.generate --config configs/datagen/example.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from .config import BACKENDS, GenerationConfig
from .randomization import PROFILE_DIRECTORY
from .runner import generate_dataset
from .scenarios import SCENARIO_NAMES

__all__ = ["build_parser", "main", "resolve_config"]

def _parse_scenarios(value: str) -> list[str]:
    names = [item.strip() for item in value.split(",") if item.strip()]
    return list(SCENARIO_NAMES) if names == ["all"] else names

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="generation YAML (configs/datagen/*.yaml)")
    parser.add_argument("--hardware", type=Path, help="hardware YAML (default configs/hardware/tarot_real.yaml)")
    parser.add_argument("--simulation", type=Path, help="simulation YAML (default configs/simulation/default.yaml)")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--num-trajectories", type=int)
    parser.add_argument("--duration-s", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--scenarios", type=_parse_scenarios, help="comma-separated names, or 'all'")
    parser.add_argument("--randomization", help=f"profile name or path; available: "
                        f"{sorted(path.stem for path in PROFILE_DIRECTORY.glob('*.yaml'))}")
    parser.add_argument("--physics-hz", type=int)
    parser.add_argument("--control-hz", type=int)
    parser.add_argument("--log-hz", type=int)
    parser.add_argument("--domain-group-size", type=int)
    parser.add_argument("--workers", type=int, help="worker processes; 0 uses every core")
    parser.add_argument("--backend", choices=BACKENDS,
                        help="simulation backend (default numpy, the reference; numba is the compiled equivalent)")
    parser.add_argument("--action-interface", choices=("motor_throttle", "body_rate_thrust"))
    parser.add_argument("--resume", action="store_true", help="continue an existing output directory")
    parser.add_argument("--strict", action="store_true", help="return an error if any episode fails")
    parser.add_argument("--no-exploration", action="store_true", help="disable smooth actuator perturbations")
    parser.add_argument("--smoke", action="store_true", help="one short trajectory per selected scenario")
    return parser

def resolve_config(arguments: argparse.Namespace) -> GenerationConfig:
    data: dict[str, Any] = {}
    if arguments.config:
        loaded = yaml.safe_load(Path(arguments.config).read_text()) or {}
        if not isinstance(loaded, Mapping):
            raise ValueError("generation YAML must be a mapping")
        data.update(loaded)
    for key, value in (("hardware_config", arguments.hardware), ("simulation_config", arguments.simulation),
                       ("output_dir", arguments.output_dir), ("num_trajectories", arguments.num_trajectories),
                       ("duration_s", arguments.duration_s), ("seed", arguments.seed),
                       ("scenarios", arguments.scenarios), ("workers", arguments.workers),
                       ("backend", arguments.backend), ("action_interface", arguments.action_interface)):
        if value is not None:
            data[key] = value
    if arguments.resume:
        data["resume"] = True
    if arguments.strict:
        data["fail_on_episode_error"] = True
    if arguments.no_exploration:
        data["exploration"] = {**data.get("exploration",{}), "enabled":False}
    randomization = dict(data.get("randomization") or {})
    if arguments.randomization is not None:
        randomization["profile"] = arguments.randomization
    if arguments.domain_group_size is not None:
        randomization["group_size"] = arguments.domain_group_size
    if randomization:
        data["randomization"] = randomization
    rates = dict(data.get("rates") or {})
    for key, value in (("physics_hz", arguments.physics_hz), ("control_hz", arguments.control_hz),
                       ("log_hz", arguments.log_hz)):
        if value is not None:
            rates[key] = value
    if rates:
        data["rates"] = rates
    if arguments.smoke:
        from .config import DEFAULT_CONFIG
        scenarios = data.get("scenarios", DEFAULT_CONFIG["scenarios"])
        data.update({"num_trajectories": len(scenarios), "duration_s": arguments.duration_s if arguments.duration_s is not None else 8.0, "reference_group_size": 1})
        data["randomization"] = {**data.get("randomization", {}), "group_size": 1}
    return GenerationConfig.from_mapping(data)

def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        config = resolve_config(arguments)
        paths = generate_dataset(config)
    except (FileNotFoundError, FileExistsError, ImportError, RuntimeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    print(f"generated {len(paths)} trajectories in {config.output_dir}")
    return 0

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
