"""Second half of onboard/package.sh: the block solvers' generated C sources, the flight client's input statistics
and PROVENANCE.json for a package with one of this repository's models.

Called by package.sh through ``onboard/wm_planner.py run`` (working directory: the base repository), so the flight
configs with a ``wm_planner`` section are read and the world model loads with this repository's code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import torch

from mpc import WorldContext, load_vehicle, make_planner, read_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True, help="package folder (holds mpc/ and ros2/)")
    parser.add_argument("--run", type=Path, required=True, help="the package's model/jepa folder")
    parser.add_argument("--checkpoint", type=Path, required=True, help="the package's whole-body prober")
    args = parser.parse_args()
    stage, out = args.output, args.output / "mpc"
    meta = torch.load(args.run / "checkpoints/pretrain_best.pt", map_location="cpu", weights_only=False)
    prober = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    solvers, world = {}, None
    for name in ("flight.yaml", "flight_armfrozen.yaml", "flight_r2.yaml", "flight_r2_armfrozen.yaml"):
        config = read_config(out / "configs" / name)
        sheet, _ = load_vehicle(config)
        world = WorldContext(args.run, config, "cpu")
        planner, _ = make_planner("wholebody", args.checkpoint, world, config, sheet, "cpu")
        source = Path(planner.solver_dir).resolve()
        relative = source.relative_to(Path.cwd().resolve())
        destination = out / relative
        if not destination.exists():
            shutil.copytree(source / "c_generated_code", destination / "c_generated_code",
                            ignore=shutil.ignore_patterns("*.o", "*.so"))
            shutil.copy(source / "ocp.json", destination / "ocp.json")
            (destination / "built").touch()
        solvers[name] = str(relative)
    stats = {"model": f"{args.run.parent.name} step {meta['step']}", "names": list(world.names),
             "mean": world.stats["observation_mean"].tolist(), "std": world.stats["observation_std"].tolist()}
    (stage / "ros2/input_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    model = meta["config"]["model"]
    provenance = {"model": json.loads((out / "model/MODEL.json").read_text()), "jepa_step": meta["step"],
                  "jepa_sha256": hashlib.sha256((args.run / "checkpoints/pretrain_best.pt").read_bytes()).hexdigest(),
                  "inputs": list(world.names), "history": meta["history"], "latent_dim": model["latent_dim"],
                  "prober_settings": prober["settings"], "solvers": solvers,
                  "recording": (out / "recording.npz").exists(),
                  "base_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
    (stage / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"model {provenance['model']['model']} step {meta['step']}, "
          f"solvers {', '.join(sorted(set(solvers.values())))}")


if __name__ == "__main__":
    main()
