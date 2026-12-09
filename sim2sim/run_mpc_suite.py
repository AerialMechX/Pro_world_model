'Serial, recorded PX4/Gazebo comparisons. No hardware connection is used.'
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mpc import load_vehicle, read_config, sha256
from sim2sim.compare_flights import PHASES, load_flight, metrics

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new directory; refuses to overwrite a prior suite")
    parser.add_argument("--run", type=Path, default=ROOT/"runs/jepa")
    parser.add_argument("--config", type=Path, default=ROOT/"configs/gazebo.yaml")
    parser.add_argument("--checkpoint", type=Path, default=ROOT/"runs/prober/wholebody_best.pt",
                        help="whole-body prober checkpoint (wholebody_best.pt)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--controllers", nargs="+", choices=("px4", "mpc_nominal", "mpc_wholebody"),
                        default=["px4", "mpc_wholebody"])
    parser.add_argument("--trajectories", nargs="+", choices=("original", "circle", "figure8", "helix"), default=["circle", "figure8", "helix"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--arm-only", type=float, default=8.)
    parser.add_argument("--combined", type=float, default=20.)
    parser.add_argument("--arm-wide-cycles", type=int, default=0)
    args = parser.parse_args(argv)
    for key in ("controllers", "trajectories", "seeds"):
        if len(set(getattr(args, key))) != len(getattr(args, key)):
            parser.error(f"{key} must not contain duplicates")
    if "mpc_wholebody" in args.controllers and not args.checkpoint.is_file():
        parser.error(f"missing checkpoint: {args.checkpoint}")
    if min(args.arm_only, args.combined) <= 0 or args.arm_wide_cycles < 0:
        parser.error("positive phase durations and nonnegative wide-arm cycles required")
    config = read_config(args.config)
    if config.solver != "sampling" and "mpc_nominal" in args.controllers:
        parser.error("mpc_nominal requires --config configs/mpc.yaml")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    sheet, _ = load_vehicle(config)
    env = {**os.environ, "HEADLESS": "1", "JEPA_RUN": str(args.run.resolve()), "MPC_CONFIG": str(args.config.resolve()),
           "MPC_CHECKPOINT": str(args.checkpoint.resolve()), "MPC_DEVICE": args.device,
           "JEPA_PYTHON": sys.executable, "MPLCONFIGDIR": str(ROOT / ".cache" / "matplotlib"), "ARM_STACK": "tarot"}

    result = {"config": asdict(config), "world_sha256": (sha256(args.run/"checkpoints/pretrain_best.pt")
                  if (args.run/"checkpoints/pretrain_best.pt").exists() else None),
              "physical_sha256": sha256(args.checkpoint) if args.checkpoint.exists() else None,
              "feedback": "px4", "reference_seed_is_not_a_simulator_noise_seed": True,
              "status": "running", "trials": [], "paired_changes": []}
    def save():
        (args.output/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
    save()
    for trajectory in args.trajectories:
        for seed in args.seeds:
            paired = {}
            for controller in args.controllers:
                stem = f"{trajectory}_seed{seed}_{controller}"
                path = args.output/f"{stem}.npz"
                command = [str(ROOT/"sim2sim/run_gazebo_test.sh"), str(path), "--controller", controller,
                           "--feedback", "px4", "--trajectory", trajectory, "--trajectory-seed", str(seed),
                           "--arm-only", str(args.arm_only), "--combined", str(args.combined),
                           "--arm-wide-cycles", str(args.arm_wide_cycles), "--agile", "0"]
                print(f"Running {stem}", flush=True)
                with (args.output/f"{stem}_launcher.log").open("w") as log:
                    process = subprocess.run(command, cwd=ROOT, env={**env, "MPC_MODEL": "" if controller == "px4" else controller[4:]},
                                             stdout=log, stderr=subprocess.STDOUT)
                entry = {"trajectory": trajectory, "seed": seed, "controller": controller, "log": str(path),
                         "launcher_exit": process.returncode, "completed": False, "controller_success": False}
                try:
                    with np.load(path) as data:
                        entry["completed"] = process.returncode == 0 and "done" in data["phase_name"]
                    flight = load_flight(path, sheet)
                    entry.update(metrics=metrics(flight, np.isin(flight["phase"], PHASES)),
                                 controller_fractions=flight["controller_fractions"], controller_events=flight["controller_events"])
                    fraction = flight["controller_fractions"].get(controller, 0.)
                    entry["controller_success"] = bool(entry["completed"] and fraction >= .995)
                    paired[controller] = entry
                except (OSError, ValueError, KeyError) as error:
                    entry["scoring_error"] = str(error)
                result["trials"].append(entry)
                save()
                print(f"{stem}: completed={entry['completed']}, controller_success={entry['controller_success']}", flush=True)
            if "px4" in paired:
                base = paired["px4"]["metrics"]
                for name, trial in paired.items():
                    if name == "px4":
                        continue
                    result["paired_changes"].append({"trajectory": trajectory, "seed": seed, "controller": name,
                        "valid_controller_comparison": trial["controller_success"] and paired["px4"]["controller_success"],
                        "includes_fallback": trial["controller_fractions"].get("fallback", 0.) > 0.,
                        "improvement_percent": {key: 100.*(base[key]-trial["metrics"][key])/base[key] if base[key] > 0. else None
                                                for key in ("position_error_rms_m", "end_effector_error_rms_m", "velocity_error_rms_mps",
                                                            "command_rate_step_rms_radps", "command_thrust_step_rms_n")}})
            save()
    result["status"] = "completed"
    result["success_count"] = sum(t["controller_success"] for t in result["trials"])
    save()
    print(f"Written {args.output/'summary.json'}", flush=True)
    return 0 if result["success_count"] == len(result["trials"]) else 1

if __name__ == "__main__":
    raise SystemExit(main())
