#!/usr/bin/env bash
# Builds the onboard package for the Orin: dist/onboard_<date>/ and dist/onboard_<date>.zip.
#   ./run.sh package                                            # runs/jepa and runs/prober/wholebody_best.pt
#   ./run.sh package --run DIR --checkpoint FILE --recording FILE
# --recording: a Gazebo flight's request log (<run>_processes/mpc_diagnostics.npz) of the same model and
# flight config, replayed by dry_run.py. The package holds the code, both flight configs, the model, the
# block solver's generated C sources (built on the Orin with make) and the flight client's input_stats.json.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON=${PYTHON:-python3}
RUN=runs/jepa
CHECKPOINT=runs/prober/wholebody_best.pt
RECORDING=
while [ $# -gt 0 ]; do
  case "$1" in
    --run) RUN=$2; shift 2 ;;
    --checkpoint) CHECKPOINT=$2; shift 2 ;;
    --recording) RECORDING=$2; shift 2 ;;
    -h|--help) sed -n 2,7p "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done
STAGE=dist/onboard_$(date +%Y%m%d)
M=$STAGE/mpc
rm -rf "$STAGE"
mkdir -p "$M/configs" "$M/sim2sim" "$STAGE/ros2"
cp onboard/README.md onboard/requirements.txt "$STAGE/"
cp onboard/ros2/tarot_mpc_flight.py onboard/ros2/px4_inputs.py onboard/ros2/arm_follow.py \
  sim2sim/ros2/mpc_jepa_client.py "$STAGE/ros2/"
cp mpc.py mpc_acados.py mpc_acados_block.py fast_learned.py onboard/dry_run.py onboard/profile_planner.py "$M/"
cp sim2sim/mpc_jepa_server.py sim2sim/transport.py "$M/sim2sim/"
cp -r configs/hardware configs/flight.yaml configs/flight_armfrozen.yaml configs/vehicle.json "$M/configs/"
for pkg in JEPA datagen phy_simulator; do
  rsync -a --prune-empty-dirs --exclude "__pycache__" --include "*/" --include "*.py" --exclude "*" "$pkg/" "$M/$pkg/"
done
[ -z "$RECORDING" ] || cp "$RECORDING" "$M/recording.npz"

CUDA_VISIBLE_DEVICES= "$PYTHON" - "$RUN" "$CHECKPOINT" "$STAGE" <<'EOF'
import hashlib, json, shutil, subprocess, sys
from pathlib import Path
import torch
run, checkpoint, stage = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out = stage / "mpc"
# JEPA checkpoint without optimizer and RNG state, and the prober re-linked to it
meta = torch.load(run / "checkpoints/pretrain_best.pt", map_location="cpu", weights_only=False)
slim = {k: v for k, v in meta.items() if k not in ("optimizer", "scheduler", "sampler", "rng")}
target = out / "model/jepa/checkpoints/pretrain_best.pt"
target.parent.mkdir(parents=True)
torch.save(slim, target)
torch.load(target, map_location="cpu", weights_only=True)
sha = hashlib.sha256(target.read_bytes()).hexdigest()
prober = torch.load(checkpoint, map_location="cpu", weights_only=False)
if prober["world_origin"]["step"] != meta["step"]:
    raise SystemExit("the prober belongs to another JEPA checkpoint")
prober["world_origin"] = {**prober["world_origin"], "sha256": sha, "path": "model/jepa/checkpoints/pretrain_best.pt"}
(out / "model/prober").mkdir(parents=True)
torch.save(prober, out / "model/prober/wholebody_best.pt")

sys.path.insert(0, str(Path.cwd()))
from mpc import WorldContext, load_vehicle, make_planner, read_config
solvers = {}
for name in ("flight.yaml", "flight_armfrozen.yaml"):
    config = read_config(Path("configs") / name)
    sheet, _ = load_vehicle(config)
    world = WorldContext(run, config, "cpu")
    planner, _ = make_planner("wholebody", checkpoint, world, config, sheet, "cpu")
    source = Path(planner.solver_dir).resolve()
    relative = source.relative_to(Path.cwd().resolve())
    destination = out / relative
    if not destination.exists():
        shutil.copytree(source / "c_generated_code", destination / "c_generated_code",
                        ignore=shutil.ignore_patterns("*.o", "*.so"))
        shutil.copy(source / "ocp.json", destination / "ocp.json")
        (destination / "built").touch()
    solvers[name] = str(relative)
stats = {"model": f"{run} step {meta['step']}", "names": list(world.names),
         "mean": world.stats["observation_mean"].tolist(), "std": world.stats["observation_std"].tolist()}
(stage / "ros2/input_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
model = meta["config"]["model"]
provenance = {"jepa_run": str(run), "jepa_step": meta["step"], "jepa_sha256_packaged": sha, "prober": str(checkpoint),
              "inputs": list(world.names), "latent_dim": model["latent_dim"], "prober_settings": prober["settings"],
              "solvers": solvers, "recording": (out / "recording.npz").exists(),
              "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
(stage / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n")
print(f"model {run} step {meta['step']}, solver {', '.join(sorted(set(solvers.values())))}")
EOF
(cd dist && rm -f "$(basename "$STAGE").zip" && zip -qr "$(basename "$STAGE").zip" "$(basename "$STAGE")")
echo "wrote $STAGE and $STAGE.zip ($(du -h "$STAGE.zip" | cut -f1))"
