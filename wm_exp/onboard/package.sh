#!/usr/bin/env bash
# Builds an onboard package for the Orin with one of this repository's models: dist/onboard_<name>_<date>/
# and its zip. Same layout as the base repository's onboard/package.sh, plus this repository's model code and
# planner wrapper (mpc/wm_exp/), the flight configs with the planner response G (mpc/configs/) and the chosen
# weights (mpc/model/).
#   onboard/package.sh [--variant hybrid] [--seed 0] [--recording FILE]   # shipped weights/<variant>/seed<k>/
#   onboard/package.sh --model DIR [--recording FILE]                     # DIR holds jepa/, prober/, planner.json
# --recording: a Gazebo flight's request log (<run>_processes/mpc_diagnostics.npz) with the same model and
# configs/flight_armfrozen.yaml, replayed on the Orin by dry_run.py.
# Environment: PRO_ROOT (default: the base repository this folder sits in), PYTHON (default python3), ACADOS_SOURCE_DIR.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
PRO_ROOT=$(cd "${PRO_ROOT:-$REPO/..}" && pwd)
PYTHON=${PYTHON:-python3}
VARIANT=hybrid
SEED=0
RECORDING=
W=
while [ $# -gt 0 ]; do
  case "$1" in
    --variant) VARIANT=$2; shift 2 ;;
    --seed) SEED=$2; shift 2 ;;
    --model) W=$(cd "$2" && pwd); shift 2 ;;
    --recording) RECORDING=$(cd "$(dirname "$2")" && pwd)/$(basename "$2"); shift 2 ;;
    -h|--help) sed -n 2,11p "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done
if [ -n "$W" ]; then
  NAME=$(basename "$W")
else
  W=$REPO/weights/$VARIANT/seed$SEED
  NAME=${VARIANT}_seed${SEED}
fi
for f in jepa/checkpoints/pretrain_best.pt prober/wholebody_best.pt planner.json; do
  [ -f "$W/$f" ] || { echo "missing $W/$f" >&2; exit 1; }
done
STAGE=$REPO/dist/onboard_${NAME}_$(date +%Y%m%d)
M=$STAGE/mpc
rm -rf "$STAGE"
mkdir -p "$M/configs" "$M/sim2sim" "$M/model" "$M/wm_exp/onboard" "$STAGE/ros2"

# base repository files, as its package.sh copies them (its flight configs are replaced by ours below)
cd "$PRO_ROOT"
cp onboard/README.md onboard/requirements.txt "$STAGE/"
cp onboard/ros2/tarot_mpc_flight.py onboard/ros2/px4_inputs.py onboard/ros2/arm_follow.py \
  sim2sim/ros2/mpc_jepa_client.py "$STAGE/ros2/"
cp mpc.py mpc_acados.py mpc_acados_block.py fast_learned.py onboard/dry_run.py onboard/profile_planner.py "$M/"
cp sim2sim/mpc_jepa_server.py sim2sim/transport.py "$M/sim2sim/"
cp -r configs/hardware configs/vehicle.json "$M/configs/"
for pkg in JEPA datagen phy_simulator; do
  rsync -a --prune-empty-dirs --exclude "__pycache__" --include "*/" --include "*.py" --exclude "*" "$pkg/" "$M/$pkg/"
done
[ -z "$RECORDING" ] || cp "$RECORDING" "$M/recording.npz"

# this repository: flight configs, model code, planner wrapper, weights
cp "$REPO"/config/flight/flight.yaml "$REPO"/config/flight/flight_armfrozen.yaml \
  "$REPO"/config/flight/flight_r2.yaml "$REPO"/config/flight/flight_r2_armfrozen.yaml "$M/configs/"
rsync -a --exclude "__pycache__" "$REPO/model/" "$M/wm_exp/model/"
cp "$HERE/wm_planner.py" "$HERE/fast_learned_parts.py" "$M/wm_exp/onboard/"
cp "$REPO/README.md" "$STAGE/README_wm_exp.md"
# the files the planner reads, as in weights/<variant>/seed<k>/ (a training folder also holds caches and checkpoints)
mkdir -p "$M/model/jepa/checkpoints" "$M/model/prober"
cp "$W/jepa/checkpoints/pretrain_best.pt" "$M/model/jepa/checkpoints/"
cp "$W/prober/wholebody_best.pt" "$M/model/prober/"
for f in jepa/config.resolved.yaml jepa/data_index.json prober/config.resolved.yaml prober/wholebody_prediction_test.json; do
  [ ! -f "$W/$f" ] || cp "$W/$f" "$M/model/$f"
done
cp "$W/planner.json" "$M/model/"
printf '{"model": "%s"}\n' "$NAME" > "$M/model/MODEL.json"

# block solvers' C sources, input statistics and provenance, built with the patched planner
CUDA_VISIBLE_DEVICES= PRO_ROOT="$PRO_ROOT" "$PYTHON" "$HERE/wm_planner.py" run "$HERE/package_solvers.py" \
  --output "$STAGE" --run "$M/model/jepa" --checkpoint "$M/model/prober/wholebody_best.pt"
(cd "$REPO/dist" && rm -f "$(basename "$STAGE").zip" && zip -qr "$(basename "$STAGE").zip" "$(basename "$STAGE")")
echo "wrote $STAGE and $STAGE.zip ($(du -h "$STAGE.zip" | cut -f1))"
