#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON=${PYTHON:-python3}
export MPLCONFIGDIR=${MPLCONFIGDIR:-$PWD/.cache/matplotlib}
stage=${1:-help}
[ $# -eq 0 ] || shift
case "$stage" in
  data) exec "$PYTHON" -m datagen.generate --config configs/datagen.yaml "$@" ;;
  validate) exec "$PYTHON" -m datagen.validate data/trajectories "$@" ;;
  split) exec "$PYTHON" -m datagen.split --config configs/jepa.yaml "$@" ;;
  jepa) exec "$PYTHON" -m JEPA.train pretrain --config configs/jepa.yaml "$@" ;;
  prober) exec "$PYTHON" mpc.py train-prober "$@" ;;
  evaluate) exec "$PYTHON" mpc.py evaluate-prober "$@" ;;
  benchmark) exec "$PYTHON" mpc.py benchmark --config configs/flight.yaml "$@" ;;
  simulate) exec "$PYTHON" mpc.py simulate --config configs/flight.yaml "$@" ;;
  setup-gazebo) exec bash sim2sim/setup_gazebo.sh "$@" ;;
  gazebo) exec "$PYTHON" sim2sim/run_mpc_suite.py --output "runs/gazebo_$(date +%Y%m%d_%H%M%S)" "$@" ;;
  package) PYTHON="$PYTHON" exec bash onboard/package.sh "$@" ;;
  help|--help|-h)
    cat <<'HELP'
Usage: ./run.sh STAGE [options]

  data          Generate 20,000 Tarot trajectories (default: 4 workers).
  validate      Check generated archives.
  split         Save grouped 80/10/10 train/validation/test episode lists.
  jepa          Pretrain the latent world model (40,000 steps).
  prober        Train the frozen-world whole-body prober (6,000 steps).
  evaluate      Evaluate the prober on validation and test episodes.
  benchmark     Measure the flight controller's solve time.
  simulate      Fly the controller on the training simulator (closed loop, delays, pushes).
  setup-gazebo  Generate/install the Tarot model and build PX4 + servo plugin.
  gazebo        Run PX4 and learned MPC trials; write recordings + summary.json.
  package       Build the Orin flight package in dist/ (see onboard/README.md).

Run stages in the order above. Append --help to inspect a Python stage's options.
The split file references whole episodes; data is not duplicated into three folders.
Prober training also writes validation/test reports. It evaluates up to 300 episodes
per split by default; use --eval-episodes 20000 to score every held-out episode.

Examples:
  ./run.sh data --workers 8
  ./run.sh data --resume
  ./run.sh jepa --resume
  ./run.sh prober --device cuda
  ./run.sh simulate --domain id --domain-seed 100 --actuation-delay 3
  ./run.sh gazebo --trajectories circle --seeds 0 --combined 12
  ./run.sh package --recording runs/gazebo_<time>/<flight>_processes/mpc_diagnostics.npz

Gazebo prerequisites: Linux, ROS 2 Humble, Gazebo Harmonic, PX4 SITL,
MicroXRCEAgent, matching px4_msgs, ros_gz_bridge, gz_ros2_control, and acados.
Paths: PX4_DIR=$HOME/PX4-Autopilot, PX4_WS=$HOME/px4_ws,
GZ_ROS2_CONTROL_WS=$HOME/gz_ros2_control; override them if needed.
acados: build at $ACADOS_SOURCE_DIR (default $HOME/acados), then install its
Python interface: python -m pip install -e "$HOME/acados/interfaces/acados_template"
Use Python 3.12+ with requirements.txt. PYTHON selects the training interpreter;
ROS nodes use /usr/bin/python3. Data, checkpoints and logs are ignored by Git.
HELP
    ;;
  *) echo "Unknown stage: $stage (use ./run.sh --help)" >&2; exit 2 ;;
esac
