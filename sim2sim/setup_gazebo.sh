#!/usr/bin/env bash
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
export PX4_DIR=${PX4_DIR:-$HOME/PX4-Autopilot}
GZ_ROS2_CONTROL_WS=${GZ_ROS2_CONTROL_WS:-$HOME/gz_ros2_control}
PX4_WS=${PX4_WS:-$HOME/px4_ws}
TRAIN_PY=$(command -v "${PYTHON:-python3}")
for file in /opt/ros/humble/setup.bash "$GZ_ROS2_CONTROL_WS/install/setup.bash" "$PX4_WS/install/setup.bash" \
            "$PX4_DIR/Tools/simulation/gz/models/x500_base/model.sdf"; do
  [ -f "$file" ] || { echo "Missing prerequisite: $file" >&2; exit 1; }
done
"$TRAIN_PY" sim2sim/generate_tarot_model.py
"$TRAIN_PY" sim2sim/configure_rate_setpoint_dds.py --px4-dir "$PX4_DIR" --write
make -C "$PX4_DIR" px4_sitl_default
set +u
source /opt/ros/humble/setup.bash
source "$GZ_ROS2_CONTROL_WS/install/setup.bash"
source "$PX4_WS/install/setup.bash"
set -u
cd "$REPO/sim2sim/ros2_ws"
/usr/bin/python3 -m colcon build --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 -DPYTHON_EXECUTABLE=/usr/bin/python3
