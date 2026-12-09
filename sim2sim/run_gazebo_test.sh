#!/usr/bin/env bash
set -uo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
PX4_DIR=${PX4_DIR:-$HOME/PX4-Autopilot}
BUILD=$PX4_DIR/build/px4_sitl_default
MODEL=tarot_arm_ros2
GENERATED=$REPO/sim2sim/generated/$MODEL
export JEPA_GAZEBO_PARAMS=$GENERATED/params.json
export HEADLESS=${HEADLESS:-1}
WORLD=${WORLD:-default}
JEPA_PYTHON=${JEPA_PYTHON:-$(command -v "${PYTHON:-python3}")}
JEPA_RUN=${JEPA_RUN:-$REPO/runs/jepa}
MPC_CONFIG=${MPC_CONFIG:-$REPO/configs/flight.yaml}
MPC_CHECKPOINT=${MPC_CHECKPOINT:-$REPO/runs/prober/wholebody_best.pt}
MPC_DEVICE=${MPC_DEVICE:-cpu}
MPC_MODEL=${MPC_MODEL:-}
for argument in "$@"; do
  case "$argument" in
    mpc_nominal) MPC_MODEL=nominal ;;
    mpc_wholebody) MPC_MODEL=wholebody ;;
    jepa|mpc_jepa) echo "Use --controller px4, mpc_nominal or mpc_wholebody" >&2; exit 2 ;;
  esac
done
LOG=$REPO/runs/gazebo_$(date +%Y%m%d_%H%M%S).npz
if [ $# -gt 0 ] && [[ "$1" == *.npz ]]; then LOG=$(realpath -m "$1"); shift; fi
[ ! -e "$LOG" ] || { echo "Recording exists: $LOG" >&2; exit 1; }
for file in "$JEPA_GAZEBO_PARAMS" "$BUILD/bin/px4" "$BUILD/rootfs/gz_env.sh" \
    "$PX4_DIR/Tools/simulation/gz/worlds/$WORLD.sdf"; do
  [ -f "$file" ] || { echo "Missing $file (run ./run.sh setup-gazebo)" >&2; exit 1; }
done
if [ "$MPC_MODEL" = wholebody ] && [ ! -f "$MPC_CHECKPOINT" ]; then
  echo "Missing prober checkpoint: $MPC_CHECKPOINT" >&2; exit 1
fi
source "$REPO/sim2sim/ros2_env.sh" || exit 1
for command in gz ros2 MicroXRCEAgent setsid; do
  command -v "$command" >/dev/null || { echo "Missing command: $command" >&2; exit 1; }
done
if gz topic -l 2>/dev/null | grep -q '^/clock'; then
  echo "A Gazebo simulation is already running; stop it before starting a trial" >&2; exit 1
fi
WORK=${LOG%.npz}_processes
ROOTFS=$REPO/sim2sim/px4_rootfs
mkdir -p "$WORK" "$ROOTFS" "$(dirname "$LOG")"
GROUPS_STARTED=()
start() {
  local name=$1; shift
  setsid "$@" >"$WORK/$name.log" 2>&1 </dev/null &
  GROUPS_STARTED+=($!)
}
cleanup() {
  for pid in "${GROUPS_STARTED[@]}"; do kill -TERM -- -"$pid" 2>/dev/null || true; done
  sleep 2
  for pid in "${GROUPS_STARTED[@]}"; do kill -KILL -- -"$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT TERM
wait_for() {
  local seconds=$1 what=$2; shift 2
  for ((i=0; i<seconds; i++)); do "$@" >/dev/null 2>&1 && return 0; sleep 1; done
  echo "Timed out waiting for $what; see $WORK" >&2; exit 1
}
start robot_state_publisher ros2 run robot_state_publisher robot_state_publisher \
  --ros-args --params-file "$GENERATED/robot_state_publisher.yaml"
cp -f "$BUILD/rootfs/gz_env.sh" "$ROOTFS/gz_env.sh" || exit 1
start px4 env PX4_SYS_AUTOSTART=4026 PX4_SIM_MODEL=gz_$MODEL PX4_GZ_WORLD="$WORLD" \
  "$BUILD/bin/px4" -d -w "$ROOTFS" "$BUILD/etc"
wait_for 90 "the Tarot model" bash -c 'gz topic -l | grep -q "/tarot_arm_ros2_0/command/motor_speed"'
start agent MicroXRCEAgent udp4 -p 8888
start bridge ros2 run ros_gz_bridge parameter_bridge \
  '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock' \
  "/world/$WORLD/model/${MODEL}_0/link/base_link/sensor/imu_sensor/imu@sensor_msgs/msg/Imu[gz.msgs.IMU" \
  "/model/${MODEL}_0/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry" \
  "/model/${MODEL}_0/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model" \
  "/${MODEL}_0/command/motor_speed@actuator_msgs/msg/Actuators[gz.msgs.Actuators" \
  --ros-args -r "/world/$WORLD/model/${MODEL}_0/link/base_link/sensor/imu_sensor/imu:=/jepa/imu" \
  -r "/model/${MODEL}_0/odometry:=/jepa/odometry" -r "/model/${MODEL}_0/joint_state:=/jepa/joint_state" \
  -r "/${MODEL}_0/command/motor_speed:=/jepa/motor_speed_cmd"
ros2 run controller_manager spawner joint_state_broadcaster arm_controller gripper_controller \
  -c /controller_manager --controller-manager-timeout 60 >"$WORK/spawner.log" 2>&1 || exit 1
ros2 run controller_manager spawner arm_trajectory_controller --inactive -c /controller_manager \
  >>"$WORK/spawner.log" 2>&1 || exit 1
start arm_interface /usr/bin/python3 "$REPO/sim2sim/ros2/arm_interface.py"
start recorder /usr/bin/python3 "$REPO/sim2sim/ros2/recorder.py" --output "$LOG"
RECORDER=${GROUPS_STARTED[-1]}
if [ -n "$MPC_MODEL" ]; then
  start policy_server env -u PYTHONPATH PYTHONNOUSERSITE=1 "$JEPA_PYTHON" "$REPO/mpc.py" serve \
    --run "$JEPA_RUN" --model "$MPC_MODEL" --config "$MPC_CONFIG" --checkpoint "$MPC_CHECKPOINT" \
    --device "$MPC_DEVICE" --threads "${MPC_THREADS:-1}" --log "$WORK/mpc_diagnostics.jsonl" \
    --min-answer-ms "${MPC_MIN_ANSWER_MS:-14}"
  wait_for 180 "the MPC server" grep -q listening "$WORK/policy_server.log"
fi
wait_for 60 "PX4 topics" bash -c 'ros2 topic list --no-daemon | grep -q /fmu/out/vehicle_status'
/usr/bin/python3 "$REPO/sim2sim/ros2/test_flight.py" "$@" 2>&1 | tee "$WORK/test_flight.log"
FLIGHT_EXIT=${PIPESTATUS[0]}
[ "$FLIGHT_EXIT" -eq 0 ] || exit "$FLIGHT_EXIT"
for ((i=0; i<30; i++)); do kill -0 "$RECORDER" 2>/dev/null || break; sleep 1; done
sleep 2
ULOG=$(ls -t "$ROOTFS"/log/*/*.ulg 2>/dev/null | head -1)
[ -z "$ULOG" ] || cp -f "$ULOG" "${LOG%.npz}_px4.ulg"
[ -f "$LOG" ] || { echo "No recording; see $WORK/recorder.log" >&2; exit 1; }
echo "Recorded $LOG"
