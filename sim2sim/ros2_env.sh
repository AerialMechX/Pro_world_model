# Source after installing ROS 2 Humble, gz_ros2_control and matching px4_msgs.
_ros2_env_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
_ros2_env_gz=${GZ_ROS2_CONTROL_WS:-$HOME/gz_ros2_control}
case $- in *u*) _ros2_env_nounset=1 ;; *) _ros2_env_nounset=0 ;; esac
set +u
for _ros2_setup in /opt/ros/humble/setup.bash "$_ros2_env_gz/install/setup.bash" \
    "${PX4_WS:-$HOME/px4_ws}/install/setup.bash" "$_ros2_env_repo/sim2sim/ros2_ws/install/setup.bash"; do
  if [ ! -f "$_ros2_setup" ]; then
    echo "Missing ROS setup: $_ros2_setup (run ./run.sh setup-gazebo)" >&2
    [ "$_ros2_env_nounset" = 0 ] || set -u
    return 1
  fi
  source "$_ros2_setup" || return 1
done
[ "$_ros2_env_nounset" = 0 ] || set -u
export GZ_VERSION=harmonic
export GZ_SIM_SYSTEM_PLUGIN_PATH=$_ros2_env_gz/install/gz_ros2_control/lib${GZ_SIM_SYSTEM_PLUGIN_PATH:+:$GZ_SIM_SYSTEM_PLUGIN_PATH}
export GZ_SIM_RESOURCE_PATH=${PX4_DIR:-$HOME/PX4-Autopilot}/Tools/simulation/gz/models
unset _ros2_env_repo _ros2_env_gz _ros2_env_nounset _ros2_setup
