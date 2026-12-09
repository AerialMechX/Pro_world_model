// ros2_control hardware for gz_ros2_control: Dynamixel servos simulated inside Gazebo's physics step.
//
// The robot's controllers (controller_manager, joint_state_broadcaster, forward or trajectory
// controllers) talk to the same interfaces as on the real arm:
//   command  position (goal, rad)
//   state    position, velocity, effort (motor torque, N*m), current (A), goal_position (rad, latched)
//
// gz_ros2_control calls write() before every physics step and read()/update() at the controller
// rate. write() runs the training simulator's servo law (servo_law.hpp) on the joint state of that
// step and applies the torque with JointForceCmd, so the arm's reaction torques on the vehicle are
// physical. The stock GazeboSimSystem commands a joint velocity for a position goal instead, which
// moves the arm kinematically.
//
// Per joint, from the <ros2_control> URDF block:
//   <param name="stall_torque">, no_load_speed, stall_current, current_limit, kp, kd, ki,
//   viscous_friction, coulomb_friction, friction_smoothing_velocity, profile_velocity,
//   profile_acceleration, lower_limit, upper_limit, bus_rate, command_latency,
//   end_stop_stiffness, end_stop_damping, end_stop_transition   (servo_law.hpp, SI units)
//   <param name="implicit_damping">  N*m*s/rad the SDF joint <damping> already applies
//   <param name="coulomb_in_law">    false when the SDF joint <friction> carries the Coulomb term
//   <param name="mimic">, <param name="multiplier">   a passive joint geared to another joint
//   <state_interface name="position"><param name="initial_value">  the spawn pose, held until a goal arrives
//
// The linear damping (back-EMF and viscous friction) is moved into the SDF joint damping, which the
// physics engine integrates implicitly: at Gazebo's 4 ms step the explicit back-EMF term alone
// would be close to unstable on the light forearm. write() adds implicit_damping * qd back to the
// law's torque, so the sum is the training law with that term implicit.

#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <gz/sim/components/Joint.hh>
#include <gz/sim/components/JointForceCmd.hh>
#include <gz/sim/components/JointPosition.hh>
#include <gz/sim/components/JointPositionReset.hh>
#include <gz/sim/components/JointVelocity.hh>
#include <gz/sim/components/JointVelocityCmd.hh>

#include "aerial_arm_gz/servo_law.hpp"
#include "gz_ros2_control/gz_system_interface.hpp"
#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace aerial_arm_gz
{
using CallbackReturn = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;

class DynamixelServoSystem : public gz_ros2_control::GazeboSimSystemInterface
{
public:
  bool initSim(
    rclcpp::Node::SharedPtr & model_nh,
    std::map<std::string, sim::Entity> & joints,
    const hardware_interface::HardwareInfo & hardware_info,
    sim::EntityComponentManager & ecm,
    int & update_rate) override;

  CallbackReturn on_init(const hardware_interface::HardwareInfo & info) override
  {
    if (hardware_interface::SystemInterface::on_init(info) != CallbackReturn::SUCCESS) {
      return CallbackReturn::ERROR;
    }
    return CallbackReturn::SUCCESS;
  }

  std::vector<hardware_interface::StateInterface> export_state_interfaces() override
  {
    return std::move(state_interfaces_);
  }

  std::vector<hardware_interface::CommandInterface> export_command_interfaces() override
  {
    return std::move(command_interfaces_);
  }

  hardware_interface::return_type read(const rclcpp::Time & time, const rclcpp::Duration & period) override;
  hardware_interface::return_type write(const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  struct Joint
  {
    std::string name;
    sim::Entity entity{sim::kNullEntity};
    ServoParameters servo;
    bool driven{false};               // has a position command interface
    int mimic{-1};                    // index of the joint this one is geared to
    double multiplier{1.0};
    double initial{std::numeric_limits<double>::quiet_NaN()};    // spawn pose (initial_value)
    double implicit_damping{0.0};
    bool coulomb_in_law{true};
    // states
    double position{0.0}, velocity{0.0}, effort{0.0}, current{0.0}, goal{0.0};
    // command
    double command{std::numeric_limits<double>::quiet_NaN()};
    // firmware
    ServoBus bus;
    double reference{0.0}, reference_velocity{0.0}, integral{0.0};
  };

  double sample(const Joint & joint, bool velocity) const;

  sim::EntityComponentManager * ecm_{nullptr};
  std::vector<Joint> joints_;
  std::vector<hardware_interface::StateInterface> state_interfaces_;
  std::vector<hardware_interface::CommandInterface> command_interfaces_;
  double last_time_{std::numeric_limits<double>::quiet_NaN()};
};

namespace
{
double parameter(
  const hardware_interface::ComponentInfo & info, const std::string & name, double fallback)
{
  const auto it = info.parameters.find(name);
  return it == info.parameters.end() ? fallback : std::stod(it->second);
}
}  // namespace

bool DynamixelServoSystem::initSim(
  rclcpp::Node::SharedPtr & model_nh,
  std::map<std::string, sim::Entity> & joints,
  const hardware_interface::HardwareInfo & hardware_info,
  sim::EntityComponentManager & ecm,
  int & /*update_rate*/)
{
  nh_ = model_nh;
  ecm_ = &ecm;
  joints_.resize(hardware_info.joints.size());     // fixed size: interfaces point into it
  for (size_t j = 0; j < hardware_info.joints.size(); ++j) {
    const auto & info = hardware_info.joints[j];
    Joint & joint = joints_[j];
    joint.name = info.name;
    const auto found = joints.find(info.name);
    if (found == joints.end()) {
      RCLCPP_ERROR_STREAM(nh_->get_logger(), "joint " << info.name << " is not in the Gazebo model");
      return false;
    }
    joint.entity = found->second;
    if (!ecm.EntityHasComponentType(joint.entity, sim::components::JointPosition().TypeId())) {
      ecm.CreateComponent(joint.entity, sim::components::JointPosition());
    }
    if (!ecm.EntityHasComponentType(joint.entity, sim::components::JointVelocity().TypeId())) {
      ecm.CreateComponent(joint.entity, sim::components::JointVelocity());
    }

    ServoParameters & s = joint.servo;
    s.stall_torque = parameter(info, "stall_torque", s.stall_torque);
    s.no_load_speed = parameter(info, "no_load_speed", s.no_load_speed);
    s.stall_current = parameter(info, "stall_current", s.stall_current);
    s.current_limit = parameter(info, "current_limit", s.current_limit);
    s.kp = parameter(info, "kp", s.kp);
    s.kd = parameter(info, "kd", s.kd);
    s.ki = parameter(info, "ki", s.ki);
    s.viscous_friction = parameter(info, "viscous_friction", s.viscous_friction);
    s.coulomb_friction = parameter(info, "coulomb_friction", s.coulomb_friction);
    s.friction_smoothing_velocity =
      parameter(info, "friction_smoothing_velocity", s.friction_smoothing_velocity);
    s.profile_velocity = parameter(info, "profile_velocity", s.profile_velocity);
    s.profile_acceleration = parameter(info, "profile_acceleration", s.profile_acceleration);
    s.lower_limit = parameter(info, "lower_limit", s.lower_limit);
    s.upper_limit = parameter(info, "upper_limit", s.upper_limit);
    s.bus_rate = parameter(info, "bus_rate", s.bus_rate);
    s.command_latency = parameter(info, "command_latency", s.command_latency);
    s.end_stop_stiffness = parameter(info, "end_stop_stiffness", s.end_stop_stiffness);
    s.end_stop_damping = parameter(info, "end_stop_damping", s.end_stop_damping);
    s.end_stop_transition = parameter(info, "end_stop_transition", s.end_stop_transition);
    joint.implicit_damping = parameter(info, "implicit_damping", 0.0);
    const auto coulomb = info.parameters.find("coulomb_in_law");
    joint.coulomb_in_law = coulomb == info.parameters.end() || coulomb->second != "false";
    joint.multiplier = parameter(info, "multiplier", 1.0);
    const auto mimic = info.parameters.find("mimic");
    if (mimic != info.parameters.end()) {
      for (size_t k = 0; k < hardware_info.joints.size(); ++k) {
        if (hardware_info.joints[k].name == mimic->second) {
          joint.mimic = static_cast<int>(k);
        }
      }
      if (joint.mimic < 0) {
        RCLCPP_ERROR_STREAM(nh_->get_logger(), info.name << " mimics unknown joint " << mimic->second);
        return false;
      }
    }

    for (const auto & state : info.state_interfaces) {
      double * value = nullptr;
      if (state.name == hardware_interface::HW_IF_POSITION) {
        value = &joint.position;
        if (!state.initial_value.empty()) {
          joint.initial = std::stod(state.initial_value);
          joint.position = joint.initial;
          ecm.CreateComponent(joint.entity, sim::components::JointPositionReset({joint.initial}));
        }
      } else if (state.name == hardware_interface::HW_IF_VELOCITY) {
        value = &joint.velocity;
      } else if (state.name == hardware_interface::HW_IF_EFFORT) {
        value = &joint.effort;
      } else if (state.name == "current") {
        value = &joint.current;
      } else if (state.name == "goal_position") {
        value = &joint.goal;
      } else {
        RCLCPP_ERROR_STREAM(nh_->get_logger(), info.name << ": unknown state interface " << state.name);
        return false;
      }
      state_interfaces_.emplace_back(info.name, state.name, value);
    }
    for (const auto & command : info.command_interfaces) {
      if (command.name != hardware_interface::HW_IF_POSITION) {
        RCLCPP_ERROR_STREAM(
          nh_->get_logger(), info.name << ": only a position (goal) command is supported, not " <<
            command.name);
        return false;
      }
      command_interfaces_.emplace_back(info.name, command.name, &joint.command);
      joint.driven = true;
    }
    if (joint.driven == (joint.mimic >= 0)) {
      RCLCPP_ERROR_STREAM(
        nh_->get_logger(), info.name << " needs either a position command or a mimic parameter");
      return false;
    }
    if (joint.driven) {
      RCLCPP_INFO(
        nh_->get_logger(),
        "%s: servo stall %.3f N*m, no-load %.2f rad/s, current limit %.2f A, kp %.2f, kd %.3f, "
        "bus %.0f Hz + %.1f ms, implicit damping %.3f, Coulomb %s", info.name.c_str(),
        s.stall_torque, s.no_load_speed, s.current_limit, s.kp, s.kd, s.bus_rate,
        1000.0 * s.command_latency, joint.implicit_damping,
        joint.coulomb_in_law ? "in the law" : "in the SDF joint");
    } else {
      RCLCPP_INFO(
        nh_->get_logger(), "%s: geared to %s x %.2f", info.name.c_str(),
        hardware_info.joints[joint.mimic].name.c_str(), joint.multiplier);
    }
  }
  return true;
}

double DynamixelServoSystem::sample(const Joint & joint, bool velocity) const
{
  if (velocity) {
    const auto * component = ecm_->Component<sim::components::JointVelocity>(joint.entity);
    return component && !component->Data().empty() ? component->Data()[0] : 0.0;
  }
  const auto * component = ecm_->Component<sim::components::JointPosition>(joint.entity);
  return component && !component->Data().empty() ? component->Data()[0] : 0.0;
}

hardware_interface::return_type DynamixelServoSystem::read(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & /*period*/)
{
  for (auto & joint : joints_) {
    joint.position = sample(joint, false);
    joint.velocity = sample(joint, true);
  }
  return hardware_interface::return_type::OK;
}

hardware_interface::return_type DynamixelServoSystem::write(
  const rclcpp::Time & time, const rclcpp::Duration & /*period*/)
{
  // gz_ros2_control passes the time since the last controller update; the servo law needs the
  // physics step, so it keeps its own clock.
  const double now = time.seconds();
  const bool first = std::isnan(last_time_);
  const double dt = first ? 0.0 : now - last_time_;
  if (!first && dt <= 0.0) {
    return hardware_interface::return_type::OK;      // paused, or called twice in one step
  }
  last_time_ = now;

  for (auto & joint : joints_) {
    if (!joint.driven) {
      continue;
    }
    const ServoParameters & s = joint.servo;
    const double q = sample(joint, false);
    const double qd = sample(joint, true);
    if (first) {                                     // hold the spawn pose until a goal arrives
      // The physics applies initial_value in its first step, after this call.
      const double start = std::isnan(joint.initial) ? q : joint.initial;
      joint.bus.reset(start, now);
      joint.reference = start;
    }
    const double requested = std::isnan(joint.command) ? joint.bus.latched() : joint.command;
    joint.goal = clip(
      joint.bus.update(requested, now, 1.0 / s.bus_rate, s.command_latency), s.lower_limit,
      s.upper_limit);
    if (dt > 0.0) {
      const auto [reference, velocity] =
        advance_reference(s, joint.reference, joint.reference_velocity, joint.goal, dt);
      joint.reference = reference;
      joint.reference_velocity = velocity;
    }
    const ServoOutput out = servo_output(s, q, qd, joint.reference, joint.integral, joint.coulomb_in_law);
    joint.integral = advance_integral(s, joint.integral, joint.reference, q, dt);
    joint.effort = out.motor_torque;
    joint.current = out.current;
    const double torque = out.joint_torque + joint.implicit_damping * qd;
    auto * force = ecm_->Component<sim::components::JointForceCmd>(joint.entity);
    if (force == nullptr) {
      ecm_->CreateComponent(joint.entity, sim::components::JointForceCmd({torque}));
    } else {
      force->Data()[0] = torque;
    }
  }

  // Geared joints follow their driver through a velocity constraint: the driver's speed plus a
  // correction that removes the position error over four steps.
  const double step = dt > 0.0 ? dt : 0.004;
  for (auto & joint : joints_) {
    if (joint.mimic < 0) {
      continue;
    }
    const Joint & driver = joints_[joint.mimic];
    const double error = joint.multiplier * sample(driver, false) - sample(joint, false);
    const double target = joint.multiplier * sample(driver, true) + error / (4.0 * step);
    auto * velocity = ecm_->Component<sim::components::JointVelocityCmd>(joint.entity);
    if (velocity == nullptr) {
      ecm_->CreateComponent(joint.entity, sim::components::JointVelocityCmd({target}));
    } else {
      velocity->Data()[0] = target;
    }
  }
  return hardware_interface::return_type::OK;
}

}  // namespace aerial_arm_gz

PLUGINLIB_EXPORT_CLASS(aerial_arm_gz::DynamixelServoSystem, gz_ros2_control::GazeboSimSystemInterface)
