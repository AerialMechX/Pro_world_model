// Dynamixel-class servo law of the training simulator (phy_simulator/models/servo.py), one joint.
//
// Bus      goals are sampled at bus_rate and act command_latency later (ServoBus);
// profile  optional velocity/acceleration-limited reference (off when both limits are 0);
// loop     pwm = clip((kp (ref - q) - kd qd + ki integral) / stall_torque, -1, 1);
// motor    clip(stall_torque pwm - (stall_torque / no_load_speed) qd, -kt I_limit, kt I_limit),
//          current = motor / kt with kt = stall_torque / stall_current;
// joint    viscous and tanh-regularized Coulomb friction, compliant end stops.
//
// Header-only and free of ROS and Gazebo, so tests/servo_law_check.cpp can compare it with the
// Python model.

#ifndef AERIAL_ARM_GZ__SERVO_LAW_HPP_
#define AERIAL_ARM_GZ__SERVO_LAW_HPP_

#include <algorithm>
#include <cmath>
#include <deque>
#include <utility>

namespace aerial_arm_gz
{

inline double clip(double value, double low, double high)
{
  return std::min(std::max(value, low), high);
}

struct ServoParameters
{
  double stall_torque{3.0};             // N*m
  double no_load_speed{8.06};           // rad/s
  double stall_current{2.3};            // A
  double current_limit{2.3};            // A
  double kp{24.0};                      // N*m/rad (stall-torque equivalent)
  double kd{0.08};                      // N*m*s/rad
  double ki{0.0};                       // N*m/(rad*s)
  double viscous_friction{0.05};        // N*m*s/rad
  double coulomb_friction{0.08};        // N*m
  double friction_smoothing_velocity{0.05};  // rad/s
  double profile_velocity{0.0};         // rad/s, 0 = off
  double profile_acceleration{0.0};     // rad/s^2, 0 = off
  double lower_limit{-1e9};             // rad, goals are clamped to the limits
  double upper_limit{1e9};
  double bus_rate{20.0};                // Hz
  double command_latency{0.004};        // s
  double end_stop_stiffness{0.0};       // N*m/rad, 0 = stops left to the physics engine
  double end_stop_damping{0.0};         // N*m*s/rad
  double end_stop_transition{0.005};    // rad

  double slope() const {return stall_torque / no_load_speed;}
  double torque_constant() const {return stall_torque / stall_current;}
};

struct ServoOutput
{
  double joint_torque{0.0};   // motor + friction + stops
  double motor_torque{0.0};
  double current{0.0};        // A
  double pwm{0.0};
};

// Torque for the current state.  With coulomb_in_law false the Coulomb term is left to the
// physics engine's joint friction; end stops act only with a non-zero stiffness.
inline ServoOutput servo_output(
  const ServoParameters & p, double q, double qd, double reference, double integral,
  bool coulomb_in_law = true)
{
  const double demand = p.kp * (reference - q) - p.kd * qd + p.ki * integral;
  const double pwm_position = clip(demand / p.stall_torque, -1.0, 1.0);
  const double limit = p.torque_constant() * p.current_limit;
  const double motor = clip(p.stall_torque * pwm_position - p.slope() * qd, -limit, limit);
  double friction = -p.viscous_friction * qd;
  if (coulomb_in_law) {
    friction -= p.coulomb_friction * std::tanh(qd / p.friction_smoothing_velocity);
  }
  double stop = 0.0;
  if (p.end_stop_stiffness > 0.0) {
    auto engagement = [&p](double penetration) {
        const double f = clip(penetration / p.end_stop_transition, 0.0, 1.0);
        return f * f * (3.0 - 2.0 * f);
      };
    const double low = std::max(p.lower_limit - q, 0.0);
    const double high = std::max(q - p.upper_limit, 0.0);
    stop = std::max(0.0, p.end_stop_stiffness * low - p.end_stop_damping * qd * engagement(low)) -
      std::max(0.0, p.end_stop_stiffness * high + p.end_stop_damping * qd * engagement(high));
  }
  ServoOutput out;
  out.motor_torque = motor;
  out.joint_torque = motor + friction + stop;
  out.current = motor / p.torque_constant();
  out.pwm = (motor + p.slope() * qd) / p.stall_torque;
  return out;
}

// Sample-and-hold of goals at the bus rate, with transport latency (ServoBus, one joint).
class ServoBus
{
public:
  void reset(double goal, double time)
  {
    next_ = time;
    pending_.clear();
    latched_ = goal;
  }

  double update(double requested, double time, double period, double latency)
  {
    constexpr double tolerance = 1e-9;
    if (time + tolerance >= next_) {
      pending_.emplace_back(time + latency, requested);
      while (next_ <= time + tolerance) {
        next_ += period;
      }
    }
    while (!pending_.empty() && pending_.front().first <= time + tolerance) {
      latched_ = pending_.front().second;
      pending_.pop_front();
    }
    return latched_;
  }

  double latched() const {return latched_;}

private:
  double next_{0.0};
  double latched_{0.0};
  std::deque<std::pair<double, double>> pending_;
};

// Profile generator step (ServoModel.advance_reference, one joint).
inline std::pair<double, double> advance_reference(
  const ServoParameters & p, double reference, double velocity, double goal, double dt)
{
  const double limit_v = p.profile_velocity;
  const double limit_a = p.profile_acceleration;
  if (limit_v <= 0.0 && limit_a <= 0.0) {
    return {goal, 0.0};
  }
  const double error = goal - reference;
  double wanted = std::abs(error) / dt;
  if (limit_v > 0.0) {
    wanted = std::min(wanted, limit_v);
  }
  if (limit_a > 0.0) {
    wanted = std::min(wanted, std::sqrt(2.0 * limit_a * std::abs(error)));
  }
  wanted *= (error > 0.0) - (error < 0.0);
  double change = wanted - velocity;
  if (limit_a > 0.0) {
    change = clip(change, -limit_a * dt, limit_a * dt);
  }
  velocity += change;
  const double step = velocity * dt;
  if (std::abs(step) >= std::abs(error)) {
    return {goal, 0.0};
  }
  return {reference + step, velocity};
}

// Firmware integral with anti-windup (ServoModel.advance_integral, one joint).
inline double advance_integral(
  const ServoParameters & p, double integral, double reference, double q, double dt)
{
  if (p.ki <= 0.0) {
    return 0.0;
  }
  const double bound = p.stall_torque / p.ki;
  return clip(integral + (reference - q) * dt, -bound, bound);
}

}  // namespace aerial_arm_gz

#endif  // AERIAL_ARM_GZ__SERVO_LAW_HPP_
