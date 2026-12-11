#include "dog_motion/rl_controller.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace dog_motion
{

TargetLimiter::TargetLimiter(const PolicyContract & c) : rates_(c.target_rates)
{
  if (c.joint_limit_factor <= 0.0 || c.joint_limit_factor > 1.0) {
    throw std::invalid_argument("Invalid joint_limit_factor");
  }
  for (std::size_t j = 0U; j < kJointCount; ++j) {
    if (c.hard_lower[j] >= c.hard_upper[j] || rates_[j] <= 0.0) {
      throw std::invalid_argument("Invalid joint limits or target rates");
    }
    const double center = 0.5 * (c.hard_lower[j] + c.hard_upper[j]);
    const double half = 0.5 * (c.hard_upper[j] - c.hard_lower[j]) * c.joint_limit_factor;
    lower_[j] = center - half;
    upper_[j] = center + half;
  }
}

void TargetLimiter::set_rates(const Joints & rates)
{
  for (double r : rates) {
    if (!(r > 0.0) || !std::isfinite(r)) {
      throw std::invalid_argument("target_rate override must be positive finite");
    }
  }
  rates_ = rates;
}

void TargetLimiter::reset(const Joints & actual) noexcept
{
  for (std::size_t j = 0U; j < kJointCount; ++j) {
    previous_[j] = std::clamp(actual[j], lower_[j], upper_[j]);
  }
}

Joints TargetLimiter::apply(const Joints & desired, double dt) noexcept
{
  for (std::size_t j = 0U; j < kJointCount; ++j) {
    const double tgt = std::clamp(desired[j], lower_[j], upper_[j]);
    const double step = rates_[j] * dt;
    previous_[j] = std::clamp(
      previous_[j] + std::clamp(tgt - previous_[j], -step, step), lower_[j], upper_[j]);
  }
  return previous_;
}

RlController::RlController(const std::string & directory, int threads)
: runtime_(directory, threads),
  observation_(runtime_.contract()),
  cmd_acc_limits_(runtime_.contract().command_acceleration_limits) {}

void RlController::set_command_acceleration_limit(const VelocityCommand & limits)
{
  for (double v : limits) {
    if (!(v > 0.0) || !std::isfinite(v)) {
      throw std::invalid_argument("rl_command_acceleration_limit must be positive");
    }
  }
  cmd_acc_limits_ = limits;
}

void RlController::reset() noexcept
{
  observation_.reset();
  previous_.fill(0.0F);
  smoothed_command_.fill(0.0);
}

Joints RlController::update(
  const JointFeedback & joints, const BodyState & body, const VelocityCommand & command)
{
  const auto & c = runtime_.contract();
  for (std::size_t i = 0U; i < 3U; ++i) {
    const double max_d = cmd_acc_limits_[i] * c.policy_period_s;
    smoothed_command_[i] += std::clamp(command[i] - smoothed_command_[i], -max_d, max_d);
  }
  const float * hist_ptr = observation_.update(joints, body, smoothed_command_, previous_);
  const auto t0 = std::chrono::steady_clock::now();
  Actions act = runtime_.act(hist_ptr, c.history_size());
  const auto t1 = std::chrono::steady_clock::now();
  policy_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();

  const float clip = static_cast<float>(c.action_clip);
  for (float & v : act) {
    if (!std::isfinite(v)) {throw std::runtime_error("RL policy output contains NaN/Inf");}
    v = std::clamp(v, -clip, clip);
  }
  previous_ = act;

  Joints target{};
  for (std::size_t j = 0U; j < kJointCount; ++j) {
    target[j] = c.defaults[j] + c.action_scales[j] * static_cast<double>(previous_[j]);
  }
  return target;
}

}  // namespace dog_motion
