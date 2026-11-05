#include "dog_motion/rl_controller.hpp"
#include <algorithm>
#include <chrono>
#include <stdexcept>
namespace dog_motion
{
Joints action_to_target(const PolicyContract & c, const Actions & action)
{
  Joints target{};
  for (std::size_t n = 0; n < kJointCount; ++n) {
    const auto r = kNetworkToRos[n];
    const double scale = r % 3 == 0 ? c.hip_action_scale : c.action_scale;
    target[r] = std::clamp(c.defaults[r] + scale * action[n],
      c.absolute_clip[0], c.absolute_clip[1]);
  }
  return target;
}
TargetLimiter::TargetLimiter(const PolicyContract & c) : rates_(c.target_rates)
{
  if (c.joint_limit_factor <= 0 || c.joint_limit_factor > 1 ||
    c.absolute_clip[0] >= c.absolute_clip[1])
  {throw std::invalid_argument("策略目标范围参数错误");}
  for (std::size_t j = 0; j < kJointCount; ++j) {
    if (c.hard_lower[j] >= c.hard_upper[j] || rates_[j] <= 0) {
      throw std::invalid_argument("关节目标边界或变化速率参数错误");
    }
    const double center = (c.hard_lower[j] + c.hard_upper[j]) * 0.5;
    const double half = (c.hard_upper[j] - c.hard_lower[j]) * c.joint_limit_factor * 0.5;
    lower_[j] = std::max(c.absolute_clip[0], center - half);
    upper_[j] = std::min(c.absolute_clip[1], center + half);
    if (lower_[j] >= upper_[j]) {throw std::invalid_argument("关节范围与绝对目标范围无交集");}
  }
}
void TargetLimiter::reset(const Joints & actual)
{
  for (std::size_t j = 0; j < kJointCount; ++j) {
    previous_[j] = std::clamp(actual[j], lower_[j], upper_[j]);
  }
}
Joints TargetLimiter::apply(const Joints & desired, double dt)
{
  for (std::size_t j = 0; j < kJointCount; ++j) {
    const double target = std::clamp(desired[j], lower_[j], upper_[j]);
    const double step = rates_[j] * dt;
    previous_[j] = std::clamp(previous_[j] +
      std::clamp(target - previous_[j], -step, step), lower_[j], upper_[j]);
  }
  return previous_;
}
RlController::RlController(const std::string & directory, int threads)
: runtime_(directory, threads), observation_(runtime_.contract().defaults) {}
void RlController::reset()
{runtime_.reset(); observation_.reset(); depth_.reset(); previous_.fill(0); tick_ = 0;}
Joints RlController::update(const JointFeedback & joints, const BodyState & body,
  const VelocityCommand & command, const DepthFrame & depth)
{
  const auto & history = observation_.update(joints, body, command, previous_);
  if (tick_ % 5 == 0) {
    const auto start = std::chrono::steady_clock::now();
    runtime_.estimate(history, depth_.update(depth));
    estimator_ms_ = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - start).count();
  }
  const auto start = std::chrono::steady_clock::now();
  previous_ = runtime_.act(history);
  policy_ms_ = std::chrono::duration<double, std::milli>(
    std::chrono::steady_clock::now() - start).count();
  ++tick_;
  return action_to_target(runtime_.contract(), previous_);
}
}
