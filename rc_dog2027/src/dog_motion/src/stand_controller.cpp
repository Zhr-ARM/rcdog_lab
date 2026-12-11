#include "dog_motion/stand_controller.hpp"

#include <stdexcept>

namespace dog_motion
{

StandController::StandController(const StandConfig & config) : config_(config)
{
  if (config.hold_time < 0.0 || config.transition_time <= 0.0 ||
    config.feedforward_transition_time <= 0.0 || config.lie_ff_release_time <= 0.0 ||
    config.lie_transition_time <= 0.0 || config.lie_relax_time <= 0.0 || config.lie_hold_d < 0.0)
  {
    throw std::invalid_argument("Invalid stand/lie duration or damping parameters");
  }
}

void StandController::reset(const Joints & actual) noexcept
{
  start_ = actual;
  start_p_ = config_.p;
  start_d_ = config_.d;
  ramp_start_gains_ = false;
}

void StandController::reset_from_gains(
  const Joints & actual, const Joints & start_p, const Joints & start_d) noexcept
{
  start_ = actual;
  start_p_ = start_p;
  start_d_ = start_d;
  ramp_start_gains_ = true;
}

double StandController::duration() const noexcept
{
  return config_.hold_time + config_.transition_time + config_.feedforward_transition_time;
}

JointCommand StandController::command(double elapsed) const noexcept
{
  const double gain_blend = (ramp_start_gains_ && config_.hold_time > 0.0) ?
    smoothstep(elapsed / config_.hold_time) : 1.0;
  const double blend = smoothstep((elapsed - config_.hold_time) / config_.transition_time);
  const double rise = 4.0 * blend * (1.0 - blend);
  const double ff = smoothstep(
    (elapsed - config_.hold_time - config_.transition_time) / config_.feedforward_transition_time);

  JointCommand out{};
  for (std::size_t j = 0U; j < kJointCount; ++j) {
    out.position[j] = start_[j] + blend * (config_.position[j] - start_[j]);
    out.p[j] = start_p_[j] + gain_blend * (config_.p[j] - start_p_[j]);
    out.d[j] = start_d_[j] + gain_blend * (config_.d[j] - start_d_[j]);
    out.torque_ff[j] = rise * config_.rise_torque_ff[j] + ff * config_.torque_ff[j];
  }
  return out;
}

double StandController::lie_duration() const noexcept
{
  return config_.lie_ff_release_time + config_.lie_transition_time + config_.lie_relax_time;
}

JointCommand StandController::lie_command(double elapsed) const noexcept
{
  const double ff_rel = smoothstep(elapsed / config_.lie_ff_release_time);
  const double fold = smoothstep((elapsed - config_.lie_ff_release_time) / config_.lie_transition_time);
  const double relax = smoothstep(
    (elapsed - config_.lie_ff_release_time - config_.lie_transition_time) / config_.lie_relax_time);

  JointCommand out{};
  for (std::size_t j = 0U; j < kJointCount; ++j) {
    out.position[j] = lie_start_.position[j] + fold * (config_.lie_position[j] - lie_start_.position[j]);
    out.p[j] = (1.0 - relax) * lie_start_.p[j];
    out.d[j] = lie_start_.d[j] + relax * (config_.lie_hold_d - lie_start_.d[j]);
    out.torque_ff[j] = (1.0 - ff_rel) * lie_start_.torque_ff[j];
  }
  return out;
}

}  // namespace dog_motion
