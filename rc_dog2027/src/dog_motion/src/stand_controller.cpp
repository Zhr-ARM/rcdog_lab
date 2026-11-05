#include "dog_motion/stand_controller.hpp"
#include <stdexcept>
namespace dog_motion
{
StandController::StandController(const StandConfig & config) : config_(config)
{
  if (config.hold_time < 0 || config.transition_time <= 0 ||
    config.feedforward_transition_time <= 0)
  {
    throw std::invalid_argument("站立保持时间须非负，位置和前馈过渡时间须为正");
  }
}
void StandController::reset(const Joints & actual) {start_ = actual;}
double StandController::duration() const
{return config_.hold_time + config_.transition_time + config_.feedforward_transition_time;}
JointCommand StandController::command(double elapsed) const
{
  const double blend = smoothstep((elapsed - config_.hold_time) / config_.transition_time);
  const double rise = 4.0 * blend * (1.0 - blend);
  const double ff = smoothstep((elapsed - config_.hold_time - config_.transition_time) /
    config_.feedforward_transition_time);
  JointCommand result;
  for (std::size_t j = 0; j < kJointCount; ++j) {
    result.position[j] = start_[j] + blend * (config_.position[j] - start_[j]);
    result.p[j] = config_.p[j]; result.d[j] = config_.d[j];
    // 起立大腿助力首尾为零，最后一秒接入承重前馈，沿用已有四秒轨迹。
    result.torque_ff[j] = rise * config_.rise_torque_ff[j] + ff * config_.torque_ff[j];
  }
  return result;
}
}
