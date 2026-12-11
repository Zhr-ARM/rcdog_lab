#pragma once

#include "dog_motion/motion_types.hpp"

namespace dog_motion
{

struct StandConfig
{
  Joints position{};
  Joints lie_position{};
  Joints p{};
  Joints d{};
  Joints rise_torque_ff{};
  Joints torque_ff{};
  double hold_time{0.5};
  double transition_time{2.5};
  double feedforward_transition_time{1.0};
  double lie_ff_release_time{0.6};
  double lie_transition_time{2.5};
  double lie_relax_time{0.5};
  double lie_hold_d{1.0};
};

class StandController
{
public:
  explicit StandController(const StandConfig & config);
  void reset(const Joints & actual) noexcept;
  void reset_from_gains(const Joints & actual, const Joints & start_p, const Joints & start_d) noexcept;
  JointCommand command(double elapsed) const noexcept;
  double duration() const noexcept;

  void reset_lie(const JointCommand & from) noexcept {lie_start_ = from;}
  JointCommand lie_command(double elapsed) const noexcept;
  double lie_duration() const noexcept;

private:
  StandConfig config_;
  Joints start_{};
  Joints start_p_{}, start_d_{};
  bool ramp_start_gains_{false};
  JointCommand lie_start_{};
};

}  // namespace dog_motion
