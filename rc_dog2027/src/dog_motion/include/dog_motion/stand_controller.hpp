#pragma once
#include "dog_motion/motion_types.hpp"
namespace dog_motion
{
struct StandConfig
{
  Joints position{}, p{}, d{}, rise_torque_ff{}, torque_ff{};
  double hold_time{0.5}, transition_time{2.5}, feedforward_transition_time{1.0};
};
class StandController
{
public:
  explicit StandController(const StandConfig & config);
  void reset(const Joints & actual);
  JointCommand command(double elapsed) const;
  double duration() const;
private:
  StandConfig config_;
  Joints start_{};
};
}
