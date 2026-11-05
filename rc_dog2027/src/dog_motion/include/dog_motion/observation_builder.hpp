#pragma once
#include "dog_motion/motion_types.hpp"
namespace dog_motion
{
class ObservationBuilder
{
public:
  explicit ObservationBuilder(const Joints & default_position) : defaults_(default_position) {}
  void reset();
  const History & update(const JointFeedback &, const BodyState &, const VelocityCommand &,
    const Actions & previous_raw_action);
  const History & history() const {return history_;}
private:
  Joints defaults_;
  History history_{};
};
}
