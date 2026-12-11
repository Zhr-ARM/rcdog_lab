#pragma once

#include <cstddef>
#include <vector>

#include "dog_motion/motion_types.hpp"
#include "dog_motion/policy_runtime.hpp"

namespace dog_motion
{

class ObservationBuilder
{
public:
  explicit ObservationBuilder(const PolicyContract & contract);
  void reset() noexcept;

  // Returns contiguous float pointer of length contract.history_size() (zero shifts, zero malloc).
  const float * update(
    const JointFeedback & joints, const BodyState & body,
    const VelocityCommand & command, const Actions & previous_clipped_action) noexcept;

private:
  void write_frame(
    float * dst, const JointFeedback & joints, const BodyState & body,
    const VelocityCommand & command, const Actions & previous_clipped_action) const noexcept;

  const PolicyContract & contract_;
  std::vector<float> ring_;
  std::size_t head_{0U};
  bool initialized_{false};
};

}  // namespace dog_motion
