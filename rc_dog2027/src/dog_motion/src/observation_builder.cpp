#include "dog_motion/observation_builder.hpp"

#include <algorithm>
#include <stdexcept>

namespace dog_motion
{

ObservationBuilder::ObservationBuilder(const PolicyContract & contract)
: contract_(contract),
  ring_(2U * contract.history_size(), 0.0F)
{
  if (contract_.frame_dim == 0U || contract_.history_frames == 0U || contract_.frame_layout.empty()) {
    throw std::invalid_argument("Invalid PolicyContract observation configuration");
  }
}

void ObservationBuilder::reset() noexcept
{
  std::fill(ring_.begin(), ring_.end(), 0.0F);
  head_ = 0U;
  initialized_ = false;
}

void ObservationBuilder::write_frame(
  float * dst, const JointFeedback & joints, const BodyState & body,
  const VelocityCommand & command, const Actions & previous_clipped_action) const noexcept
{
  const double clip = contract_.observation_clip;
  const auto clamp_f = [clip](double v) noexcept {
      return static_cast<float>(std::clamp(v, -clip, clip));
    };

  const auto & q = body.orientation_xyzw;
  const double x = q[0], y = q[1], z = q[2], w = q[3];
  const std::array<double, 3> proj_grav{
    -2.0 * (x * z - w * y),
    -2.0 * (y * z + w * x),
    -(1.0 - 2.0 * (x * x + y * y))};

  std::fill_n(dst, contract_.frame_dim, 0.0F);
  for (const auto & term : contract_.frame_layout) {
    float * out = dst + term.offset;
    switch (term.kind) {
      case ObservationTermKind::VelocityCommand:
        for (std::size_t i = 0U; i < 3U; ++i) {out[i] = clamp_f(command[i] * term.scale[i]);}
        break;
      case ObservationTermKind::BodyAngularVelocity:
        for (std::size_t i = 0U; i < 3U; ++i) {out[i] = clamp_f(body.angular_velocity[i] * term.scale[i]);}
        break;
      case ObservationTermKind::ProjectedGravityBody:
        for (std::size_t i = 0U; i < 3U; ++i) {out[i] = clamp_f(proj_grav[i] * term.scale[i]);}
        break;
      case ObservationTermKind::JointPositionMinusDefault:
        for (std::size_t p = 0U; p < kJointCount; ++p) {
          const std::size_t r = contract_.policy_to_ros[p];
          out[p] = clamp_f((joints.position[r] - contract_.defaults[r]) * term.scale[p]);
        }
        break;
      case ObservationTermKind::JointVelocity:
        for (std::size_t p = 0U; p < kJointCount; ++p) {
          const std::size_t r = contract_.policy_to_ros[p];
          out[p] = clamp_f(joints.velocity[r] * term.scale[p]);
        }
        break;
      case ObservationTermKind::PreviousClippedAction:
        for (std::size_t p = 0U; p < kJointCount; ++p) {
          const std::size_t r = contract_.policy_to_ros[p];
          out[p] = clamp_f(static_cast<double>(previous_clipped_action[r]) * term.scale[p]);
        }
        break;
    }
  }
}

const float * ObservationBuilder::update(
  const JointFeedback & joints, const BodyState & body,
  const VelocityCommand & command, const Actions & previous_clipped_action) noexcept
{
  const std::size_t F = contract_.frame_dim;
  const std::size_t H = contract_.history_frames;

  if (H == 1U) {
    write_frame(ring_.data(), joints, body, command, previous_clipped_action);
    initialized_ = true;
    return ring_.data();
  }

  if (!initialized_ && contract_.history_repeat_first) {
    write_frame(ring_.data(), joints, body, command, previous_clipped_action);
    for (std::size_t k = 1U; k < 2U * H; ++k) {
      std::copy_n(ring_.data(), F, ring_.data() + k * F);
    }
    head_ = 0U;
    initialized_ = true;
    return ring_.data();
  }
  initialized_ = true;

  if (contract_.history_newest_first) {
    // newest_first (HIMLoco): step head backward so [head .. head + H - 1] is [t, t-1, ..., t-(H-1)]
    head_ = (head_ + H - 1U) % H;
    write_frame(ring_.data() + head_ * F, joints, body, command, previous_clipped_action);
    std::copy_n(ring_.data() + head_ * F, F, ring_.data() + (head_ + H) * F);
    return ring_.data() + head_ * F;
  }

  // oldest_first (DreamWaQ): write at head & head+H, advance head so [head .. head+H-1] is [t-(H-1)..t]
  write_frame(ring_.data() + head_ * F, joints, body, command, previous_clipped_action);
  std::copy_n(ring_.data() + head_ * F, F, ring_.data() + (head_ + H) * F);
  head_ = (head_ + 1U) % H;
  return ring_.data() + head_ * F;
}

}  // namespace dog_motion
