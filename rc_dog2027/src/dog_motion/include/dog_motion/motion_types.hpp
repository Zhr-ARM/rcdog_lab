#pragma once

#include <array>
#include <cstddef>

#include "description/hardware_common.hpp"

namespace dog_motion
{

inline constexpr std::size_t kJointCount = dog_hw::kJointCount;
inline constexpr std::size_t kDefaultObsDim = 45U;

using Joints = std::array<double, kJointCount>;
using Actions = std::array<float, kJointCount>;
using Vec3 = std::array<double, 3>;
using VelocityCommand = std::array<double, 3>;

struct JointFeedback
{
  Joints position{};
  Joints velocity{};
  Joints effort{};
};

struct BodyState
{
  Vec3 angular_velocity{};
  std::array<double, 4> orientation_xyzw{0.0, 0.0, 0.0, 1.0};
  double age_s{0.0};
};

struct JointCommand
{
  Joints position{};
  Joints p{};
  Joints d{};
  Joints torque_ff{};
};

inline double smoothstep(double phase) noexcept
{
  const double u = phase < 0.0 ? 0.0 : (phase > 1.0 ? 1.0 : phase);
  return u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
}

}  // namespace dog_motion
