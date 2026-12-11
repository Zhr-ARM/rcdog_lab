#pragma once

#include <cstddef>

#include "dog_motion/motion_types.hpp"

namespace dog_motion
{

class LegKinematics
{
public:
  static constexpr std::size_t kLegCount = 4U;
  static Vec3 forward_kinematics(std::size_t leg, const Vec3 & joints);
  static Vec3 inverse_kinematics(std::size_t leg, const Vec3 & foot_in_base);
  static Vec3 hip_in_base(std::size_t leg);
};

}  // namespace dog_motion
