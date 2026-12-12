#pragma once

#include <algorithm>
#include <cmath>
#include <optional>

#include "dog_motion/motion_types.hpp"

namespace dog_motion
{

// Convert dimensionless stick travel into a request in SI units. Only the
// selected motion controller applies speed, acceleration and braking limits.
struct GamepadMapping
{
  VelocityCommand scale{};
  double reverse{};
  VelocityCommand minimum{};

  std::optional<VelocityCommand> map(const Vec3 & axes) const noexcept
  {
    for (double a : axes) {
      if (!std::isfinite(a) || std::abs(a) > 1.0) {return std::nullopt;}
    }
    const auto [x, y, z] = axes;
    const double vx = x < 0.0 ? reverse : scale[0];
    const double vy = scale[1], wz = scale[2];
    const double radius = std::hypot(x, y);
    VelocityCommand request{x * vx, y * vy, z * wz};
    if (radius > 0.0 && radius < 1.0) {
      // Preserve the radial low-stick response without biasing diagonal inputs.
      const double fx = vx > 0.0 ? std::clamp(minimum[0] / vx, 0.0, 1.0) : 0.0;
      const double fy = vy > 0.0 ? std::clamp(minimum[1] / vy, 0.0, 1.0) : 0.0;
      const double start = std::hypot(x * fx, y * fy) / radius;
      const double amplitude = start + (1.0 - start) * radius;
      request[0] = (x / radius) * amplitude * vx;
      request[1] = (y / radius) * amplitude * vy;
    } else if (radius == 0.0 && z != 0.0 && wz > 0.0) {
      const double start = std::clamp(minimum[2], 0.0, wz);
      request[2] = std::copysign(start + std::abs(z) * (wz - start), z);
    }
    return request;
  }
};

}  // namespace dog_motion
