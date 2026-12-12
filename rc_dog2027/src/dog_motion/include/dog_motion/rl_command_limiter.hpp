#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "dog_motion/motion_types.hpp"

namespace dog_motion
{

struct RlCommandLimits
{
  VelocityCommand velocity{0.50, 0.25, 0.70};  // forward, lateral, yaw
  double reverse{0.50};  // positive magnitude
  VelocityCommand acceleration{0.60, 0.40, 0.80};
  VelocityCommand deceleration{1.20, 0.80, 1.00};
};

// Body-frame commands in SI units. Advance exactly once per policy observation.
class RlCommandLimiter
{
public:
  RlCommandLimiter(const RlCommandLimits & limits, double dt)
  : velocity_(limits.velocity), reverse_(limits.reverse)
  {
    require_positive(reverse_, "rl_command_reverse_limit");
    for (std::size_t i = 0; i < 3; ++i) {
      require_positive(velocity_[i], "rl_command_velocity_limit");
    }
    set_rates(limits.acceleration, limits.deceleration, dt);
  }

  void set_rates(const VelocityCommand & acceleration, const VelocityCommand & deceleration, double dt)
  {
    require_positive(dt, "policy_period_s");
    VelocityCommand up{}, down{};
    for (std::size_t i = 0; i < 3; ++i) {
      up[i] = acceleration[i] * dt;
      down[i] = deceleration[i] * dt;
      require_positive(up[i], "rl_command_acceleration_limit");
      require_positive(down[i], "rl_command_deceleration_limit");
    }
    up_ = up;
    down_ = down;
  }

  void reset() noexcept {current_.fill(0.0);}

  VelocityCommand update(const VelocityCommand & request, bool input_locked = false)
  {
    if (input_locked) {
      // On timeout or before neutral unlock, brake each axis without waiting for others.
      for (std::size_t i = 0; i < 3; ++i) {
        current_[i] -= std::clamp(current_[i], -down_[i], down_[i]);
      }
      return current_;
    }

    for (double v : request) {
      if (!std::isfinite(v)) {throw std::invalid_argument("Non-finite RL velocity command");}
    }
    const double vx_max = request[0] < 0.0 ? reverse_ : velocity_[0];
    const double radius = std::hypot(
      request[0] / vx_max, request[1] / velocity_[1], request[2] / velocity_[2]);
    if (!std::isfinite(radius)) {throw std::invalid_argument("Invalid RL velocity command");}

    VelocityCommand goal{};
    double alpha = 1.0;
    for (std::size_t i = 0; i < 3; ++i) {
      const double v = request[i] / std::max(1.0, radius);
      const double x = current_[i];
      const bool reversing = (x < 0.0 && v > 0.0) || (x > 0.0 && v < 0.0);
      goal[i] = reversing ? 0.0 : v;
      const double step = std::abs(goal[i]) < std::abs(x) ? down_[i] : up_[i];
      const double delta = std::abs(goal[i] - x);
      if (delta > step) {alpha = std::min(alpha, step / delta);}
    }

    // A common fraction keeps the segment inside the velocity ellipsoid.
    // A moving target on another axis must not keep a reversing axis above zero forever.
    const bool mixed = goal != VelocityCommand{};
    for (std::size_t i = 0; i < 3; ++i) {
      const bool finish_stop = mixed && goal[i] == 0.0 && request[i] != 0.0 &&
        std::abs(current_[i]) <= down_[i];
      if (alpha == 1.0 || finish_stop) {
        current_[i] = goal[i];
      } else {
        current_[i] += alpha * (goal[i] - current_[i]);
      }
    }
    return current_;
  }

private:
  static void require_positive(double v, const char * name)
  {
    if (!(v > 0.0) || !std::isfinite(v)) {
      throw std::invalid_argument(std::string(name) + " must be positive and finite");
    }
  }

  VelocityCommand velocity_, up_{}, down_{}, current_{};
  double reverse_;
};

}  // namespace dog_motion
