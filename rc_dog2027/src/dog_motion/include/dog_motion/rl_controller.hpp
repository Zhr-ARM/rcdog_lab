#pragma once

#include <string>

#include "dog_motion/observation_builder.hpp"
#include "dog_motion/policy_runtime.hpp"
#include "dog_motion/rl_command_limiter.hpp"

namespace dog_motion
{

class TargetLimiter
{
public:
  explicit TargetLimiter(const PolicyContract & contract);
  void set_rates(const Joints & rates);
  const Joints & rates() const noexcept {return rates_;}
  void reset(const Joints & actual) noexcept;
  Joints apply(const Joints & desired, double dt) noexcept;

private:
  Joints lower_{}, upper_{}, rates_{}, previous_{};
};

class RlController
{
public:
  RlController(const std::string & directory, int threads, const RlCommandLimits & limits);
  // Standalone clients without ROS parameters retain the model's symmetric slew rates.
  RlController(const std::string & directory, int threads)
  : RlController(directory, threads, RlCommandLimits{})
  {
    set_command_acceleration_limit(contract().command_acceleration_limits);
  }
  void reset() noexcept;
  void set_command_acceleration_limit(const VelocityCommand & limits);
  Joints update(
    const JointFeedback & joints, const BodyState & body, const VelocityCommand & command,
    bool input_locked = false);
  const PolicyContract & contract() const noexcept {return runtime_.contract();}
  double policy_ms() const noexcept {return policy_ms_;}

private:
  PolicyRuntime runtime_;
  ObservationBuilder observation_;
  Actions previous_{};
  RlCommandLimiter command_limiter_;
  double policy_ms_{0.0};
};

}  // namespace dog_motion
