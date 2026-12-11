#pragma once

#include <string>

#include "dog_motion/observation_builder.hpp"
#include "dog_motion/policy_runtime.hpp"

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
  RlController(const std::string & directory, int threads);
  void reset() noexcept;
  void set_command_acceleration_limit(const VelocityCommand & limits);
  Joints update(
    const JointFeedback & joints, const BodyState & body, const VelocityCommand & command);
  const PolicyContract & contract() const noexcept {return runtime_.contract();}
  double policy_ms() const noexcept {return policy_ms_;}

private:
  PolicyRuntime runtime_;
  ObservationBuilder observation_;
  Actions previous_{};
  VelocityCommand smoothed_command_{};
  VelocityCommand cmd_acc_limits_{};
  double policy_ms_{0.0};
};

}  // namespace dog_motion
