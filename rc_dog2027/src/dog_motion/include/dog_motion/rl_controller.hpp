#pragma once
#include "dog_motion/depth_preprocessor.hpp"
#include "dog_motion/observation_builder.hpp"
#include "dog_motion/policy_runtime.hpp"
namespace dog_motion
{
// The action stays in network order; target is returned in ROS joint order.
Joints action_to_target(const PolicyContract &, const Actions &);
class TargetLimiter
{
public:
  explicit TargetLimiter(const PolicyContract &);
  void reset(const Joints & actual);
  Joints apply(const Joints & desired, double dt);
private:
  Joints lower_{}, upper_{}, rates_{}, previous_{};
};
class RlController
{
public:
  RlController(const std::string & directory, int threads);
  void reset();
  Joints update(const JointFeedback &, const BodyState &, const VelocityCommand &, const DepthFrame &);
  const PolicyContract & contract() const {return runtime_.contract();}
  const History & history() const {return observation_.history();}
  double policy_ms() const {return policy_ms_;}
  double estimator_ms() const {return estimator_ms_;}
private:
  PolicyRuntime runtime_;
  ObservationBuilder observation_;
  DepthPreprocessor depth_;
  Actions previous_{};
  std::size_t tick_{0};
  double policy_ms_{0}, estimator_ms_{0};
};
}
