#pragma once
#include <memory>
#include <string>
#include "dog_motion/motion_types.hpp"
namespace dog_motion
{
struct PolicyContract
{
  Joints defaults{}, p{}, d{}, hard_lower{}, hard_upper{}, target_rates{};
  double action_scale{0.25}, hip_action_scale{0.25}, joint_limit_factor{0.9};
  std::array<double, 2> absolute_clip{-100.0, 100.0};
  std::string release_id;
};
class PolicyRuntime
{
public:
  PolicyRuntime(const std::string & model_directory, int inference_threads);
  ~PolicyRuntime();
  PolicyRuntime(const PolicyRuntime &) = delete;
  PolicyRuntime & operator=(const PolicyRuntime &) = delete;
  void reset();
  void estimate(const History &, const DepthStack &);
  Actions act(const History &);
  const PolicyContract & contract() const;
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}
