#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "dog_motion/motion_types.hpp"

namespace dog_motion
{

enum class ObservationTermKind
{
  VelocityCommand,
  BodyAngularVelocity,
  ProjectedGravityBody,
  JointPositionMinusDefault,
  JointVelocity,
  PreviousClippedAction
};

struct ObservationTerm
{
  ObservationTermKind kind{ObservationTermKind::VelocityCommand};
  std::size_t offset{0};
  std::size_t size{0};
  std::array<double, kJointCount> scale{};
};

struct PolicyContract
{
  Joints defaults{}, p{}, d{}, hard_lower{}, hard_upper{}, target_rates{};
  Joints action_scales{};
  VelocityCommand command_acceleration_limits{1.2, 0.6, 0.9};
  double policy_period_s{0.02};
  double joint_limit_factor{1.0};
  double observation_clip{100.0};
  double action_clip{100.0};

  std::size_t frame_dim{kDefaultObsDim};
  std::size_t history_frames{5};
  bool history_newest_first{false};
  bool history_repeat_first{true};
  std::vector<ObservationTerm> frame_layout;
  std::string input_name{"obs_history"};
  std::string output_name{"actions"};
  std::array<std::size_t, kJointCount> policy_to_ros{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  std::string algorithm{"unknown"};
  std::string release_id;

  std::size_t history_size() const noexcept {return frame_dim * history_frames;}
};

class PolicyRuntime
{
public:
  PolicyRuntime(const std::string & model_directory, int inference_threads);
  ~PolicyRuntime();
  PolicyRuntime(const PolicyRuntime &) = delete;
  PolicyRuntime & operator=(const PolicyRuntime &) = delete;

  // Zero-allocation inference directly from contiguous float buffer into ROS-ordered Actions.
  Actions act(const float * history_data, std::size_t history_len);
  const PolicyContract & contract() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace dog_motion
