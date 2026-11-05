#pragma once

#include <array>
#include <cstddef>
#include <string>

namespace dog_motion
{
constexpr std::size_t kJointCount = 12;
constexpr std::size_t kObservationSize = 45;
constexpr std::size_t kHistorySize = 450;
constexpr std::size_t kDepthPixels = 25 * 60;
using Joints = std::array<double, kJointCount>;
using Actions = std::array<float, kJointCount>;
using History = std::array<float, kHistorySize>;
using DepthFrame = std::array<float, kDepthPixels>;
using DepthStack = std::array<float, 2 * kDepthPixels>;
using VelocityCommand = std::array<double, 3>;
inline const std::array<std::string, kJointCount> kJointNames{
  "fl_hip_joint", "fl_thigh_joint", "fl_calf_joint",
  "fr_hip_joint", "fr_thigh_joint", "fr_calf_joint",
  "rl_hip_joint", "rl_thigh_joint", "rl_calf_joint",
  "rr_hip_joint", "rr_thigh_joint", "rr_calf_joint"};
// 策略按关节类型排列，ROS 命令按腿排列；这里明确唯一的排列转换。
inline constexpr std::array<std::size_t, kJointCount> kNetworkToRos{
  0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11};
struct JointFeedback {Joints position{}, velocity{}, effort{};};
struct BodyState
{
  std::array<double, 3> angular_velocity{};
  std::array<double, 4> orientation_xyzw{0.0, 0.0, 0.0, 1.0};
};
struct JointCommand {Joints position{}, p{}, d{}, torque_ff{};};
inline double smoothstep(double phase)
{
  const double u = phase < 0.0 ? 0.0 : (phase > 1.0 ? 1.0 : phase);
  return u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
}
}  // namespace dog_motion
