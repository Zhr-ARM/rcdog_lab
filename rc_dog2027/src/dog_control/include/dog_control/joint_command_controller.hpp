#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <controller_interface/controller_interface.hpp>
#include <realtime_tools/realtime_buffer.hpp>
#include <realtime_tools/realtime_publisher.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

#include "dog_control/msg/joint_command_array.hpp"

namespace dog_control
{

inline constexpr std::size_t kJointCount = 12;
inline constexpr std::array<const char *, kJointCount> kDefaultJoints{
  "fl_hip_joint", "fl_thigh_joint", "fl_calf_joint",
  "fr_hip_joint", "fr_thigh_joint", "fr_calf_joint",
  "rl_hip_joint", "rl_thigh_joint", "rl_calf_joint",
  "rr_hip_joint", "rr_thigh_joint", "rr_calf_joint"};

// 公共控制器只使用 ros2_control 接口，不依赖仿真或实机 SDK。
class JointCommandController : public controller_interface::ControllerInterface
{
public:
  controller_interface::CallbackReturn on_init() override;
  controller_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State &) override;
  controller_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State &) override;
  controller_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State &) override;
  controller_interface::InterfaceConfiguration command_interface_configuration() const override;
  controller_interface::InterfaceConfiguration state_interface_configuration() const override;
  controller_interface::return_type update(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  using Command = msg::JointCommandArray;
  struct Frame
  {
    Command command{};
    bool received{false};
  };
  void read_states();
  void write_commands();

  std::vector<std::string> joints_;
  std::array<std::array<hardware_interface::LoanedCommandInterface *, 4>, kJointCount> commands_{};
  std::array<std::array<hardware_interface::LoanedStateInterface *, 3>, kJointCount> states_{};
  std::array<double, kJointCount> positions_{}, velocities_{}, efforts_{};
  Command current_command_{};
  realtime_tools::RealtimeBuffer<Frame> command_buffer_;
  // 仅消息回调与生命周期操作持锁；实时 update 不等待这把锁。
  std::mutex command_mutex_;
  bool accepting_commands_{false};
  rclcpp::Subscription<Command>::SharedPtr command_subscription_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr state_publisher_;
  std::unique_ptr<realtime_tools::RealtimePublisher<sensor_msgs::msg::JointState>> state_rt_publisher_;
  int64_t publish_period_ns_{10000000};
  int64_t last_publish_ns_{0};
  std::chrono::steady_clock::time_point last_publish_wall_{};
  bool published_{false};
};

}  // namespace dog_control
