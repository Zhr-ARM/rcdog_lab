#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <hardware_interface/system_interface.hpp>

#include "sim_controller/sim_sdk.hpp"

namespace sim_controller
{

class MujocoRuntime;

// ros2_control 使用绝对 URDF 关节坐标，SDK 使用带方向、减速比和软件零位的模组坐标。
class MujocoSystem : public hardware_interface::SystemInterface
{
public:
  MujocoSystem();
  explicit MujocoSystem(std::shared_ptr<MujocoRuntime> runtime);
  ~MujocoSystem() override;

  hardware_interface::CallbackReturn on_init(
    const hardware_interface::HardwareInfo & info) override;
  std::vector<hardware_interface::StateInterface> export_state_interfaces() override;
  std::vector<hardware_interface::CommandInterface> export_command_interfaces() override;

  hardware_interface::CallbackReturn on_activate(
    const rclcpp_lifecycle::State & previous_state) override;
  hardware_interface::CallbackReturn on_deactivate(
    const rclcpp_lifecycle::State & previous_state) override;
  hardware_interface::CallbackReturn on_shutdown(
    const rclcpp_lifecycle::State & previous_state) override;
  hardware_interface::CallbackReturn on_error(
    const rclcpp_lifecycle::State & previous_state) override;

  hardware_interface::return_type prepare_command_mode_switch(
    const std::vector<std::string> & start_interfaces,
    const std::vector<std::string> & stop_interfaces) override;
  hardware_interface::return_type perform_command_mode_switch(
    const std::vector<std::string> & start_interfaces,
    const std::vector<std::string> & stop_interfaces) override;

  hardware_interface::return_type read(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;
  hardware_interface::return_type write(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  bool complete_interface_groups(const std::vector<std::string> & interfaces) const;
  void read_unlocked();
  void zero_output_unlocked();
  void start_owned_thread();
  void stop_owned_thread();
  hardware_interface::CallbackReturn stop_output();

  std::shared_ptr<MujocoRuntime> runtime_;
  bool owns_runtime_{true};
  std::atomic<bool> active_{false};
  std::atomic<bool> thread_stop_{false};
  std::atomic<bool> thread_failed_{false};
  std::thread physics_thread_;
  std::array<double, kJointCount> state_positions_{};
  std::array<double, kJointCount> state_velocities_{};
  std::array<double, kJointCount> state_efforts_{};
  std::array<double, kJointCount> command_positions_{};
  std::array<double, kJointCount> command_efforts_{};
  std::array<double, kJointCount> command_kp_{};
  std::array<double, kJointCount> command_kd_{};
};

}  // namespace sim_controller
