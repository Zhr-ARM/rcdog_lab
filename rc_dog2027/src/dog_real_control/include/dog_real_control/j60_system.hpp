#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <hardware_interface/system_interface.hpp>

#include "description/hardware_common.hpp"
#include "dog_real_control/j60_can_bus.hpp"

namespace dog_real_control
{

class J60System final : public hardware_interface::SystemInterface
{
public:
  J60System() = default;
  ~J60System() override;

  hardware_interface::CallbackReturn on_init(
    const hardware_interface::HardwareInfo & info) override;
  hardware_interface::CallbackReturn on_configure(
    const rclcpp_lifecycle::State & previous_state) override;
  hardware_interface::CallbackReturn on_activate(
    const rclcpp_lifecycle::State & previous_state) override;
  hardware_interface::CallbackReturn on_deactivate(
    const rclcpp_lifecycle::State & previous_state) override;
  hardware_interface::CallbackReturn on_cleanup(
    const rclcpp_lifecycle::State & previous_state) override;
  hardware_interface::CallbackReturn on_shutdown(
    const rclcpp_lifecycle::State & previous_state) override;
  hardware_interface::CallbackReturn on_error(
    const rclcpp_lifecycle::State & previous_state) override;

  std::vector<hardware_interface::StateInterface> export_state_interfaces() override;
  std::vector<hardware_interface::CommandInterface> export_command_interfaces() override;

  hardware_interface::return_type read(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;
  hardware_interface::return_type write(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  bool refresh_enabled_motors();
  void lock_fault_damping(const char * reason) noexcept;
  bool stop_motors() noexcept;
  void close_buses() noexcept;

  // Indexed in canonical FL, FR, RL, RR order, just like buses_.
  std::array<std::string, dog_hw::kBusCount> can_interfaces_{};
  std::array<dog_hw::JointTransmission, dog_hw::kJointCount> transmissions_{};
  std::array<std::unique_ptr<J60CanBus>, dog_hw::kBusCount> buses_{};
  std::array<bool, dog_hw::kJointCount> enabled_{};

  std::array<double, dog_hw::kJointCount> state_positions_{};
  std::array<double, dog_hw::kJointCount> state_velocities_{};
  std::array<double, dog_hw::kJointCount> state_efforts_{};
  std::array<double, dog_hw::kJointCount> command_positions_{};
  std::array<double, dog_hw::kJointCount> command_efforts_{};
  std::array<double, dog_hw::kJointCount> command_kp_{};
  std::array<double, dog_hw::kJointCount> command_kd_{};

  bool armed_{true};
  bool set_zero_on_start_{true};
  bool zero_done_{false};
  double can_rate_hz_{500.0};
  std::uint8_t can_timeout_raw_{0U};
  double shutdown_damping_s_{3.0};
  double shutdown_damping_kd_{1.8};
  double feedback_timeout_s_{0.2};

  std::atomic<bool> active_{false};
  std::atomic<bool> fault_damping_{false};
  std::mutex stop_mutex_;
};

}  // namespace dog_real_control
