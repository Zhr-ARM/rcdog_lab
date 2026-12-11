#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include <hardware_interface/system_interface.hpp>

#include "description/hardware_common.hpp"

namespace dog_sim_control
{

class MujocoRuntime;

class MujocoSystem final : public hardware_interface::SystemInterface
{
public:
  MujocoSystem() = default;
  explicit MujocoSystem(std::shared_ptr<MujocoRuntime> runtime);
  ~MujocoSystem() override;

  hardware_interface::CallbackReturn on_init(
    const hardware_interface::HardwareInfo & info) override;
  hardware_interface::CallbackReturn on_activate(
    const rclcpp_lifecycle::State & previous_state) override;
  hardware_interface::CallbackReturn on_deactivate(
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
  void read_unlocked();
  void zero_output_unlocked();

  std::shared_ptr<MujocoRuntime> runtime_;
  std::array<dog_hw::JointTransmission, dog_hw::kJointCount> transmissions_{};
  int imu_ori_adr_{-1};
  int imu_gyro_adr_{-1};
  int imu_acc_adr_{-1};

  std::array<double, dog_hw::kJointCount> state_positions_{};
  std::array<double, dog_hw::kJointCount> state_velocities_{};
  std::array<double, dog_hw::kJointCount> state_efforts_{};
  std::array<double, dog_hw::kImuStateCount> state_imu_{0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0};

  std::array<double, dog_hw::kJointCount> command_positions_{};
  std::array<double, dog_hw::kJointCount> command_efforts_{};
  std::array<double, dog_hw::kJointCount> command_kp_{};
  std::array<double, dog_hw::kJointCount> command_kd_{};

  std::atomic<bool> active_{false};
};

}  // namespace dog_sim_control
