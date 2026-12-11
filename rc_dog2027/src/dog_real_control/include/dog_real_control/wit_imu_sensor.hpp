#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

#include <hardware_interface/sensor_interface.hpp>

#include "description/hardware_common.hpp"

namespace dog_real_control
{

class WitImuSensor final : public hardware_interface::SensorInterface
{
public:
  WitImuSensor() = default;
  ~WitImuSensor() override;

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

  hardware_interface::return_type read(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  using Vec3 = std::array<double, 3>;
  using Quat = std::array<double, 4>;  // x, y, z, w

  struct ImuSample
  {
    Quat ori_xyzw{0.0, 0.0, 0.0, 1.0};
    Vec3 gyro{};
    Vec3 acc{};
    std::int64_t stamp_ns{0};
  };

  class BiquadLowPass3
  {
  public:
    void configure(double cutoff_hz, double sample_rate_hz) noexcept;
    void reset() noexcept;
    Vec3 apply(const Vec3 & x) noexcept;

  private:
    bool enabled_{false};
    bool initialized_{false};
    double b0_{1.0}, b1_{0.0}, b2_{0.0}, a1_{0.0}, a2_{0.0};
    Vec3 z1_{}, z2_{};
  };

  static std::int64_t now_ns() noexcept
  {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  bool open_port() noexcept;
  void close_port() noexcept;
  void stop_worker() noexcept;
  void run_serial() noexcept;
  void feed_byte(std::uint8_t byte) noexcept;
  void handle_frame(const std::uint8_t * f) noexcept;
  void emit_if_ready() noexcept;

  bool enabled_{true};
  std::string port_{"/dev/ttyimu_ch340"};
  std::string fallback_port_{"/dev/ttyUSB0"};
  int baud_{230400};
  Quat q_base_sensor_{0.0, 0.0, 0.0, 1.0};
  double sample_rate_hz_{200.0};
  double gyro_lpf_hz_{30.0};
  std::size_t bias_calib_samples_{100U};

  int fd_{-1};
  std::atomic<bool> stopping_{false};
  std::thread worker_;

  std::array<std::uint8_t, 11> frame_buf_{};
  std::size_t frame_pos_{0U};
  Vec3 raw_acc_{};
  Vec3 raw_gyro_{};
  Quat raw_ori_{0.0, 0.0, 0.0, 1.0};
  bool has_gyro_{false};
  bool has_ori_{false};
  bool seen_quat_{false};

  BiquadLowPass3 gyro_lpf_{};
  Vec3 gyro_bias_{};
  Vec3 bias_sum_{};
  std::size_t bias_still_count_{0U};
  std::size_t bias_total_count_{0U};
  bool bias_done_{true};

  dog_hw::TripleBuffer<ImuSample> sample_buf_{};
  std::array<double, dog_hw::kImuStateCount> state_imu_{0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1.0e9};
};

}  // namespace dog_real_control
