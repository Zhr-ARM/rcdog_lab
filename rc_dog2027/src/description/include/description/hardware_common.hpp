#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <type_traits>

namespace dog_hw
{

inline constexpr std::size_t kBusCount = 4U;
inline constexpr std::size_t kMotorsPerBus = 3U;
inline constexpr std::size_t kJointCount = 12U;

inline constexpr std::array<const char *, kJointCount> kJointNames{
  "fl_hip_joint", "fl_thigh_joint", "fl_calf_joint",
  "fr_hip_joint", "fr_thigh_joint", "fr_calf_joint",
  "rl_hip_joint", "rl_thigh_joint", "rl_calf_joint",
  "rr_hip_joint", "rr_thigh_joint", "rr_calf_joint"};

inline constexpr std::array<const char *, 4> kCommandInterfaces{
  "position", "effort", "kp", "kd"};

inline constexpr std::array<const char *, 3> kStateInterfaces{
  "position", "velocity", "effort"};

inline constexpr const char * kImuSensorName = "imu_sensor";
inline constexpr std::size_t kImuStateCount = 11U;
inline constexpr std::array<const char *, kImuStateCount> kImuInterfaces{
  "orientation.x", "orientation.y", "orientation.z", "orientation.w",
  "angular_velocity.x", "angular_velocity.y", "angular_velocity.z",
  "linear_acceleration.x", "linear_acceleration.y", "linear_acceleration.z",
  "age_s"};

inline int find_joint_index(std::string_view name) noexcept
{
  for (std::size_t i = 0U; i < kJointCount; ++i) {
    if (name == kJointNames[i]) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

// Single-Producer Single-Consumer wait-free 3-slot triple buffer (ISO C++17 race-free, zero mutex).
template<typename T>
class TripleBuffer
{
  static_assert(std::is_trivially_copyable_v<T>, "TripleBuffer requires trivially copyable type");

public:
  TripleBuffer() = default;
  explicit TripleBuffer(const T & initial) noexcept
  : slots_{initial, initial, initial} {}

  void publish(const T & value) noexcept
  {
    slots_[write_idx_] = value;
    const auto prev = shared_.exchange(
      static_cast<std::uint8_t>(write_idx_ | kNewBit), std::memory_order_acq_rel);
    write_idx_ = prev & kIdxMask;
  }

  // Updates reader view to newest published slot if available; returns true when a new frame arrived.
  bool consume_latest() noexcept
  {
    const auto cur = shared_.load(std::memory_order_acquire);
    if ((cur & kNewBit) == 0U) {
      return false;
    }
    const auto prev = shared_.exchange(read_idx_, std::memory_order_acq_rel);
    read_idx_ = prev & kIdxMask;
    return true;
  }

  // Direct zero-copy read reference to the current reader-owned slot.
  const T & latest() noexcept
  {
    consume_latest();
    return slots_[read_idx_];
  }

private:
  static constexpr std::uint8_t kIdxMask = 0x03U;
  static constexpr std::uint8_t kNewBit = 0x04U;

  std::array<T, 3> slots_{};
  std::uint8_t write_idx_{0U};
  std::uint8_t read_idx_{2U};
  std::atomic<std::uint8_t> shared_{1U};
};

// Motor-module side command & state (before/after direction & external reduction mapping).
struct MotorCommand
{
  double position{0.0};
  double velocity{0.0};
  double torque{0.0};
  double kp{0.0};
  double kd{0.0};
};

struct MotorState
{
  std::uint8_t motor_id{0U};
  double position{0.0};
  double velocity{0.0};
  double torque{0.0};
};

// URDF joint side <-> motor module output side conversion.
struct JointTransmission
{
  double direction{1.0};
  double reduction{1.0};
  double offset{0.0};

  MotorCommand joint_to_motor(double pos, double effort_ff, double kp, double kd) const noexcept
  {
    const double r2 = reduction * reduction;
    return MotorCommand{
      direction * reduction * (pos - offset),
      0.0,
      direction * effort_ff / reduction,
      kp / r2,
      kd / r2};
  }

  void motor_to_joint(const MotorState & m, double & pos, double & vel, double & effort) const noexcept
  {
    pos = direction * m.position / reduction + offset;
    vel = direction * m.velocity / reduction;
    effort = direction * reduction * m.torque;
  }
};

// J60 MIT CAN protocol encoding limits & bit-exact quantization.
inline constexpr double kJ60PosMin = -40.0;
inline constexpr double kJ60PosMax = 40.0;
inline constexpr double kJ60VelMin = -40.0;
inline constexpr double kJ60VelMax = 40.0;
inline constexpr double kJ60KpMin = 0.0;
inline constexpr double kJ60KpMax = 1023.0;
inline constexpr double kJ60KdMin = 0.0;
inline constexpr double kJ60KdMax = 51.0;
inline constexpr double kJ60TorqueMin = -40.0;
inline constexpr double kJ60TorqueMax = 40.0;

inline constexpr std::uint32_t bit_mask(std::uint8_t bits) noexcept
{
  return (std::uint32_t{1U} << bits) - 1U;
}

inline std::uint32_t encode_scaled(
  double value, double minimum, double maximum, std::uint8_t bits) noexcept
{
  const double clamped = std::clamp(value, minimum, maximum);
  const auto max_u = bit_mask(bits);
  const double scaled = (clamped - minimum) * static_cast<double>(max_u) / (maximum - minimum);
  const long long rounded = std::llround(scaled);
  return static_cast<std::uint32_t>(std::clamp<long long>(rounded, 0LL, static_cast<long long>(max_u)));
}

inline double decode_scaled(
  std::uint32_t code, double minimum, double maximum, std::uint8_t bits) noexcept
{
  return static_cast<double>(code) * (maximum - minimum) / static_cast<double>(bit_mask(bits)) + minimum;
}

inline double quantize_scaled(
  double value, double minimum, double maximum, std::uint8_t bits) noexcept
{
  return decode_scaled(encode_scaled(value, minimum, maximum, bits), minimum, maximum, bits);
}

inline MotorCommand quantize_j60_command(const MotorCommand & cmd) noexcept
{
  if (!std::isfinite(cmd.position) || !std::isfinite(cmd.velocity) ||
    !std::isfinite(cmd.torque) || !std::isfinite(cmd.kp) || !std::isfinite(cmd.kd))
  {
    return {};
  }
  return MotorCommand{
    quantize_scaled(cmd.position, kJ60PosMin, kJ60PosMax, 16U),
    quantize_scaled(cmd.velocity, kJ60VelMin, kJ60VelMax, 14U),
    quantize_scaled(cmd.torque, kJ60TorqueMin, kJ60TorqueMax, 16U),
    quantize_scaled(cmd.kp, kJ60KpMin, kJ60KpMax, 10U),
    quantize_scaled(cmd.kd, kJ60KdMin, kJ60KdMax, 8U)};
}

}  // namespace dog_hw
