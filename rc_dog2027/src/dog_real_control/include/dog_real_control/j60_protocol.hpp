#pragma once

#include <array>
#include <cstdint>

#include "description/hardware_common.hpp"

namespace dog_real_control
{

inline constexpr std::uint8_t kCommandShift = 5U;
inline constexpr std::uint16_t kResponseFlag = 0x0010U;

enum class CanCmd : std::uint8_t
{
  kDisable = 1U,
  kEnable = 2U,
  kControl = 4U,
  kSetZero = 6U,
  kSetCanTimeout = 9U,
  kErrorReset = 17U,
};

struct CanFrame
{
  std::uint16_t id{0U};
  std::uint8_t dlc{0U};
  std::array<std::uint8_t, 8> data{};
};

constexpr std::uint16_t request_can_id(CanCmd cmd, std::uint8_t motor_id) noexcept
{
  return static_cast<std::uint16_t>(
    (static_cast<std::uint16_t>(cmd) << kCommandShift) | (motor_id & 0x0fU));
}

void make_request_frame(
  CanCmd cmd, std::uint8_t motor_id,
  const std::array<std::uint8_t, 8> & data, std::uint8_t dlc, CanFrame & frame) noexcept;

void encode_control_command(
  std::uint8_t motor_id, const dog_hw::MotorCommand & command, CanFrame & frame) noexcept;

void decode_control_feedback(const CanFrame & frame, dog_hw::MotorState & state) noexcept;

}  // namespace dog_real_control
