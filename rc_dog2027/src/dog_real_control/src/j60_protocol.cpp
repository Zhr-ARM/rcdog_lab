#include "dog_real_control/j60_protocol.hpp"

#include <cmath>

namespace dog_real_control
{

void make_request_frame(
  CanCmd cmd, std::uint8_t motor_id,
  const std::array<std::uint8_t, 8> & data, std::uint8_t dlc, CanFrame & frame) noexcept
{
  frame.id = request_can_id(cmd, motor_id);
  frame.dlc = dlc;
  frame.data = data;
}

void encode_control_command(
  std::uint8_t motor_id, const dog_hw::MotorCommand & command, CanFrame & frame) noexcept
{
  dog_hw::MotorCommand safe = command;
  if (!std::isfinite(safe.position) || !std::isfinite(safe.velocity) ||
    !std::isfinite(safe.torque) || !std::isfinite(safe.kp) || !std::isfinite(safe.kd))
  {
    safe = {};
  }

  const auto pos = dog_hw::encode_scaled(safe.position, dog_hw::kJ60PosMin, dog_hw::kJ60PosMax, 16U);
  const auto vel = dog_hw::encode_scaled(safe.velocity, dog_hw::kJ60VelMin, dog_hw::kJ60VelMax, 14U);
  const auto kp = dog_hw::encode_scaled(safe.kp, dog_hw::kJ60KpMin, dog_hw::kJ60KpMax, 10U);
  const auto kd = dog_hw::encode_scaled(safe.kd, dog_hw::kJ60KdMin, dog_hw::kJ60KdMax, 8U);
  const auto tau = dog_hw::encode_scaled(safe.torque, dog_hw::kJ60TorqueMin, dog_hw::kJ60TorqueMax, 16U);

  std::array<std::uint8_t, 8> d{};
  d[0] = static_cast<std::uint8_t>(pos);
  d[1] = static_cast<std::uint8_t>(pos >> 8U);
  d[2] = static_cast<std::uint8_t>(vel);
  d[3] = static_cast<std::uint8_t>(((vel >> 8U) & 0x3fU) | ((kp & 0x03U) << 6U));
  d[4] = static_cast<std::uint8_t>(kp >> 2U);
  d[5] = static_cast<std::uint8_t>(kd);
  d[6] = static_cast<std::uint8_t>(tau);
  d[7] = static_cast<std::uint8_t>(tau >> 8U);
  make_request_frame(CanCmd::kControl, motor_id, d, 8U, frame);
}

void decode_control_feedback(const CanFrame & frame, dog_hw::MotorState & state) noexcept
{
  std::uint64_t payload = 0U;
  for (std::size_t i = 0U; i < frame.data.size(); ++i) {
    payload |= static_cast<std::uint64_t>(frame.data[i]) << (i * 8U);
  }
  const auto pos = static_cast<std::uint32_t>(payload & dog_hw::bit_mask(20U));
  const auto vel = static_cast<std::uint32_t>((payload >> 20U) & dog_hw::bit_mask(20U));
  const auto tau = static_cast<std::uint32_t>((payload >> 40U) & dog_hw::bit_mask(16U));

  state.motor_id = static_cast<std::uint8_t>(frame.id & 0x000fU);
  state.position = dog_hw::decode_scaled(pos, dog_hw::kJ60PosMin, dog_hw::kJ60PosMax, 20U);
  state.velocity = dog_hw::decode_scaled(vel, dog_hw::kJ60VelMin, dog_hw::kJ60VelMax, 20U);
  state.torque = dog_hw::decode_scaled(tau, dog_hw::kJ60TorqueMin, dog_hw::kJ60TorqueMax, 16U);
}

}  // namespace dog_real_control
