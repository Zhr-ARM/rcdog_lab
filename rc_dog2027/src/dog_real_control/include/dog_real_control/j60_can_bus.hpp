#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <string_view>
#include <thread>

#include "description/hardware_common.hpp"
#include "dog_real_control/j60_protocol.hpp"

namespace dog_real_control
{

class J60CanBus final
{
public:
  using Clock = std::chrono::steady_clock;
  using BusCommands = std::array<dog_hw::MotorCommand, dog_hw::kMotorsPerBus>;

  struct BusFeedback
  {
    std::array<dog_hw::MotorState, dog_hw::kMotorsPerBus> states{};
    std::array<std::int64_t, dog_hw::kMotorsPerBus> received_ns{};
    unsigned received_mask{0U};
  };

  J60CanBus() = default;
  ~J60CanBus();
  J60CanBus(const J60CanBus &) = delete;
  J60CanBus & operator=(const J60CanBus &) = delete;

  static std::int64_t now_ns() noexcept
  {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
      Clock::now().time_since_epoch()).count();
  }

  bool open(std::string_view interface_name, std::string & error_msg);
  void close() noexcept;

  bool disable(std::uint8_t motor_id, std::string & error_msg);
  bool enable(std::uint8_t motor_id, std::string & error_msg);
  bool error_reset(std::uint8_t motor_id, std::string & error_msg);
  bool set_zero_position(std::uint8_t motor_id, std::string & error_msg);
  bool set_can_timeout(std::uint8_t motor_id, std::uint8_t timeout_raw, std::string & error_msg);
  bool send_control_once(std::uint8_t motor_id, const dog_hw::MotorCommand & cmd, std::string & error_msg);
  void drain_replies(std::chrono::milliseconds timeout) noexcept;

  bool start_cyclic(double rate_hz, std::string & error_msg);
  void stop_cyclic() noexcept;
  bool wait_initial_feedback(std::chrono::milliseconds timeout) noexcept;

  void submit_commands(const BusCommands & commands) noexcept {cmd_buf_.publish(commands);}
  const BusFeedback & latest_feedback() noexcept {return fb_buf_.latest();}

  void request_damping(unsigned enabled_mask, double kd) noexcept;
  bool wait_damping_sent(std::chrono::milliseconds timeout) const noexcept;

private:
  bool set_feedback_only_filter(bool feedback_only, std::string & error_msg) noexcept;
  bool send_frame(const CanFrame & frame, std::chrono::milliseconds retry_timeout) noexcept;
  bool receive_frame(CanFrame & frame, std::chrono::milliseconds timeout) noexcept;
  bool ack_command(
    CanCmd cmd, std::uint8_t motor_id,
    const std::array<std::uint8_t, 8> & data, std::uint8_t dlc,
    std::chrono::milliseconds timeout, std::string & error_msg);
  void cyclic_loop(std::chrono::nanoseconds period) noexcept;

  int socket_fd_{-1};
  std::string interface_name_;
  std::thread thread_;
  std::atomic<bool> stopping_{false};

  dog_hw::TripleBuffer<BusCommands> cmd_buf_{};
  dog_hw::TripleBuffer<BusFeedback> fb_buf_{};

  std::atomic<unsigned> damping_mask_{0x7U};
  std::atomic<double> damping_kd_{1.8};
  std::atomic<bool> damping_locked_{false};
  std::atomic<bool> damping_sent_{false};
};

}  // namespace dog_real_control
