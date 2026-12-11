#include "dog_real_control/j60_can_bus.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>

#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace dog_real_control
{
namespace
{
constexpr auto kMaintenanceTimeout = std::chrono::milliseconds{200};
constexpr auto kSetZeroTimeout = std::chrono::milliseconds{500};

int remaining_ms(J60CanBus::Clock::time_point deadline) noexcept
{
  const auto rem = deadline - J60CanBus::Clock::now();
  if (rem <= J60CanBus::Clock::duration::zero()) {return 0;}
  return static_cast<int>(std::chrono::ceil<std::chrono::milliseconds>(rem).count());
}
}  // namespace

J60CanBus::~J60CanBus() {close();}

bool J60CanBus::open(std::string_view interface_name, std::string & error_msg)
{
  close();
  interface_name_ = std::string{interface_name};
  const unsigned idx = ::if_nametoindex(interface_name_.c_str());
  if (idx == 0U) {
    error_msg = "CAN interface not found: " + interface_name_;
    return false;
  }
  const int fd = ::socket(PF_CAN, SOCK_RAW | SOCK_NONBLOCK | SOCK_CLOEXEC, CAN_RAW);
  if (fd < 0) {
    error_msg = std::string("socket(PF_CAN) failed: ") + std::strerror(errno);
    return false;
  }
  constexpr int rcvbuf = 1024 * 1024;
  static_cast<void>(::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf)));

  sockaddr_can addr{};
  addr.can_family = AF_CAN;
  addr.can_ifindex = static_cast<int>(idx);
  if (::bind(fd, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) < 0) {
    error_msg = "bind(" + interface_name_ + ") failed: " + std::strerror(errno);
    ::close(fd);
    return false;
  }
  socket_fd_ = fd;
  if (!set_feedback_only_filter(false, error_msg)) {
    close();
    return false;
  }
  return true;
}

void J60CanBus::close() noexcept
{
  stop_cyclic();
  if (socket_fd_ >= 0) {
    ::close(socket_fd_);
    socket_fd_ = -1;
  }
}

bool J60CanBus::set_feedback_only_filter(bool feedback_only, std::string & error_msg) noexcept
{
  if (socket_fd_ < 0) {
    error_msg = "CAN socket not open";
    return false;
  }
  constexpr canid_t flags = CAN_EFF_FLAG | CAN_RTR_FLAG;
  std::array<can_filter, dog_hw::kMotorsPerBus> filters{};
  std::size_t count = 1U;
  if (feedback_only) {
    count = dog_hw::kMotorsPerBus;
    for (std::size_t id = 0U; id < dog_hw::kMotorsPerBus; ++id) {
      filters[id] = {
        static_cast<canid_t>(request_can_id(CanCmd::kControl, static_cast<std::uint8_t>(id)) | kResponseFlag),
        CAN_SFF_MASK | flags};
    }
  } else {
    filters[0] = {0U, flags};
  }
  if (::setsockopt(socket_fd_, SOL_CAN_RAW, CAN_RAW_FILTER,
      filters.data(), static_cast<socklen_t>(count * sizeof(can_filter))) < 0)
  {
    error_msg = std::string("CAN_RAW_FILTER failed: ") + std::strerror(errno);
    return false;
  }
  return true;
}

bool J60CanBus::send_frame(const CanFrame & frame, std::chrono::milliseconds retry_timeout) noexcept
{
  if (socket_fd_ < 0) {return false;}
  can_frame raw{};
  raw.can_id = frame.id & CAN_SFF_MASK;
  raw.can_dlc = frame.dlc;
  std::copy_n(frame.data.begin(), std::min<std::size_t>(frame.dlc, 8U), raw.data);

  const auto deadline = Clock::now() + retry_timeout;
  while (true) {
    const ssize_t n = ::send(socket_fd_, &raw, sizeof(raw), MSG_DONTWAIT | MSG_NOSIGNAL);
    if (n == static_cast<ssize_t>(sizeof(raw))) {return true;}
    const int err = errno;
    if (err == EINTR) {continue;}
    if ((err == EAGAIN || err == EWOULDBLOCK || err == ENOBUFS) &&
      retry_timeout.count() > 0 && Clock::now() < deadline)
    {
      pollfd pfd{socket_fd_, POLLOUT, 0};
      static_cast<void>(::poll(&pfd, 1U, std::max(1, remaining_ms(deadline))));
      continue;
    }
    return false;
  }
}

bool J60CanBus::receive_frame(CanFrame & frame, std::chrono::milliseconds timeout) noexcept
{
  if (socket_fd_ < 0) {return false;}
  const auto deadline = Clock::now() + timeout;
  for (int guard = 0; guard < 64; ++guard) {
    if (timeout.count() > 0) {
      pollfd pfd{socket_fd_, POLLIN, 0};
      const int avail = ::poll(&pfd, 1U, remaining_ms(deadline));
      if (avail == 0) {return false;}
      if (avail < 0) {
        if (errno == EINTR && Clock::now() < deadline) {continue;}
        return false;
      }
    }
    can_frame raw{};
    const ssize_t n = ::recv(socket_fd_, &raw, sizeof(raw), MSG_DONTWAIT);
    if (n < 0) {
      if (errno == EINTR) {continue;}
      return false;
    }
    if (n != static_cast<ssize_t>(sizeof(raw))) {continue;}
    if ((raw.can_id & ~CAN_SFF_MASK) != 0U || raw.can_dlc > CAN_MAX_DLEN) {
      if (timeout.count() == 0 || Clock::now() >= deadline) {return false;}
      continue;
    }
    frame.id = static_cast<std::uint16_t>(raw.can_id & CAN_SFF_MASK);
    frame.dlc = raw.can_dlc;
    frame.data.fill(0U);
    std::copy_n(raw.data, raw.can_dlc, frame.data.begin());
    return true;
  }
  return false;
}

bool J60CanBus::ack_command(
  CanCmd cmd, std::uint8_t motor_id,
  const std::array<std::uint8_t, 8> & data, std::uint8_t dlc,
  std::chrono::milliseconds timeout, std::string & error_msg)
{
  CanFrame req{};
  make_request_frame(cmd, motor_id, data, dlc, req);
  if (!send_frame(req, std::chrono::milliseconds{2})) {
    error_msg = interface_name_ + " motor " + std::to_string(motor_id) + ": send failed";
    return false;
  }
  const auto expected = static_cast<std::uint16_t>(request_can_id(cmd, motor_id) | kResponseFlag);
  const auto deadline = Clock::now() + timeout;
  while (Clock::now() < deadline) {
    CanFrame reply{};
    if (!receive_frame(reply, std::chrono::milliseconds{remaining_ms(deadline)})) {break;}
    if (reply.id == expected) {
      if (reply.dlc != 1U || reply.data[0] != 0U) {
        error_msg = interface_name_ + " motor " + std::to_string(motor_id) + ": negative ACK";
        return false;
      }
      return true;
    }
  }
  error_msg = interface_name_ + " motor " + std::to_string(motor_id) + ": ACK timeout";
  return false;
}

bool J60CanBus::disable(std::uint8_t id, std::string & err)
{
  return ack_command(CanCmd::kDisable, id, {}, 0U, kMaintenanceTimeout, err);
}
bool J60CanBus::enable(std::uint8_t id, std::string & err)
{
  return ack_command(CanCmd::kEnable, id, {}, 0U, kMaintenanceTimeout, err);
}
bool J60CanBus::error_reset(std::uint8_t id, std::string & err)
{
  return ack_command(CanCmd::kErrorReset, id, {}, 0U, kMaintenanceTimeout, err);
}
bool J60CanBus::set_zero_position(std::uint8_t id, std::string & err)
{
  return ack_command(CanCmd::kSetZero, id, {}, 0U, kSetZeroTimeout, err);
}
bool J60CanBus::set_can_timeout(std::uint8_t id, std::uint8_t raw, std::string & err)
{
  return ack_command(CanCmd::kSetCanTimeout, id, {raw}, 1U, kMaintenanceTimeout, err);
}

bool J60CanBus::send_control_once(
  std::uint8_t id, const dog_hw::MotorCommand & cmd, std::string & err)
{
  CanFrame frame{};
  encode_control_command(id, cmd, frame);
  if (!send_frame(frame, std::chrono::milliseconds{2})) {
    err = interface_name_ + " motor " + std::to_string(id) + ": control send failed";
    return false;
  }
  return true;
}

void J60CanBus::drain_replies(std::chrono::milliseconds timeout) noexcept
{
  CanFrame frame{};
  const auto deadline = Clock::now() + timeout;
  while (receive_frame(frame, std::chrono::milliseconds{remaining_ms(deadline)})) {
    if (Clock::now() >= deadline) {break;}
  }
}

bool J60CanBus::start_cyclic(double rate_hz, std::string & error_msg)
{
  stop_cyclic();
  if (!set_feedback_only_filter(true, error_msg)) {return false;}
  const double clamped_hz = std::clamp(std::isfinite(rate_hz) ? rate_hz : 500.0, 50.0, 1000.0);
  const auto period = std::chrono::nanoseconds(static_cast<std::int64_t>(1.0e9 / clamped_hz));

  cmd_buf_.publish({});
  fb_buf_.publish({});
  damping_mask_.store(0x7U, std::memory_order_relaxed);
  damping_kd_.store(1.8, std::memory_order_relaxed);
  damping_sent_.store(false, std::memory_order_relaxed);
  damping_locked_.store(false, std::memory_order_release);
  stopping_.store(false, std::memory_order_release);

  thread_ = std::thread(&J60CanBus::cyclic_loop, this, period);
  return true;
}

void J60CanBus::stop_cyclic() noexcept
{
  stopping_.store(true, std::memory_order_release);
  if (thread_.joinable()) {thread_.join();}
  if (socket_fd_ >= 0) {
    std::string ignored;
    static_cast<void>(set_feedback_only_filter(false, ignored));
  }
}

bool J60CanBus::wait_initial_feedback(std::chrono::milliseconds timeout) noexcept
{
  const auto deadline = Clock::now() + timeout;
  while (Clock::now() < deadline && !stopping_.load(std::memory_order_acquire)) {
    if ((fb_buf_.latest().received_mask & 0x7U) == 0x7U) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  return (fb_buf_.latest().received_mask & 0x7U) == 0x7U;
}

void J60CanBus::request_damping(unsigned enabled_mask, double kd) noexcept
{
  damping_mask_.store(enabled_mask & 0x7U, std::memory_order_relaxed);
  damping_kd_.store(kd, std::memory_order_relaxed);
  damping_locked_.store(true, std::memory_order_release);
}

bool J60CanBus::wait_damping_sent(std::chrono::milliseconds timeout) const noexcept
{
  const auto deadline = Clock::now() + timeout;
  while (Clock::now() < deadline && !stopping_.load(std::memory_order_acquire)) {
    if (damping_sent_.load(std::memory_order_acquire)) {return true;}
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  return damping_sent_.load(std::memory_order_acquire);
}

void J60CanBus::cyclic_loop(std::chrono::nanoseconds period) noexcept
{
  BusFeedback local{};
  auto next_wake = Clock::now();

  const auto drain = [&]() {
    CanFrame frame{};
    for (int i = 0; i < 32; ++i) {
      if (!receive_frame(frame, std::chrono::milliseconds{0})) {break;}
      if (frame.dlc != 8U || (frame.id & kResponseFlag) == 0U ||
        (frame.id >> kCommandShift) != static_cast<std::uint16_t>(CanCmd::kControl))
      {
        continue;
      }
      dog_hw::MotorState st{};
      decode_control_feedback(frame, st);
      if (st.motor_id < dog_hw::kMotorsPerBus) {
        local.states[st.motor_id] = st;
        local.received_ns[st.motor_id] = now_ns();
        local.received_mask |= (1U << st.motor_id);
      }
    }
  };

  while (!stopping_.load(std::memory_order_acquire)) {
    drain();

    const bool damping = damping_locked_.load(std::memory_order_acquire);
    const unsigned mask = damping ? damping_mask_.load(std::memory_order_relaxed) : 0x7U;
    BusCommands cmds{};
    if (damping) {
      const double kd = damping_kd_.load(std::memory_order_relaxed);
      for (std::size_t m = 0U; m < dog_hw::kMotorsPerBus; ++m) {
        if ((mask & (1U << m)) != 0U) {cmds[m].kd = kd;}
      }
    } else {
      cmds = cmd_buf_.latest();
    }

    for (std::size_t m = 0U; m < dog_hw::kMotorsPerBus; ++m) {
      if ((mask & (1U << m)) == 0U) {continue;}
      CanFrame frame{};
      encode_control_command(static_cast<std::uint8_t>(m), cmds[m], frame);
      static_cast<void>(send_frame(frame, std::chrono::milliseconds{0}));
    }
    if (damping) {
      damping_sent_.store(true, std::memory_order_release);
    }

    // Short micro-wait to let 1Mbps CAN replies arrive within the same cycle
    std::this_thread::sleep_for(std::chrono::microseconds{650});
    drain();
    fb_buf_.publish(local);

    next_wake += period;
    const auto now = Clock::now();
    if (next_wake < now) {next_wake = now;}
    std::this_thread::sleep_until(next_wake);
  }
}

}  // namespace dog_real_control
