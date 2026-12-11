#include "dog_real_control/wit_imu_sensor.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <fcntl.h>
#include <linux/serial.h>
#include <poll.h>
#include <stdexcept>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>
#include <unordered_map>

#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/logging.hpp>

namespace dog_real_control
{
namespace
{
constexpr double kPi = 3.14159265358979323846;
constexpr double kGravity = 9.80665;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kStillThresholdRadS = 0.08;

speed_t to_baud(int baud)
{
  switch (baud) {
    case 9600: return B9600;
    case 38400: return B38400;
    case 57600: return B57600;
    case 115200: return B115200;
    case 230400: return B230400;
    case 460800: return B460800;
    case 921600: return B921600;
    default: throw std::invalid_argument("Unsupported IMU baud: " + std::to_string(baud));
  }
}

std::int16_t le_i16(const std::uint8_t * p) noexcept
{
  return static_cast<std::int16_t>(
    static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8U));
}

std::array<double, 4> norm_quat(const std::array<double, 4> & q) noexcept
{
  const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (n < 1.0e-12) {return {0.0, 0.0, 0.0, 1.0};}
  return {q[0] / n, q[1] / n, q[2] / n, q[3] / n};
}

std::array<double, 4> conj_quat(const std::array<double, 4> & q) noexcept
{
  return {-q[0], -q[1], -q[2], q[3]};
}

std::array<double, 4> mul_quat(const std::array<double, 4> & a, const std::array<double, 4> & b) noexcept
{
  return {
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]};
}

std::array<double, 3> rot_vec(const std::array<double, 4> & q, const std::array<double, 3> & v) noexcept
{
  const auto r = mul_quat(mul_quat(q, {v[0], v[1], v[2], 0.0}), conj_quat(q));
  return {r[0], r[1], r[2]};
}

std::array<double, 4> quat_from_rpy(double r, double p, double y) noexcept
{
  const double cr = std::cos(0.5 * r), sr = std::sin(0.5 * r);
  const double cp = std::cos(0.5 * p), sp = std::sin(0.5 * p);
  const double cy = std::cos(0.5 * y), sy = std::sin(0.5 * y);
  return norm_quat({
    sr * cp * cy - cr * sp * sy,
    cr * sp * cy + sr * cp * sy,
    cr * cp * sy - sr * sp * cy,
    cr * cp * cy + sr * sp * sy});
}

bool checksum_ok(const std::uint8_t * f) noexcept
{
  std::uint8_t sum = 0U;
  for (std::size_t i = 0U; i < 10U; ++i) {
    sum = static_cast<std::uint8_t>(sum + f[i]);
  }
  return sum == f[10];
}

std::string get_str(
  const std::unordered_map<std::string, std::string> & m,
  const std::string & k, const std::string & def)
{
  const auto it = m.find(k);
  return it == m.end() ? def : it->second;
}

double get_dbl(
  const std::unordered_map<std::string, std::string> & m,
  const std::string & k, double def)
{
  const auto it = m.find(k);
  return it == m.end() ? def : std::stod(it->second);
}
}  // namespace

void WitImuSensor::BiquadLowPass3::configure(double cutoff_hz, double sample_rate_hz) noexcept
{
  reset();
  if (cutoff_hz <= 0.0 || sample_rate_hz <= 0.0) {
    enabled_ = false;
    return;
  }
  const double fc = std::min(cutoff_hz, 0.45 * sample_rate_hz);
  const double k = std::tan(kPi * fc / sample_rate_hz);
  const double k2 = k * k;
  const double s2k = std::sqrt(2.0) * k;
  const double norm = 1.0 / (1.0 + s2k + k2);
  b0_ = k2 * norm;
  b1_ = 2.0 * b0_;
  b2_ = b0_;
  a1_ = 2.0 * (k2 - 1.0) * norm;
  a2_ = (1.0 - s2k + k2) * norm;
  enabled_ = true;
}

void WitImuSensor::BiquadLowPass3::reset() noexcept
{
  initialized_ = false;
  z1_.fill(0.0);
  z2_.fill(0.0);
}

WitImuSensor::Vec3 WitImuSensor::BiquadLowPass3::apply(const Vec3 & x) noexcept
{
  if (!enabled_) {return x;}
  if (!initialized_) {
    for (std::size_t i = 0U; i < 3U; ++i) {
      z1_[i] = (1.0 - b0_) * x[i];
      z2_[i] = (b2_ - a2_) * x[i];
    }
    initialized_ = true;
    return x;
  }
  Vec3 y{};
  for (std::size_t i = 0U; i < 3U; ++i) {
    const double xi = x[i];
    const double yi = b0_ * xi + z1_[i];
    z1_[i] = b1_ * xi - a1_ * yi + z2_[i];
    z2_[i] = b2_ * xi - a2_ * yi;
    y[i] = yi;
  }
  return y;
}

WitImuSensor::~WitImuSensor() {stop_worker();}

hardware_interface::CallbackReturn WitImuSensor::on_init(
  const hardware_interface::HardwareInfo & info)
{
  if (hardware_interface::SensorInterface::on_init(info) !=
    hardware_interface::CallbackReturn::SUCCESS)
  {
    return hardware_interface::CallbackReturn::ERROR;
  }
  try {
    if (info_.sensors.size() != 1U || info_.sensors[0].name != dog_hw::kImuSensorName ||
      info_.sensors[0].state_interfaces.size() != dog_hw::kImuStateCount)
    {
      throw std::invalid_argument("WitImuSensor requires imu_sensor with 11 state interfaces");
    }
    const auto & p = info_.hardware_parameters;
    const auto en_str = get_str(p, "enabled", "true");
    enabled_ = (en_str == "true" || en_str == "1");
    port_ = get_str(p, "port", "/dev/ttyimu_ch340");
    fallback_port_ = get_str(p, "fallback_port", "/dev/ttyUSB0");
    baud_ = static_cast<int>(get_dbl(p, "baud", 230400.0));
    static_cast<void>(to_baud(baud_));
    const double yaw_deg = get_dbl(p, "yaw_deg", 180.0);
    q_base_sensor_ = quat_from_rpy(0.0, 0.0, yaw_deg * kDegToRad);
    sample_rate_hz_ = get_dbl(p, "sample_rate_hz", 200.0);
    gyro_lpf_hz_ = get_dbl(p, "gyro_lpf_cutoff_hz", 30.0);
    const double calib_s = get_dbl(p, "gyro_bias_calib_s", 0.5);

    gyro_lpf_.configure(gyro_lpf_hz_, sample_rate_hz_);
    bias_calib_samples_ = (calib_s > 0.0 && sample_rate_hz_ > 0.0) ?
      static_cast<std::size_t>(std::llround(calib_s * sample_rate_hz_)) : 0U;
    bias_done_ = (bias_calib_samples_ == 0U);
    return hardware_interface::CallbackReturn::SUCCESS;
  } catch (const std::exception & e) {
    RCLCPP_ERROR(rclcpp::get_logger("WitImuSensor"), "on_init failed: %s", e.what());
    return hardware_interface::CallbackReturn::ERROR;
  }
}

std::vector<hardware_interface::StateInterface> WitImuSensor::export_state_interfaces()
{
  std::vector<hardware_interface::StateInterface> out;
  out.reserve(dog_hw::kImuStateCount);
  for (std::size_t k = 0U; k < dog_hw::kImuStateCount; ++k) {
    out.emplace_back(dog_hw::kImuSensorName, dog_hw::kImuInterfaces[k], &state_imu_[k]);
  }
  return out;
}

hardware_interface::CallbackReturn WitImuSensor::on_activate(const rclcpp_lifecycle::State &)
{
  stop_worker();
  state_imu_ = {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1.0e9};
  sample_buf_.publish(ImuSample{});
  if (!enabled_) {
    RCLCPP_WARN(rclcpp::get_logger("WitImuSensor"), "IMU disabled (use_imu=false); reporting offline age_s");
    return hardware_interface::CallbackReturn::SUCCESS;
  }
  stopping_.store(false, std::memory_order_release);
  worker_ = std::thread(&WitImuSensor::run_serial, this);
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn WitImuSensor::on_deactivate(const rclcpp_lifecycle::State &)
{
  stop_worker();
  return hardware_interface::CallbackReturn::SUCCESS;
}
hardware_interface::CallbackReturn WitImuSensor::on_shutdown(const rclcpp_lifecycle::State & s)
{
  return on_deactivate(s);
}
hardware_interface::CallbackReturn WitImuSensor::on_error(const rclcpp_lifecycle::State & s)
{
  return on_deactivate(s);
}

void WitImuSensor::stop_worker() noexcept
{
  stopping_.store(true, std::memory_order_release);
  if (worker_.joinable()) {worker_.join();}
  close_port();
}

bool WitImuSensor::open_port() noexcept
{
  close_port();
  const speed_t bspeed = to_baud(baud_);
  for (const auto & path : {port_, fallback_port_}) {
    if (path.empty()) {continue;}
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOCTTY | O_NONBLOCK);
    if (fd < 0) {continue;}
    termios tio{};
    if (::tcgetattr(fd, &tio) != 0) {::close(fd); continue;}
    ::cfmakeraw(&tio);
    ::cfsetispeed(&tio, bspeed);
    ::cfsetospeed(&tio, bspeed);
    tio.c_cflag |= (CLOCAL | CREAD);
    tio.c_cflag &= ~(CSTOPB | CRTSCTS);
    tio.c_cc[VMIN] = 0;
    tio.c_cc[VTIME] = 0;
    if (::tcsetattr(fd, TCSANOW, &tio) != 0) {::close(fd); continue;}

    serial_struct ser{};
    if (::ioctl(fd, TIOCGSERIAL, &ser) == 0) {
      ser.flags |= ASYNC_LOW_LATENCY;
      static_cast<void>(::ioctl(fd, TIOCSSERIAL, &ser));
    }
    ::tcflush(fd, TCIFLUSH);
    fd_ = fd;
    frame_pos_ = 0U;
    has_gyro_ = has_ori_ = seen_quat_ = false;
    gyro_lpf_.reset();
    RCLCPP_INFO(rclcpp::get_logger("WitImuSensor"), "Opened IMU serial %s @ %d bps", path.c_str(), baud_);
    return true;
  }
  return false;
}

void WitImuSensor::close_port() noexcept
{
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

void WitImuSensor::feed_byte(std::uint8_t byte) noexcept
{
  if (frame_pos_ == 0U) {
    if (byte == 0x55U) {
      frame_buf_[0] = 0x55U;
      frame_pos_ = 1U;
    }
    return;
  }
  frame_buf_[frame_pos_++] = byte;
  if (frame_pos_ < 11U) {return;}

  if (checksum_ok(frame_buf_.data())) {
    handle_frame(frame_buf_.data());
    frame_pos_ = 0U;
    return;
  }
  // Resync on earliest 0x55 inside the 11-byte fixed array (zero heap moves).
  for (std::size_t k = 1U; k < 11U; ++k) {
    if (frame_buf_[k] == 0x55U) {
      const std::size_t rem = 11U - k;
      std::copy_n(frame_buf_.begin() + static_cast<std::ptrdiff_t>(k), rem, frame_buf_.begin());
      frame_pos_ = rem;
      return;
    }
  }
  frame_pos_ = 0U;
}

void WitImuSensor::handle_frame(const std::uint8_t * f) noexcept
{
  const std::uint8_t pid = f[1];
  if (pid == 0x51U) {
    constexpr double s = 16.0 * kGravity / 32768.0;
    raw_acc_ = {le_i16(f + 2) * s, le_i16(f + 4) * s, le_i16(f + 6) * s};
  } else if (pid == 0x52U) {
    constexpr double s = 2000.0 * kDegToRad / 32768.0;
    raw_gyro_ = {le_i16(f + 2) * s, le_i16(f + 4) * s, le_i16(f + 6) * s};
    has_gyro_ = true;
  } else if (pid == 0x53U) {
    // Only emit on Euler packet when 0x59 quaternion packet is not active (fixes 1-frame lag).
    if (!seen_quat_) {
      constexpr double s = kPi / 32768.0;
      raw_ori_ = quat_from_rpy(le_i16(f + 2) * s, le_i16(f + 4) * s, le_i16(f + 6) * s);
      has_ori_ = true;
      emit_if_ready();
    }
  } else if (pid == 0x59U) {
    constexpr double s = 1.0 / 32768.0;
    raw_ori_ = norm_quat({le_i16(f + 4) * s, le_i16(f + 6) * s, le_i16(f + 8) * s, le_i16(f + 2) * s});
    seen_quat_ = true;
    has_ori_ = true;
    emit_if_ready();
  }
}

void WitImuSensor::emit_if_ready() noexcept
{
  if (!has_gyro_ || !has_ori_) {return;}
  const Vec3 acc_b = rot_vec(q_base_sensor_, raw_acc_);
  const Vec3 gyro_raw_b = rot_vec(q_base_sensor_, raw_gyro_);
  const Quat ori_b = norm_quat(mul_quat(raw_ori_, conj_quat(q_base_sensor_)));

  if (!bias_done_) {
    ++bias_total_count_;
    const double peak = std::max(
      {std::abs(gyro_raw_b[0]), std::abs(gyro_raw_b[1]), std::abs(gyro_raw_b[2])});
    if (peak < kStillThresholdRadS) {
      for (std::size_t i = 0U; i < 3U; ++i) {bias_sum_[i] += gyro_raw_b[i];}
      ++bias_still_count_;
    }
    if (bias_still_count_ >= bias_calib_samples_ || bias_total_count_ >= 2U * bias_calib_samples_) {
      if (bias_still_count_ >= std::min<std::size_t>(20U, bias_calib_samples_) && bias_still_count_ > 0U) {
        const double inv = 1.0 / static_cast<double>(bias_still_count_);
        for (std::size_t i = 0U; i < 3U; ++i) {gyro_bias_[i] = bias_sum_[i] * inv;}
        gyro_lpf_.reset();
      }
      bias_done_ = true;
    }
  }

  const Vec3 gyro_b = gyro_lpf_.apply({
    gyro_raw_b[0] - gyro_bias_[0],
    gyro_raw_b[1] - gyro_bias_[1],
    gyro_raw_b[2] - gyro_bias_[2]});

  sample_buf_.publish(ImuSample{ori_b, gyro_b, acc_b, now_ns()});
  has_gyro_ = has_ori_ = false;
}

void WitImuSensor::run_serial() noexcept
{
  std::array<std::uint8_t, 256> raw{};
  while (!stopping_.load(std::memory_order_acquire)) {
    if (fd_ < 0 && !open_port()) {
      std::this_thread::sleep_for(std::chrono::milliseconds{500});
      continue;
    }
    pollfd pfd{fd_, POLLIN, 0};
    const int ret = ::poll(&pfd, 1U, 100);
    if (ret < 0) {
      if (errno != EINTR) {close_port();}
      continue;
    }
    if (ret == 0) {continue;}
    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
      close_port();
      continue;
    }
    const ssize_t n = ::read(fd_, raw.data(), raw.size());
    if (n > 0) {
      for (ssize_t i = 0; i < n; ++i) {feed_byte(raw[static_cast<std::size_t>(i)]);}
    } else if (n == 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
      close_port();
    }
  }
}

hardware_interface::return_type WitImuSensor::read(
  const rclcpp::Time &, const rclcpp::Duration &)
{
  const auto & s = sample_buf_.latest();
  if (s.stamp_ns <= 0) {
    state_imu_[10] = 1.0e9;
    return hardware_interface::return_type::OK;
  }
  state_imu_[0] = s.ori_xyzw[0];
  state_imu_[1] = s.ori_xyzw[1];
  state_imu_[2] = s.ori_xyzw[2];
  state_imu_[3] = s.ori_xyzw[3];
  state_imu_[4] = s.gyro[0];
  state_imu_[5] = s.gyro[1];
  state_imu_[6] = s.gyro[2];
  state_imu_[7] = s.acc[0];
  state_imu_[8] = s.acc[1];
  state_imu_[9] = s.acc[2];
  state_imu_[10] = std::max(0.0, static_cast<double>(now_ns() - s.stamp_ns) * 1.0e-9);
  return hardware_interface::return_type::OK;
}

}  // namespace dog_real_control

PLUGINLIB_EXPORT_CLASS(dog_real_control::WitImuSensor, hardware_interface::SensorInterface)
