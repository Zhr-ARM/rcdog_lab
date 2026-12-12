#include "dog_real_control/j60_system.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/logging.hpp>

namespace dog_real_control
{
namespace
{
constexpr auto kSetZeroSettleDelay = std::chrono::milliseconds{200};
constexpr auto kInitialFeedbackTimeout = std::chrono::milliseconds{500};
constexpr auto kDampingStartTimeout = std::chrono::milliseconds{100};

template<std::size_t N>
bool interfaces_match(
  const std::vector<hardware_interface::InterfaceInfo> & actual,
  const std::array<const char *, N> & expected)
{
  if (actual.size() != N) {return false;}
  for (const char * name : expected) {
    if (std::count_if(actual.begin(), actual.end(), [name](const auto & item) {
        return item.name == name;
      }) != 1)
    {
      return false;
    }
  }
  return true;
}

bool parse_bool(
  const std::unordered_map<std::string, std::string> & params,
  const std::string & key, bool fallback)
{
  const auto it = params.find(key);
  return it == params.end() ? fallback : (it->second == "true" || it->second == "1");
}

double parse_double(
  const std::unordered_map<std::string, std::string> & params,
  const std::string & key, double fallback)
{
  const auto it = params.find(key);
  return it == params.end() ? fallback : std::stod(it->second);
}
}  // namespace

J60System::~J60System()
{
  stop_motors();
  close_buses();
}

hardware_interface::CallbackReturn J60System::on_init(
  const hardware_interface::HardwareInfo & info)
{
  if (hardware_interface::SystemInterface::on_init(info) !=
    hardware_interface::CallbackReturn::SUCCESS)
  {
    return hardware_interface::CallbackReturn::ERROR;
  }
  try {
    if (info_.joints.size() != dog_hw::kJointCount) {
      throw std::invalid_argument("J60System requires 12 joints");
    }
    for (std::size_t i = 0U; i < dog_hw::kJointCount; ++i) {
      const char * name = dog_hw::kJointNames[i];
      const auto it = std::find_if(info_.joints.begin(), info_.joints.end(),
        [name](const auto & j) {return j.name == name;});
      if (it == info_.joints.end() ||
        !interfaces_match(it->command_interfaces, dog_hw::kCommandInterfaces) ||
        !interfaces_match(it->state_interfaces, dog_hw::kStateInterfaces))
      {
        throw std::invalid_argument(std::string("Missing/mismatched joint interfaces: ") + name);
      }
      const auto b = i / dog_hw::kMotorsPerBus;
      if (!it->parameters.count("can_interface") || !it->parameters.count("motor_direction")) {
        throw std::invalid_argument(std::string("Missing CAN interface or direction on ") + name);
      }
      const auto & bus = it->parameters.at("can_interface");
      if (i % dog_hw::kMotorsPerBus == 0U) {
        const auto end = can_interfaces_.begin() + b;
        if (bus.empty() || std::find(can_interfaces_.begin(), end, bus) != end) {
          throw std::invalid_argument("Missing or duplicate CAN interface: " + bus);
        }
        can_interfaces_[b] = bus;
      } else if (bus != can_interfaces_[b]) {
        throw std::invalid_argument(std::string("Inconsistent CAN interface on ") + name);
      }
      const double dir = std::stod(it->parameters.at("motor_direction"));
      const double red = parse_double(it->parameters, "external_reduction", 1.0);
      const double off = parse_double(it->parameters, "position_offset", 0.0);
      if ((dir != 1.0 && dir != -1.0) || !std::isfinite(red) || red <= 0.0 || !std::isfinite(off)) {
        throw std::invalid_argument(std::string("Invalid transmission params on ") + name);
      }
      transmissions_[i] = {dir, red, off};
    }

    RCLCPP_INFO(rclcpp::get_logger("J60System"),
      "Leg mapping FL=%s FR=%s RL=%s RR=%s",
      can_interfaces_[0].c_str(), can_interfaces_[1].c_str(),
      can_interfaces_[2].c_str(), can_interfaces_[3].c_str());

    armed_ = parse_bool(info_.hardware_parameters, "arm", true);
    set_zero_on_start_ = parse_bool(info_.hardware_parameters, "set_zero_on_start", true);
    can_rate_hz_ = std::clamp(parse_double(info_.hardware_parameters, "can_rate_hz", 500.0), 50.0, 1000.0);
    can_timeout_raw_ = static_cast<std::uint8_t>(
      parse_double(info_.hardware_parameters, "can_timeout_raw", 0.0));
    shutdown_damping_s_ = std::max(
      0.0, parse_double(info_.hardware_parameters, "shutdown_damping_s", 3.0));
    shutdown_damping_kd_ = std::clamp(
      parse_double(info_.hardware_parameters, "shutdown_damping_kd", 1.8), 0.0, dog_hw::kJ60KdMax);
    feedback_timeout_s_ = std::max(
      0.05, parse_double(info_.hardware_parameters, "feedback_timeout_s", 0.2));

    RCLCPP_INFO(rclcpp::get_logger("J60System"),
      "Initialized: arm=%s, zero_on_start=%s, can_rate=%.0fHz, shutdown_damping=%.1fs (Kd=%.1f)",
      armed_ ? "true" : "false", set_zero_on_start_ ? "true" : "false",
      can_rate_hz_, shutdown_damping_s_, shutdown_damping_kd_);
    return hardware_interface::CallbackReturn::SUCCESS;
  } catch (const std::exception & error) {
    RCLCPP_ERROR(rclcpp::get_logger("J60System"), "on_init failed: %s", error.what());
    return hardware_interface::CallbackReturn::ERROR;
  }
}

std::vector<hardware_interface::StateInterface> J60System::export_state_interfaces()
{
  std::vector<hardware_interface::StateInterface> out;
  out.reserve(dog_hw::kJointCount * 3U);
  for (std::size_t i = 0U; i < dog_hw::kJointCount; ++i) {
    out.emplace_back(dog_hw::kJointNames[i], "position", &state_positions_[i]);
    out.emplace_back(dog_hw::kJointNames[i], "velocity", &state_velocities_[i]);
    out.emplace_back(dog_hw::kJointNames[i], "effort", &state_efforts_[i]);
  }
  return out;
}

std::vector<hardware_interface::CommandInterface> J60System::export_command_interfaces()
{
  std::vector<hardware_interface::CommandInterface> out;
  out.reserve(dog_hw::kJointCount * 4U);
  for (std::size_t i = 0U; i < dog_hw::kJointCount; ++i) {
    out.emplace_back(dog_hw::kJointNames[i], "position", &command_positions_[i]);
    out.emplace_back(dog_hw::kJointNames[i], "effort", &command_efforts_[i]);
    out.emplace_back(dog_hw::kJointNames[i], "kp", &command_kp_[i]);
    out.emplace_back(dog_hw::kJointNames[i], "kd", &command_kd_[i]);
  }
  return out;
}

hardware_interface::CallbackReturn J60System::on_configure(const rclcpp_lifecycle::State &)
{
  stop_motors();
  close_buses();

  std::string err;
  for (std::size_t b = 0U; b < dog_hw::kBusCount; ++b) {
    buses_[b] = std::make_unique<J60CanBus>();
    if (!buses_[b]->open(can_interfaces_[b], err)) {
      RCLCPP_ERROR(rclcpp::get_logger("J60System"), "CAN open failed: %s", err.c_str());
      close_buses();
      return hardware_interface::CallbackReturn::ERROR;
    }
  }
  if (!armed_) {
    RCLCPP_WARN(rclcpp::get_logger("J60System"), "arm=false: CAN opened in dry-run mode");
    return hardware_interface::CallbackReturn::SUCCESS;
  }

  for (std::size_t j = 0U; j < dog_hw::kJointCount; ++j) {
    auto & bus = *buses_[j / dog_hw::kMotorsPerBus];
    const auto id = static_cast<std::uint8_t>(j % dog_hw::kMotorsPerBus);
    if (!bus.disable(id, err) || !bus.error_reset(id, err) ||
      !bus.set_can_timeout(id, can_timeout_raw_, err))
    {
      RCLCPP_ERROR(rclcpp::get_logger("J60System"), "Setup failed (%s): %s", dog_hw::kJointNames[j], err.c_str());
      close_buses();
      return hardware_interface::CallbackReturn::ERROR;
    }
    if (set_zero_on_start_ && !zero_done_) {
      if (!bus.set_zero_position(id, err)) {
        RCLCPP_ERROR(rclcpp::get_logger("J60System"), "Set-zero failed (%s): %s", dog_hw::kJointNames[j], err.c_str());
        close_buses();
        return hardware_interface::CallbackReturn::ERROR;
      }
      std::this_thread::sleep_for(kSetZeroSettleDelay);
    }
    if (!bus.send_control_once(id, {}, err)) {
      RCLCPP_ERROR(rclcpp::get_logger("J60System"), "Zero frame failed (%s): %s", dog_hw::kJointNames[j], err.c_str());
      close_buses();
      return hardware_interface::CallbackReturn::ERROR;
    }
    bus.drain_replies(std::chrono::milliseconds{20});
  }
  zero_done_ = true;
  RCLCPP_INFO(rclcpp::get_logger("J60System"), "All 12 J60 motors disabled, reset, and zeroed");
  return hardware_interface::CallbackReturn::SUCCESS;
}

bool J60System::refresh_enabled_motors()
{
  std::string err;
  for (std::size_t j = 0U; j < dog_hw::kJointCount; ++j) {
    if (!enabled_[j]) {continue;}
    if (!buses_[j / dog_hw::kMotorsPerBus]->send_control_once(
        static_cast<std::uint8_t>(j % dog_hw::kMotorsPerBus), {}, err))
    {
      return false;
    }
  }
  for (auto & bus : buses_) {bus->drain_replies(std::chrono::milliseconds{2});}
  return true;
}

hardware_interface::CallbackReturn J60System::on_activate(const rclcpp_lifecycle::State &)
{
  state_positions_.fill(0.0);
  state_velocities_.fill(0.0);
  state_efforts_.fill(0.0);
  command_positions_.fill(0.0);
  command_efforts_.fill(0.0);
  command_kp_.fill(0.0);
  command_kd_.fill(0.0);
  enabled_.fill(false);
  fault_damping_.store(false);

  if (!armed_) {
    active_.store(true);
    return hardware_interface::CallbackReturn::SUCCESS;
  }

  std::string err;
  for (std::size_t j = 0U; j < dog_hw::kJointCount; ++j) {
    const auto b = j / dog_hw::kMotorsPerBus;
    const auto id = static_cast<std::uint8_t>(j % dog_hw::kMotorsPerBus);
    if (!buses_[b]->enable(id, err)) {
      RCLCPP_ERROR(rclcpp::get_logger("J60System"), "Enable failed (%s): %s", dog_hw::kJointNames[j], err.c_str());
      enabled_[j] = true;
      stop_motors();
      close_buses();
      return hardware_interface::CallbackReturn::ERROR;
    }
    enabled_[j] = true;
    if (!refresh_enabled_motors()) {
      stop_motors();
      close_buses();
      return hardware_interface::CallbackReturn::ERROR;
    }
  }

  for (std::size_t b = 0U; b < dog_hw::kBusCount; ++b) {
    if (!buses_[b]->start_cyclic(can_rate_hz_, err) ||
      !buses_[b]->wait_initial_feedback(kInitialFeedbackTimeout))
    {
      RCLCPP_ERROR(rclcpp::get_logger("J60System"), "Bus %s cyclic startup/feedback failed",
        can_interfaces_[b].c_str());
      stop_motors();
      close_buses();
      return hardware_interface::CallbackReturn::ERROR;
    }
  }

  for (std::size_t b = 0U; b < dog_hw::kBusCount; ++b) {
    const auto & fb = buses_[b]->latest_feedback();
    for (std::size_t m = 0U; m < dog_hw::kMotorsPerBus; ++m) {
      const std::size_t j = b * dog_hw::kMotorsPerBus + m;
      transmissions_[j].motor_to_joint(
        fb.states[m], state_positions_[j], state_velocities_[j], state_efforts_[j]);
      if (!std::isfinite(state_positions_[j]) || !std::isfinite(state_velocities_[j]) ||
        !std::isfinite(state_efforts_[j]))
      {
        stop_motors();
        close_buses();
        return hardware_interface::CallbackReturn::ERROR;
      }
    }
  }
  command_positions_ = state_positions_;
  active_.store(true);
  RCLCPP_INFO(rclcpp::get_logger("J60System"),
    "All 12 J60 motors active at %.0f Hz lock-free CAN cycle", can_rate_hz_);
  return hardware_interface::CallbackReturn::SUCCESS;
}

void J60System::lock_fault_damping(const char * reason) noexcept
{
  if (fault_damping_.exchange(true)) {return;}
  RCLCPP_ERROR(rclcpp::get_logger("J60System"),
    "CAN feedback timeout (%s): locking hardware pure damping Kd_motor=%.1f",
    reason, shutdown_damping_kd_);
  for (auto & bus : buses_) {
    if (bus) {bus->request_damping(0x7U, shutdown_damping_kd_);}
  }
}

hardware_interface::return_type J60System::read(
  const rclcpp::Time &, const rclcpp::Duration &)
{
  if (!active_.load() || !armed_) {return hardware_interface::return_type::OK;}
  const auto now = J60CanBus::now_ns();
  for (std::size_t b = 0U; b < dog_hw::kBusCount; ++b) {
    const auto & fb = buses_[b]->latest_feedback();
    for (std::size_t m = 0U; m < dog_hw::kMotorsPerBus; ++m) {
      if ((fb.received_mask & (1U << m)) == 0U) {continue;}
      const std::size_t j = b * dog_hw::kMotorsPerBus + m;
      transmissions_[j].motor_to_joint(
        fb.states[m], state_positions_[j], state_velocities_[j], state_efforts_[j]);
      const double age_s = static_cast<double>(now - fb.received_ns[m]) * 1.0e-9;
      if (age_s > feedback_timeout_s_) {
        lock_fault_damping(dog_hw::kJointNames[j]);
      }
    }
  }
  return hardware_interface::return_type::OK;
}

hardware_interface::return_type J60System::write(
  const rclcpp::Time &, const rclcpp::Duration &)
{
  if (!active_.load() || !armed_ || fault_damping_.load()) {
    return hardware_interface::return_type::OK;
  }
  for (std::size_t b = 0U; b < dog_hw::kBusCount; ++b) {
    J60CanBus::BusCommands cmds{};
    for (std::size_t m = 0U; m < dog_hw::kMotorsPerBus; ++m) {
      const std::size_t j = b * dog_hw::kMotorsPerBus + m;
      cmds[m] = transmissions_[j].joint_to_motor(
        command_positions_[j], command_efforts_[j], command_kp_[j], command_kd_[j]);
    }
    buses_[b]->submit_commands(cmds);
  }
  return hardware_interface::return_type::OK;
}

bool J60System::stop_motors() noexcept
{
  const std::lock_guard<std::mutex> lock(stop_mutex_);
  const bool was_active = active_.exchange(false);
  if (was_active && armed_ && shutdown_damping_s_ > 0.0) {
    bool any = false;
    for (std::size_t b = 0U; b < dog_hw::kBusCount; ++b) {
      unsigned mask = 0U;
      for (std::size_t m = 0U; m < dog_hw::kMotorsPerBus; ++m) {
        if (enabled_[b * dog_hw::kMotorsPerBus + m]) {mask |= (1U << m);}
      }
      if (mask != 0U && buses_[b]) {
        buses_[b]->request_damping(mask, shutdown_damping_kd_);
        any = true;
      }
    }
    if (any) {
      for (auto & bus : buses_) {
        if (bus) {static_cast<void>(bus->wait_damping_sent(kDampingStartTimeout));}
      }
      std::this_thread::sleep_for(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::duration<double>(shutdown_damping_s_)));
    }
  }
  for (auto & bus : buses_) {
    if (bus) {bus->stop_cyclic();}
  }
  bool ok = true;
  std::string err;
  for (std::size_t j = 0U; j < dog_hw::kJointCount; ++j) {
    if (!enabled_[j]) {continue;}
    auto & bus = buses_[j / dog_hw::kMotorsPerBus];
    const auto id = static_cast<std::uint8_t>(j % dog_hw::kMotorsPerBus);
    if (bus) {
      static_cast<void>(bus->send_control_once(id, {}, err));
      if (bus->disable(id, err)) {
        enabled_[j] = false;
        continue;
      }
    }
    ok = false;
  }
  return ok;
}

void J60System::close_buses() noexcept
{
  for (auto & bus : buses_) {
    if (bus) {bus->close();}
    bus.reset();
  }
}

hardware_interface::CallbackReturn J60System::on_deactivate(const rclcpp_lifecycle::State &)
{
  return stop_motors() ? hardware_interface::CallbackReturn::SUCCESS :
         hardware_interface::CallbackReturn::ERROR;
}
hardware_interface::CallbackReturn J60System::on_cleanup(const rclcpp_lifecycle::State &)
{
  stop_motors();
  close_buses();
  return hardware_interface::CallbackReturn::SUCCESS;
}
hardware_interface::CallbackReturn J60System::on_shutdown(const rclcpp_lifecycle::State & s)
{
  return on_cleanup(s);
}
hardware_interface::CallbackReturn J60System::on_error(const rclcpp_lifecycle::State & s)
{
  return on_cleanup(s);
}

}  // namespace dog_real_control

PLUGINLIB_EXPORT_CLASS(dog_real_control::J60System, hardware_interface::SystemInterface)
