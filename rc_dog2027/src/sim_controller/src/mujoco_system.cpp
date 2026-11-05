#include "sim_controller/mujoco_system.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string_view>

#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/logging.hpp>

#include "sim_controller/mujoco_runtime.hpp"

namespace sim_controller
{
namespace
{

constexpr std::array<const char *, 4> kCommandInterfaces{"position", "effort", "kp", "kd"};
constexpr std::array<const char *, 3> kStateInterfaces{"position", "velocity", "effort"};

template<std::size_t Size>
bool interfaces_match(
  const std::vector<hardware_interface::InterfaceInfo> & actual,
  const std::array<const char *, Size> & expected)
{
  if (actual.size() != Size) {
    return false;
  }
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

int joint_index(std::string_view name)
{
  for (std::size_t index = 0; index < kJointCount; ++index) {
    if (name == kJointNames[index]) {
      return static_cast<int>(index);
    }
  }
  return -1;
}

}  // namespace

MujocoSystem::MujocoSystem() = default;

MujocoSystem::MujocoSystem(std::shared_ptr<MujocoRuntime> runtime)
: runtime_(std::move(runtime)), owns_runtime_(false)
{
}

MujocoSystem::~MujocoSystem()
{
  stop_output();
}

hardware_interface::CallbackReturn MujocoSystem::on_init(
  const hardware_interface::HardwareInfo & info)
{
  if (hardware_interface::SystemInterface::on_init(info) !=
    hardware_interface::CallbackReturn::SUCCESS)
  {
    return hardware_interface::CallbackReturn::ERROR;
  }
  try {
    if (info_.joints.size() != kJointCount) {
      throw std::invalid_argument("MujocoSystem requires all 12 named joints");
    }
    std::vector<hardware_interface::ComponentInfo> ordered_joints;
    ordered_joints.reserve(kJointCount);
    for (const char * name : kJointNames) {
      const auto joint = std::find_if(
        info_.joints.begin(), info_.joints.end(), [name](const auto & item) {
          return item.name == name;
        });
      if (joint == info_.joints.end() ||
        !interfaces_match(joint->command_interfaces, kCommandInterfaces) ||
        !interfaces_match(joint->state_interfaces, kStateInterfaces))
      {
        throw std::invalid_argument("Missing joint or incomplete interfaces: " + std::string{name});
      }
      ordered_joints.push_back(*joint);
    }
    // URDF 中关节排列可以改变；SDK 编号始终依据同一张关节名称表。
    info_.joints = std::move(ordered_joints);

    if (owns_runtime_) {
      RuntimeOptions options;
      const auto timestep = info_.hardware_parameters.find("timestep");
      if (timestep != info_.hardware_parameters.end()) {
        options.timestep = std::stod(timestep->second);
      }
      const auto fixed_base = info_.hardware_parameters.find("fixed_base");
      if (fixed_base != info_.hardware_parameters.end()) {
        options.fixed_base = fixed_base->second == "true" || fixed_base->second == "1";
      }
      runtime_ = std::make_shared<MujocoRuntime>(info_.hardware_parameters.at("scene"), options);
    }
    if (!runtime_) {
      throw std::invalid_argument("Injected MuJoCo runtime is null");
    }
    std::lock_guard<std::recursive_mutex> lock(runtime_->mutex());
    read_unlocked();
    command_positions_ = state_positions_;
    zero_output_unlocked();
    return hardware_interface::CallbackReturn::SUCCESS;
  } catch (const std::exception & error) {
    RCLCPP_ERROR(rclcpp::get_logger("MujocoSystem"), "Initialization failed: %s", error.what());
    return hardware_interface::CallbackReturn::ERROR;
  }
}

std::vector<hardware_interface::StateInterface> MujocoSystem::export_state_interfaces()
{
  std::vector<hardware_interface::StateInterface> interfaces;
  interfaces.reserve(kJointCount * kStateInterfaces.size());
  for (std::size_t index = 0; index < kJointCount; ++index) {
    interfaces.emplace_back(kJointNames[index], "position", &state_positions_[index]);
    interfaces.emplace_back(kJointNames[index], "velocity", &state_velocities_[index]);
    interfaces.emplace_back(kJointNames[index], "effort", &state_efforts_[index]);
  }
  return interfaces;
}

std::vector<hardware_interface::CommandInterface> MujocoSystem::export_command_interfaces()
{
  std::vector<hardware_interface::CommandInterface> interfaces;
  interfaces.reserve(kJointCount * kCommandInterfaces.size());
  for (std::size_t index = 0; index < kJointCount; ++index) {
    interfaces.emplace_back(kJointNames[index], "position", &command_positions_[index]);
    interfaces.emplace_back(kJointNames[index], "effort", &command_efforts_[index]);
    interfaces.emplace_back(kJointNames[index], "kp", &command_kp_[index]);
    interfaces.emplace_back(kJointNames[index], "kd", &command_kd_[index]);
  }
  return interfaces;
}

void MujocoSystem::read_unlocked()
{
  auto & sdk = runtime_->sdk();
  for (std::size_t index = 0; index < kJointCount; ++index) {
    const auto state = sdk.read_command(static_cast<int>(index));
    const double direction = kMotorDirections[index];
    const double reduction = kReductions[index];
    // SDK reset 只改变模组软件零位；加回 raw 零偏以保持 ROS 的绝对 URDF 角度。
    state_positions_[index] = direction * state.position / reduction + sdk.zero_offsets_[index];
    // 模组速度去除安装方向和外置减速比，恢复为 URDF 关节角速度。
    state_velocities_[index] = direction * state.velocity / reduction;
    state_efforts_[index] = direction * reduction * state.torque;
  }
}

void MujocoSystem::zero_output_unlocked()
{
  command_kp_.fill(0.0);
  command_kd_.fill(0.0);
  command_efforts_.fill(0.0);
  for (std::size_t index = 0; index < kJointCount; ++index) {
    runtime_->sdk().write_command(0.0, 0.0, 0.0, 0.0, static_cast<int>(index));
  }
}

hardware_interface::CallbackReturn MujocoSystem::on_activate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  try {
    {
      std::lock_guard<std::recursive_mutex> lock(runtime_->mutex());
      read_unlocked();
      command_positions_ = state_positions_;
      zero_output_unlocked();
      active_.store(true);
    }
    thread_failed_.store(false);
    if (owns_runtime_) {
      start_owned_thread();
    }
    return hardware_interface::CallbackReturn::SUCCESS;
  } catch (const std::exception & error) {
    active_.store(false);
    RCLCPP_ERROR(rclcpp::get_logger("MujocoSystem"), "Activation failed: %s", error.what());
    return hardware_interface::CallbackReturn::ERROR;
  }
}

void MujocoSystem::start_owned_thread()
{
  thread_stop_.store(false);
  physics_thread_ = std::thread([this]() {
      try {
        const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::duration<double>(runtime_->model()->opt.timestep));
        auto next = std::chrono::steady_clock::now();
        while (!thread_stop_.load() && runtime_->running()) {
          if (runtime_->paused()) {
            runtime_->process_control();
          } else {
            runtime_->step();
          }
          next += period;
          std::this_thread::sleep_until(next);
        }
      } catch (const std::exception & error) {
        thread_failed_.store(true);
        active_.store(false);
        RCLCPP_ERROR(rclcpp::get_logger("MujocoSystem"), "Physics thread failed: %s", error.what());
      }
    });
}

void MujocoSystem::stop_owned_thread()
{
  thread_stop_.store(true);
  if (physics_thread_.joinable()) {
    physics_thread_.join();
  }
}

hardware_interface::CallbackReturn MujocoSystem::stop_output()
{
  active_.store(false);
  stop_owned_thread();
  if (!runtime_) {
    return hardware_interface::CallbackReturn::SUCCESS;
  }
  try {
    std::lock_guard<std::recursive_mutex> lock(runtime_->mutex());
    zero_output_unlocked();
    return hardware_interface::CallbackReturn::SUCCESS;
  } catch (const std::exception & error) {
    RCLCPP_ERROR(rclcpp::get_logger("MujocoSystem"), "Stopping output failed: %s", error.what());
    return hardware_interface::CallbackReturn::ERROR;
  }
}

hardware_interface::CallbackReturn MujocoSystem::on_deactivate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  return stop_output();
}

hardware_interface::CallbackReturn MujocoSystem::on_shutdown(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  return stop_output();
}

hardware_interface::CallbackReturn MujocoSystem::on_error(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  return stop_output();
}

bool MujocoSystem::complete_interface_groups(const std::vector<std::string> & interfaces) const
{
  std::array<unsigned, kJointCount> masks{};
  for (const auto & resource : interfaces) {
    const std::string_view key{resource};
    const auto slash = key.find('/');
    const int joint = joint_index(key.substr(0, slash));
    if (joint < 0) {
      continue;  // ros2_control 会把其他硬件资源也传过来，不能拒绝它们。
    }
    if (slash == std::string_view::npos) {
      return false;
    }
    unsigned bit = 0;
    for (std::size_t index = 0; index < kCommandInterfaces.size(); ++index) {
      if (key.substr(slash + 1) == kCommandInterfaces[index]) {
        bit = 1u << index;
        break;
      }
    }
    if (bit == 0 || (masks[joint] & bit) != 0) {
      return false;
    }
    masks[joint] |= bit;
  }
  return std::all_of(masks.begin(), masks.end(), [](unsigned mask) {
      return mask == 0 || mask == 0xFu;
    });
}

hardware_interface::return_type MujocoSystem::prepare_command_mode_switch(
  const std::vector<std::string> & start_interfaces,
  const std::vector<std::string> & stop_interfaces)
{
  return complete_interface_groups(start_interfaces) && complete_interface_groups(stop_interfaces) ?
         hardware_interface::return_type::OK : hardware_interface::return_type::ERROR;
}

hardware_interface::return_type MujocoSystem::perform_command_mode_switch(
  const std::vector<std::string> & start_interfaces,
  const std::vector<std::string> & stop_interfaces)
{
  if (prepare_command_mode_switch(start_interfaces, stop_interfaces) !=
    hardware_interface::return_type::OK)
  {
    return hardware_interface::return_type::ERROR;
  }
  try {
    std::lock_guard<std::recursive_mutex> lock(runtime_->mutex());
    std::array<bool, kJointCount> stopped{};
    for (const auto & resource : stop_interfaces) {
      const std::string_view key{resource};
      const int joint = joint_index(key.substr(0, key.find('/')));
      if (joint >= 0) {
        stopped[joint] = true;
      }
    }
    for (std::size_t index = 0; index < kJointCount; ++index) {
      if (stopped[index]) {
        command_kp_[index] = 0.0;
        command_kd_[index] = 0.0;
        command_efforts_[index] = 0.0;
        runtime_->sdk().write_command(0.0, 0.0, 0.0, 0.0, static_cast<int>(index));
      }
    }
    return hardware_interface::return_type::OK;
  } catch (const std::exception & error) {
    RCLCPP_ERROR(rclcpp::get_logger("MujocoSystem"), "Mode switch failed: %s", error.what());
    return hardware_interface::return_type::ERROR;
  }
}

hardware_interface::return_type MujocoSystem::read(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & /*period*/)
{
  try {
    if (thread_failed_.load()) {
      return hardware_interface::return_type::ERROR;
    }
    std::lock_guard<std::recursive_mutex> lock(runtime_->mutex());
    read_unlocked();
    return hardware_interface::return_type::OK;
  } catch (const std::exception & error) {
    RCLCPP_ERROR(rclcpp::get_logger("MujocoSystem"), "Read failed: %s", error.what());
    return hardware_interface::return_type::ERROR;
  }
}

hardware_interface::return_type MujocoSystem::write(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & /*period*/)
{
  try {
    if (thread_failed_.load()) {
      return hardware_interface::return_type::ERROR;
    }
    std::lock_guard<std::recursive_mutex> lock(runtime_->mutex());
    if (!active_.load()) {
      zero_output_unlocked();
      return hardware_interface::return_type::OK;
    }
    auto & sdk = runtime_->sdk();
    // 持有整帧锁直到十二条命令均已换算，物理循环不会使用更新一半的帧。
    for (std::size_t index = 0; index < kJointCount; ++index) {
      const double direction = kMotorDirections[index];
      const double reduction = kReductions[index];
      sdk.write_command(
        command_kp_[index] / (reduction * reduction),
        command_kd_[index] / (reduction * reduction),
        direction * reduction * (command_positions_[index] - sdk.zero_offsets_[index]),
        direction * command_efforts_[index] / reduction,
        static_cast<int>(index));
    }
    return hardware_interface::return_type::OK;
  } catch (const std::exception & error) {
    RCLCPP_ERROR(rclcpp::get_logger("MujocoSystem"), "Write failed: %s", error.what());
    return hardware_interface::return_type::ERROR;
  }
}

}  // namespace sim_controller

PLUGINLIB_EXPORT_CLASS(sim_controller::MujocoSystem, hardware_interface::SystemInterface)
