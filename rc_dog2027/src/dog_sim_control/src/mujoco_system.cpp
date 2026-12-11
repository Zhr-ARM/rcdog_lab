#include "dog_sim_control/mujoco_system.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/logging.hpp>

#include "dog_sim_control/mujoco_runtime.hpp"
#include "dog_sim_control/sim_sdk.hpp"

namespace dog_sim_control
{
namespace
{

template<std::size_t N>
bool interfaces_match(
  const std::vector<hardware_interface::InterfaceInfo> & actual,
  const std::array<const char *, N> & expected)
{
  if (actual.size() != N) {return false;}
  for (const char * name : expected) {
    const auto count = std::count_if(actual.begin(), actual.end(), [name](const auto & item) {
        return item.name == name;
      });
    if (count != 1) {return false;}
  }
  return true;
}

int find_sensor_adr(const mjModel * model, const char * name, int dim, int type)
{
  const int id = mj_name2id(model, mjOBJ_SENSOR, name);
  if (id < 0 || model->sensor_dim[id] != dim || model->sensor_type[id] != type) {
    throw std::runtime_error(std::string("Missing or incompatible MuJoCo sensor: ") + name);
  }
  return model->sensor_adr[id];
}

}  // namespace

MujocoSystem::MujocoSystem(std::shared_ptr<MujocoRuntime> runtime)
: runtime_(std::move(runtime)) {}

MujocoSystem::~MujocoSystem()
{
  active_.store(false);
  if (runtime_) {
    const std::lock_guard<std::recursive_mutex> lock(runtime_->mutex());
    zero_output_unlocked();
  }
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
    if (!runtime_) {
      throw std::invalid_argument("MujocoSystem requires an injected MujocoRuntime instance");
    }
    if (info_.joints.size() != dog_hw::kJointCount) {
      throw std::invalid_argument("MujocoSystem requires all 12 joints");
    }
    for (std::size_t i = 0U; i < dog_hw::kJointCount; ++i) {
      const char * name = dog_hw::kJointNames[i];
      const auto it = std::find_if(info_.joints.begin(), info_.joints.end(),
        [name](const auto & j) {return j.name == name;});
      if (it == info_.joints.end() ||
        !interfaces_match(it->command_interfaces, dog_hw::kCommandInterfaces) ||
        !interfaces_match(it->state_interfaces, dog_hw::kStateInterfaces))
      {
        throw std::invalid_argument(std::string("Invalid joint interfaces: ") + name);
      }
      transmissions_[i] = {kSimDirections[i], kSimReductions[i], 0.0};
    }

    const auto sit = std::find_if(info_.sensors.begin(), info_.sensors.end(),
      [](const auto & s) {return s.name == dog_hw::kImuSensorName;});
    if (sit == info_.sensors.end() ||
      !interfaces_match(sit->state_interfaces, dog_hw::kImuInterfaces))
    {
      throw std::invalid_argument("Missing imu_sensor or mismatched 11 IMU state interfaces");
    }

    const auto * model = runtime_->model();
    imu_ori_adr_ = find_sensor_adr(model, "imu_orientation", 4, mjSENS_FRAMEQUAT);
    imu_gyro_adr_ = find_sensor_adr(model, "imu_gyro", 3, mjSENS_GYRO);
    imu_acc_adr_ = find_sensor_adr(model, "imu_accelerometer", 3, mjSENS_ACCELEROMETER);

    const std::lock_guard<std::recursive_mutex> lock(runtime_->mutex());
    read_unlocked();
    command_positions_ = state_positions_;
    zero_output_unlocked();
    return hardware_interface::CallbackReturn::SUCCESS;
  } catch (const std::exception & error) {
    RCLCPP_ERROR(rclcpp::get_logger("MujocoSystem"), "on_init failed: %s", error.what());
    return hardware_interface::CallbackReturn::ERROR;
  }
}

std::vector<hardware_interface::StateInterface> MujocoSystem::export_state_interfaces()
{
  std::vector<hardware_interface::StateInterface> out;
  out.reserve(dog_hw::kJointCount * 3U + dog_hw::kImuStateCount);
  for (std::size_t i = 0U; i < dog_hw::kJointCount; ++i) {
    out.emplace_back(dog_hw::kJointNames[i], "position", &state_positions_[i]);
    out.emplace_back(dog_hw::kJointNames[i], "velocity", &state_velocities_[i]);
    out.emplace_back(dog_hw::kJointNames[i], "effort", &state_efforts_[i]);
  }
  for (std::size_t k = 0U; k < dog_hw::kImuStateCount; ++k) {
    out.emplace_back(dog_hw::kImuSensorName, dog_hw::kImuInterfaces[k], &state_imu_[k]);
  }
  return out;
}

std::vector<hardware_interface::CommandInterface> MujocoSystem::export_command_interfaces()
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

void MujocoSystem::read_unlocked()
{
  std::array<dog_hw::MotorState, dog_hw::kJointCount> mstates{};
  std::array<double, dog_hw::kJointCount> zero_offsets{};
  runtime_->sdk().read_all(mstates, zero_offsets);
  for (std::size_t i = 0U; i < dog_hw::kJointCount; ++i) {
    transmissions_[i].offset = zero_offsets[i];
    transmissions_[i].motor_to_joint(
      mstates[i], state_positions_[i], state_velocities_[i], state_efforts_[i]);
  }

  const auto * sdata = runtime_->data()->sensordata;
  // MuJoCo mjSENS_FRAMEQUAT is [w, x, y, z]; export as [x, y, z, w].
  state_imu_[0] = sdata[imu_ori_adr_ + 1];
  state_imu_[1] = sdata[imu_ori_adr_ + 2];
  state_imu_[2] = sdata[imu_ori_adr_ + 3];
  state_imu_[3] = sdata[imu_ori_adr_ + 0];
  state_imu_[4] = sdata[imu_gyro_adr_ + 0];
  state_imu_[5] = sdata[imu_gyro_adr_ + 1];
  state_imu_[6] = sdata[imu_gyro_adr_ + 2];
  state_imu_[7] = sdata[imu_acc_adr_ + 0];
  state_imu_[8] = sdata[imu_acc_adr_ + 1];
  state_imu_[9] = sdata[imu_acc_adr_ + 2];
  state_imu_[10] = 0.0;  // age_s: simulated IMU is always synchronous and fresh
}

void MujocoSystem::zero_output_unlocked()
{
  command_kp_.fill(0.0);
  command_kd_.fill(0.0);
  command_efforts_.fill(0.0);
  runtime_->sdk().zero_all();
}

hardware_interface::CallbackReturn MujocoSystem::on_activate(const rclcpp_lifecycle::State &)
{
  const std::lock_guard<std::recursive_mutex> lock(runtime_->mutex());
  read_unlocked();
  command_positions_ = state_positions_;
  zero_output_unlocked();
  active_.store(true);
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn MujocoSystem::on_deactivate(const rclcpp_lifecycle::State &)
{
  active_.store(false);
  const std::lock_guard<std::recursive_mutex> lock(runtime_->mutex());
  zero_output_unlocked();
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn MujocoSystem::on_shutdown(const rclcpp_lifecycle::State & s)
{
  return on_deactivate(s);
}

hardware_interface::CallbackReturn MujocoSystem::on_error(const rclcpp_lifecycle::State & s)
{
  return on_deactivate(s);
}

hardware_interface::return_type MujocoSystem::read(
  const rclcpp::Time &, const rclcpp::Duration &)
{
  const std::lock_guard<std::recursive_mutex> lock(runtime_->mutex());
  read_unlocked();
  return hardware_interface::return_type::OK;
}

hardware_interface::return_type MujocoSystem::write(
  const rclcpp::Time &, const rclcpp::Duration &)
{
  const std::lock_guard<std::recursive_mutex> lock(runtime_->mutex());
  if (!active_.load()) {
    zero_output_unlocked();
    return hardware_interface::return_type::OK;
  }
  std::array<dog_hw::MotorCommand, dog_hw::kJointCount> cmds{};
  for (std::size_t i = 0U; i < dog_hw::kJointCount; ++i) {
    cmds[i] = transmissions_[i].joint_to_motor(
      command_positions_[i], command_efforts_[i], command_kp_[i], command_kd_[i]);
  }
  runtime_->sdk().write_all(cmds);
  return hardware_interface::return_type::OK;
}

}  // namespace dog_sim_control

PLUGINLIB_EXPORT_CLASS(dog_sim_control::MujocoSystem, hardware_interface::SystemInterface)
