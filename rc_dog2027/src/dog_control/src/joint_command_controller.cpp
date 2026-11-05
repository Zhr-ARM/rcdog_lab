#include "dog_control/joint_command_controller.hpp"

#include <algorithm>
#include <set>

#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/create_publisher.hpp>

namespace dog_control
{
namespace
{
constexpr std::array<const char *, 4> kCommands{"position", "effort", "kp", "kd"};
constexpr std::array<const char *, 3> kStates{"position", "velocity", "effort"};

template<std::size_t Count>
controller_interface::InterfaceConfiguration configuration(
  const std::vector<std::string> & joints, const std::array<const char *, Count> & types)
{
  controller_interface::InterfaceConfiguration result{
    controller_interface::interface_configuration_type::INDIVIDUAL, {}};
  for (const auto & joint : joints) {
    for (const auto * type : types) {result.names.push_back(joint + "/" + type);}
  }
  return result;
}

template<class Interface, std::size_t Count>
bool bind_interfaces(
  std::vector<Interface> & available, const std::vector<std::string> & joints,
  const std::array<const char *, Count> & types,
  std::array<std::array<Interface *, Count>, kJointCount> & bound)
{
  if (available.size() != kJointCount * Count) {return false;}
  for (std::size_t joint = 0; joint < kJointCount; ++joint) {
    for (std::size_t type = 0; type < Count; ++type) {
      const auto name = joints[joint] + "/" + types[type];
      const auto matches = [&](const auto & item) {return item.get_name() == name;};
      if (std::count_if(available.begin(), available.end(), matches) != 1) {return false;}
      bound[joint][type] = &*std::find_if(available.begin(), available.end(), matches);
    }
  }
  return true;
}
}  // namespace

controller_interface::CallbackReturn JointCommandController::on_init()
{
  auto_declare<std::vector<std::string>>("joints", {kDefaultJoints.begin(), kDefaultJoints.end()});
  auto_declare<double>("state_publish_rate", 100.0);
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn JointCommandController::on_configure(
  const rclcpp_lifecycle::State &)
{
  joints_ = get_node()->get_parameter("joints").as_string_array();
  const std::set<std::string> unique(joints_.begin(), joints_.end());
  if (joints_.size() != kJointCount || unique.size() != kJointCount || unique.count("") != 0) {
    RCLCPP_ERROR(get_node()->get_logger(), "joints must contain 12 unique nonempty joint names");
    return controller_interface::CallbackReturn::ERROR;
  }
  const double rate = get_node()->get_parameter("state_publish_rate").as_double();
  // 非正发布频率表示关闭状态话题输出，不影响每周期读取状态。
  publish_period_ns_ = rate > 0.0 ? static_cast<int64_t>(1e9 / rate) : -1;
  {
    std::lock_guard<std::mutex> lock(command_mutex_);
    accepting_commands_ = false;
    command_buffer_.initRT(Frame{});
  }
  command_subscription_ = get_node()->create_subscription<Command>(
    "~/commands", rclcpp::QoS(1), [this](const Command::SharedPtr message) {
      std::lock_guard<std::mutex> lock(command_mutex_);
      if (accepting_commands_) {
        // 固定长度消息整帧缓存；不进行命令数值校验或修改。
        command_buffer_.writeFromNonRT(Frame{*message, true});
      }
    });
  // 使用普通 ROS publisher，由实时发布器在线程外发送，避免实时循环等待 DDS。
  state_publisher_ = rclcpp::create_publisher<sensor_msgs::msg::JointState>(
    get_node(), "~/states", rclcpp::SensorDataQoS());
  state_rt_publisher_ =
    std::make_unique<realtime_tools::RealtimePublisher<sensor_msgs::msg::JointState>>(
    state_publisher_);
  auto & message = state_rt_publisher_->msg_;
  message.name = joints_;
  message.position.resize(kJointCount);
  message.velocity.resize(kJointCount);
  message.effort.resize(kJointCount);
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::InterfaceConfiguration
JointCommandController::command_interface_configuration() const
{
  return configuration(joints_, kCommands);
}

controller_interface::InterfaceConfiguration
JointCommandController::state_interface_configuration() const
{
  return configuration(joints_, kStates);
}

controller_interface::CallbackReturn JointCommandController::on_activate(
  const rclcpp_lifecycle::State &)
{
  if (!bind_interfaces(command_interfaces_, joints_, kCommands, commands_) ||
    !bind_interfaces(state_interfaces_, joints_, kStates, states_))
  {
    RCLCPP_ERROR(get_node()->get_logger(), "Missing or duplicate command/state interfaces");
    return controller_interface::CallbackReturn::ERROR;
  }
  std::lock_guard<std::mutex> lock(command_mutex_);
  // 生命周期切换发生在 update 边界，且回调被锁住，清双缓冲不会与读写并发。
  accepting_commands_ = false;
  command_buffer_.initRT(Frame{});
  read_states();
  current_command_ = Command{};
  current_command_.position = positions_;
  write_commands();
  published_ = false;
  accepting_commands_ = true;
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn JointCommandController::on_deactivate(
  const rclcpp_lifecycle::State &)
{
  std::lock_guard<std::mutex> lock(command_mutex_);
  accepting_commands_ = false;
  command_buffer_.initRT(Frame{});
  current_command_.p.fill(0.0);
  current_command_.d.fill(0.0);
  current_command_.torque_ff.fill(0.0);
  write_commands();
  return controller_interface::CallbackReturn::SUCCESS;
}

void JointCommandController::read_states()
{
  for (std::size_t joint = 0; joint < kJointCount; ++joint) {
    positions_[joint] = states_[joint][0]->get_value();
    velocities_[joint] = states_[joint][1]->get_value();
    efforts_[joint] = states_[joint][2]->get_value();
  }
}

void JointCommandController::write_commands()
{
  for (std::size_t joint = 0; joint < kJointCount; ++joint) {
    commands_[joint][0]->set_value(current_command_.position[joint]);
    commands_[joint][1]->set_value(current_command_.torque_ff[joint]);
    commands_[joint][2]->set_value(current_command_.p[joint]);
    commands_[joint][3]->set_value(current_command_.d[joint]);
  }
}

controller_interface::return_type JointCommandController::update(
  const rclcpp::Time & time, const rclcpp::Duration & period)
{
  read_states();
  const auto & frame = *command_buffer_.readFromRT();
  if (frame.received) {current_command_ = frame.command;}
  // 公共层只转发，PD 和电机方向/减速换算由各后端完成。
  write_commands();
  const auto now = time.nanoseconds();
  const auto wall_now = std::chrono::steady_clock::now();
  // 暂停/启动等待时 period=0、仿真时间不变，仍按墙钟重发反馈供新订阅者就绪。
  // 时间戳始终表示物理状态对应的仿真时间，不以墙钟冒充物理时间。
  const bool publish_due = !published_ || (period.nanoseconds() == 0 ?
    std::chrono::duration_cast<std::chrono::nanoseconds>(wall_now - last_publish_wall_).count() >=
    publish_period_ns_ : now < last_publish_ns_ || now - last_publish_ns_ >= publish_period_ns_);
  if (publish_period_ns_ >= 0 && publish_due &&
    state_rt_publisher_->trylock())
  {
    auto & message = state_rt_publisher_->msg_;
    message.header.stamp = time;
    std::copy(positions_.begin(), positions_.end(), message.position.begin());
    std::copy(velocities_.begin(), velocities_.end(), message.velocity.begin());
    std::copy(efforts_.begin(), efforts_.end(), message.effort.begin());
    state_rt_publisher_->unlockAndPublish();
    last_publish_ns_ = now;
    last_publish_wall_ = wall_now;
    published_ = true;
  }
  return controller_interface::return_type::OK;
}

}  // namespace dog_control

PLUGINLIB_EXPORT_CLASS(dog_control::JointCommandController, controller_interface::ControllerInterface)
