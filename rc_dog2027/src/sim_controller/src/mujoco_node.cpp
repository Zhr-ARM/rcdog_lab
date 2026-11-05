#include <chrono>
#include <array>
#include <csignal>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#include "controller_manager/controller_manager.hpp"
#include "hardware_interface/component_parser.hpp"
#include "hardware_interface/resource_manager.hpp"
#include "lifecycle_msgs/msg/state.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rosgraph_msgs/msg/clock.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "sim_controller/mujoco_runtime.hpp"
#include "sim_controller/mujoco_sensors.hpp"
#include "sim_controller/mujoco_system.hpp"
#include "sim_controller/sim_sdk.hpp"

namespace
{
volatile std::sig_atomic_t signal_stop = 0;
void stop_signal(int) {signal_stop = 1;}

std::array<double, 2> parameter_pair(
  const std::shared_ptr<rclcpp::Node> & node, const std::string & name,
  std::array<double, 2> defaults)
{
  const auto values = node->declare_parameter<std::vector<double>>(
    name, {defaults[0], defaults[1]});
  if (values.size() != 2) {throw std::invalid_argument(name + " must contain two values");}
  return {values[0], values[1]};
}

builtin_interfaces::msg::Time simulation_stamp(double time)
{
  return rclcpp::Time(static_cast<int64_t>(time * 1e9), RCL_ROS_TIME);
}

sim_controller::SensorOptions sensor_options(const std::shared_ptr<rclcpp::Node> & node)
{
  sim_controller::SensorOptions options;
  options.imu_enabled = node->declare_parameter("sensors.imu.enabled", true);
  options.imu_rate = node->declare_parameter("sensors.imu.rate", 100.0);
  options.imu_orientation = node->declare_parameter("sensors.imu.orientation_sensor", "imu_orientation");
  options.imu_gyro = node->declare_parameter("sensors.imu.gyro_sensor", "imu_gyro");
  options.imu_accelerometer = node->declare_parameter("sensors.imu.accelerometer_sensor", "imu_accelerometer");
  options.lidar_enabled = node->declare_parameter("sensors.lidar.enabled", true);
  options.lidar_rate = node->declare_parameter("sensors.lidar.rate", 15.0);
  options.lidar_site = node->declare_parameter("sensors.lidar.site", "odin1");
  options.rows = node->declare_parameter("sensors.lidar.rows", 25);
  options.columns = node->declare_parameter("sensors.lidar.columns", 60);
  options.rays_per_cell = node->declare_parameter("sensors.lidar.rays_per_cell", 4);
  options.elevation_deg = parameter_pair(node, "sensors.lidar.elevation_deg", {-45.0, 45.0});
  options.azimuth_deg = parameter_pair(node, "sensors.lidar.azimuth_deg", {-60.0, 60.0});
  options.range_min = node->declare_parameter("sensors.lidar.range_min", 0.2);
  options.cast_range = node->declare_parameter("sensors.lidar.cast_range", 6.0);
  const auto groups = node->declare_parameter<std::vector<int64_t>>("sensors.lidar.geom_groups", {0, 3});
  options.geom_groups.fill(0);
  for (const auto group : groups) {
    if (group < 0 || group >= mjNGROUP) {throw std::invalid_argument("geom_groups index outside MuJoCo groups");}
    options.geom_groups[group] = 1;
  }
  options.noise_enabled = node->declare_parameter("sensors.lidar.noise.enabled", true);
  options.noise_std = node->declare_parameter("sensors.lidar.noise.std", 0.005);
  options.spatial_profile = node->declare_parameter("sensors.lidar.noise.spatial_profile", "");
  options.missing_strength = node->declare_parameter("sensors.lidar.noise.missing_strength", 0.25);
  options.missing_probability_cap = node->declare_parameter("sensors.lidar.noise.missing_probability_cap", 0.05);
  options.correlated_block_size = node->declare_parameter("sensors.lidar.noise.correlated_block_size", 2);
  options.frame_drop_probability = node->declare_parameter("sensors.lidar.noise.frame_drop_probability", 0.0);
  options.latency_range = parameter_pair(node, "sensors.lidar.noise.latency_range", {0.0, 0.0});
  options.seed = static_cast<unsigned>(node->declare_parameter("sensors.lidar.noise.seed", 0));
  return options;
}

void log_final_state(const std::shared_ptr<rclcpp::Node> & node,
  sim_controller::MujocoRuntime & runtime)
{
  const std::lock_guard<std::recursive_mutex> lock(runtime.mutex());
  const auto * model = runtime.model();
  const auto * data = runtime.data();
  const int base = mj_name2id(model, mjOBJ_BODY, "base_link");
  if (base < 0) {return;}
  const auto * position = data->xpos + 3 * base;
  const auto * quaternion = data->xquat + 4 * base;
  RCLCPP_INFO(node->get_logger(),
    "Final base_link time=%.6f pos=[%.6f %.6f %.6f] quat(wxyz)=[%.6f %.6f %.6f %.6f] contacts=%d",
    data->time, position[0], position[1], position[2],
    quaternion[0], quaternion[1], quaternion[2], quaternion[3], data->ncon);
  // 只在退出时记录接触摘要，便于 headless duration 验证，不增加调试话题。
  std::set<std::pair<int, int>> pairs;
  std::ostringstream summary;
  for (int index = 0; index < data->ncon; ++index) {
    const int first = data->contact[index].geom[0];
    const int second = data->contact[index].geom[1];
    if (first < 0 || second < 0 || !pairs.emplace(first, second).second) {continue;}
    const auto * first_name = mj_id2name(model, mjOBJ_GEOM, first);
    const auto * second_name = mj_id2name(model, mjOBJ_GEOM, second);
    if (pairs.size() > 1) {summary << "; ";}
    summary << (first_name ? first_name : "unnamed") << " <-> " <<
      (second_name ? second_name : "unnamed");
  }
  RCLCPP_INFO(node->get_logger(), "Final contacts (%zu pairs): %s", pairs.size(), summary.str().c_str());
}

std::string control_description(const std::string & path)
{
  std::ifstream input(path);
  if (!input) {throw std::runtime_error("Cannot open robot_description_file: " + path);}
  std::ostringstream source;
  source << input.rdbuf();
  std::string urdf = source.str();
  const auto end = urdf.rfind("</robot>");
  if (end == std::string::npos) {throw std::runtime_error("Missing robot closing tag");}
  std::ostringstream control;
  control << "<ros2_control name=\"MujocoSystem\" type=\"system\">"
          << "<hardware><plugin>sim_controller/MujocoSystem</plugin></hardware>";
  for (const auto * name : sim_controller::kJointNames) {
    control << "<joint name=\"" << name << "\">";
    for (const auto * interface : {"position", "effort", "kp", "kd"}) {
      control << "<command_interface name=\"" << interface << "\"/>";
    }
    for (const auto * interface : {"position", "velocity", "effort"}) {
      control << "<state_interface name=\"" << interface << "\"/>";
    }
    control << "</joint>";
  }
  control << "</ros2_control>";
  urdf.insert(end, control.str());
  return urdf;
}
}  // namespace

int main(int argc, char ** argv)
{
  // 先让唯一物理循环退出，再关闭 ControllerManager，避免信号线程与物理步交叉清理。
  rclcpp::init(argc, argv, rclcpp::InitOptions{}, rclcpp::SignalHandlerOptions::None);
  std::signal(SIGINT, stop_signal);
  std::signal(SIGTERM, stop_signal);
  try {
    auto settings = std::make_shared<rclcpp::Node>("sim_controller");
    const auto scene = settings->declare_parameter<std::string>("scene", "");
    const auto urdf_file = settings->declare_parameter<std::string>("robot_description_file", "");
    const bool headless = settings->declare_parameter<bool>("headless", false);
    const double duration = settings->declare_parameter<double>("duration", 0.0);
    sim_controller::RuntimeOptions options;
    options.fixed_base = settings->declare_parameter<bool>("fixed_base", false);
    options.paused = settings->declare_parameter<bool>("paused", false);
    options.timestep = settings->declare_parameter<double>("timestep", 0.001);
    options.initial_keyframe = settings->declare_parameter<std::string>("initial_keyframe", "zero");
    const double initial_base_height = settings->declare_parameter<double>(
      "initial_base_height", 0.0472294933);
    if (initial_base_height >= 0.0) {options.initial_base_height = initial_base_height;}
    options.wait_for_command = settings->declare_parameter<bool>("wait_for_command", true);
    const bool keyboard_enabled = settings->declare_parameter("keyboard.enabled", true) && !headless;
    options.keyboard.enabled = keyboard_enabled;
    options.keyboard.max_vx = settings->declare_parameter("keyboard.max_vx", 1.2);
    options.keyboard.max_vy = settings->declare_parameter("keyboard.max_vy", 1.2);
    options.keyboard.max_wz = settings->declare_parameter("keyboard.max_wz", 2.0);
    options.keyboard.initial_gear = settings->declare_parameter("keyboard.initial_gear", 0.5);
    options.keyboard.linear_acceleration = settings->declare_parameter("keyboard.linear_acceleration", 1.5);
    options.keyboard.angular_acceleration = settings->declare_parameter("keyboard.angular_acceleration", 3.0);
    options.keyboard.gui_timeout = settings->declare_parameter("keyboard.gui_timeout", 0.25);
    auto runtime = std::make_shared<sim_controller::MujocoRuntime>(scene, options);
    // 姿态与出生高度初始化后只执行一次软件置零，后续控制器重新激活不再归零。
    // MujocoSystem 加回这个零偏，ROS 侧始终保留绝对 URDF 关节坐标。
    runtime->sdk().reset();
    RCLCPP_INFO(settings->get_logger(), "Startup SDK software zero set once (pose=%s)",
      options.initial_keyframe.c_str());
    auto executor = std::make_shared<rclcpp::executors::MultiThreadedExecutor>();
    auto resources = std::make_unique<hardware_interface::ResourceManager>();
    const auto urdf = control_description(urdf_file);
    const auto infos = hardware_interface::parse_control_resources_from_urdf(urdf);
    auto hardware = std::make_unique<sim_controller::MujocoSystem>(runtime);
    if (hardware->on_init(infos.at(0)) != hardware_interface::CallbackReturn::SUCCESS) {
      throw std::runtime_error("Cannot initialize MujocoSystem");
    }
    // 注入同一个 SDK/世界实例，避免插件再次加载模型或另起物理循环。
    resources->import_component(std::move(hardware), infos.at(0));
    resources->load_urdf(urdf, true, false);
    rclcpp_lifecycle::State active(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "active");
    if (resources->set_component_state("MujocoSystem", active) !=
      hardware_interface::return_type::OK)
    {
      throw std::runtime_error("Cannot activate MujocoSystem");
    }
    auto manager = std::make_shared<controller_manager::ControllerManager>(
      std::move(resources), executor);
    auto clock = settings->create_publisher<rosgraph_msgs::msg::Clock>("/clock", 1);
    auto sensors = std::make_shared<sim_controller::MujocoSensors>(runtime->model(), sensor_options(settings));
    const auto imu_frame = settings->declare_parameter<std::string>("sensors.imu.frame_id", "base_link");
    const auto lidar_frame = settings->declare_parameter<std::string>("sensors.lidar.frame_id", "odin1");
    auto imu_publisher = settings->create_publisher<sensor_msgs::msg::Imu>(
      "/imu/data", rclcpp::SensorDataQoS());
    auto lidar_publisher = settings->create_publisher<sensor_msgs::msg::Image>(
      "/lidar/range_image", rclcpp::SensorDataQoS());
    runtime->set_post_step_callback([sensors](const mjModel * model, mjData * data) {
        sensors->sample(model, data);
      });
    // 渲染线程只读取点云快照；不占用 ROS 发布缓存，也不从界面反向改写物理世界。
    runtime->set_point_cloud_provider([sensors] {return sensors->point_cloud();});
    // 物理锁内只采样；这个墙钟回调取得独立数据后在锁外构造/发布 ROS 消息。
    auto sensor_timer = settings->create_wall_timer(std::chrono::milliseconds(2), std::function<void()>(
      [sensors, runtime, imu_publisher, lidar_publisher, imu_frame, lidar_frame,
        last_imu = std::optional<sim_controller::ImuSample>{},
        last_lidar = std::optional<sim_controller::RangeImageSample>{},
        last_repeat = std::chrono::steady_clock::now()]() mutable {
        auto batch = sensors->take_samples();
        if (!batch.imu.empty()) {last_imu = batch.imu.back();}
        if (!batch.lidar.empty()) {last_lidar = batch.lidar.back();}
        // 暂停/启动待命期间只重复交付已有帧（stamp 不变、噪声不重采），
        // 使晚加入的订阅者也能得到 time=0 的初始观测，不假造新物理扫描。
        const auto now = std::chrono::steady_clock::now();
        if ((runtime->paused() || runtime->waiting_for_command()) &&
          now - last_repeat >= std::chrono::milliseconds(100))
        {
          if (batch.imu.empty() && last_imu) {batch.imu.push_back(*last_imu);}
          if (batch.lidar.empty() && last_lidar) {batch.lidar.push_back(*last_lidar);}
          last_repeat = now;
        }
        for (const auto & sample : batch.imu) {
          sensor_msgs::msg::Imu message;
          message.header.stamp = simulation_stamp(sample.capture_time);
          message.header.frame_id = imu_frame;
          message.orientation.w = sample.orientation_wxyz[0];
          message.orientation.x = sample.orientation_wxyz[1];
          message.orientation.y = sample.orientation_wxyz[2];
          message.orientation.z = sample.orientation_wxyz[3];
          message.angular_velocity.x = sample.angular_velocity[0];
          message.angular_velocity.y = sample.angular_velocity[1];
          message.angular_velocity.z = sample.angular_velocity[2];
          message.linear_acceleration.x = sample.linear_acceleration[0];
          message.linear_acceleration.y = sample.linear_acceleration[1];
          message.linear_acceleration.z = sample.linear_acceleration[2];
          imu_publisher->publish(message);
        }
        for (const auto & sample : batch.lidar) {
          sensor_msgs::msg::Image message;
          message.header.stamp = simulation_stamp(sample.capture_time);
          message.header.frame_id = lidar_frame;
          message.height = sample.rows;
          message.width = sample.columns;
          message.encoding = "32FC1";
          const uint16_t byte_order = 1;
          message.is_bigendian = *reinterpret_cast<const uint8_t *>(&byte_order) == 0;
          message.step = sample.columns * sizeof(float);
          message.data.resize(sample.ranges.size() * sizeof(float));
          std::memcpy(message.data.data(), sample.ranges.data(), message.data.size());
          lidar_publisher->publish(message);
        }
      }));
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr velocity_publisher;
    rclcpp::TimerBase::SharedPtr keyboard_timer;
    if (keyboard_enabled) {
      velocity_publisher = settings->create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 1);
      keyboard_timer = settings->create_wall_timer(std::chrono::milliseconds(20),
        [runtime, velocity_publisher] {
          const auto command = runtime->keyboard_command();
          geometry_msgs::msg::Twist message;
          message.linear.x = command.velocity[0];
          message.linear.y = command.velocity[1];
          message.angular.z = command.velocity[2];
          velocity_publisher->publish(message);
        });
      RCLCPP_INFO(settings->get_logger(),
        "GUI keyboard: WASDQE, F8 teleop/native, Ctrl+Up/Down gear; /cmd_vel 50 Hz wall clock");
    }
    executor->add_node(settings);
    executor->add_node(manager);
    const double control_period = 1.0 / manager->get_parameter("update_rate").as_int();
    double last_update = -control_period;
    bool startup_wait_logged = options.wait_for_command;
    auto last_maintenance = std::chrono::steady_clock::now();
    runtime->set_control_callback([&](double time, double period) {
        if (signal_stop || !rclcpp::ok() || (duration > 0.0 && time >= duration)) {
          runtime->request_stop();
          return;
        }
        rosgraph_msgs::msg::Clock message;
        const rclcpp::Time stamp(static_cast<int64_t>(time * 1e9), RCL_ROS_TIME);
        message.clock = stamp;
        clock->publish(message);
        if (startup_wait_logged && !runtime->waiting_for_command()) {
          RCLCPP_INFO(settings->get_logger(),
            "Startup command received; physical simulation ready (paused=%s)",
            runtime->paused() ? "true" : "false");
          startup_wait_logged = false;
        }
        const auto now = std::chrono::steady_clock::now();
        const bool maintenance = period == 0.0 &&
          std::chrono::duration<double>(now - last_maintenance).count() >= control_period;
        if (time - last_update + 1e-10 >= control_period || maintenance) {
          const auto elapsed = rclcpp::Duration::from_seconds(period == 0.0 ? 0.0 : control_period);
          manager->read(stamp, elapsed);
          manager->update(stamp, elapsed);
          manager->write(stamp, elapsed);
          last_update = time;
          last_maintenance = now;
        }
      });
    RCLCPP_INFO(settings->get_logger(),
      "SDK ready: 12 motors, URDF command interfaces position/effort/kp/kd; fixed_base=%s",
      options.fixed_base ? "true (joint bench)" : "false");
    if (options.wait_for_command) {
      RCLCPP_INFO(settings->get_logger(),
        "Startup standby at time=0: waiting for nonzero P/D/feedforward in SDK");
    }
    std::atomic<bool> ros_finished{false};
    std::exception_ptr ros_error;
    std::thread ros_thread([&] {
        try {executor->spin();}
        catch (...) {ros_error = std::current_exception(); runtime->request_stop();}
        ros_finished.store(true);
      });
    // cancel() 早于 spin() 会被后者重新置位，随后 join() 就可能永久等待。
    // 先确认 executor 已进入 spin（或已退出），包括初始化途中就收到 SIGINT 的情况。
    while (!executor->is_spinning() && !ros_finished.load()) {std::this_thread::yield();}
    std::exception_ptr loop_error;
    try {
      if (signal_stop || !rclcpp::ok() || !runtime->running()) {
        runtime->request_stop();
      } else if (!headless) {
        runtime->run_gui();
      } else {
        auto deadline = std::chrono::steady_clock::now();
        while (!signal_stop && rclcpp::ok() && runtime->running()) {
          if (runtime->paused() || runtime->waiting_for_command()) {
            runtime->process_control();
          } else {
            runtime->step();
          }
          deadline += std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(options.timestep));
          std::this_thread::sleep_until(deadline);
        }
      }
    } catch (...) {loop_error = std::current_exception();}
    runtime->set_control_callback({});
    runtime->set_post_step_callback({});
    runtime->set_point_cloud_provider({});
    if (keyboard_timer) {keyboard_timer->cancel();}
    if (velocity_publisher) {velocity_publisher->publish(geometry_msgs::msg::Twist{});}
    log_final_state(settings, *runtime);
    executor->cancel();
    ros_thread.join();
    // Humble 的 context pre-shutdown 回调负责统一关闭控制器和硬件，不能重复调用。
    if (loop_error) {std::rethrow_exception(loop_error);}
    if (ros_error) {std::rethrow_exception(ros_error);}
    rclcpp::shutdown();
    return 0;
  } catch (const std::exception & error) {
    std::cerr << "sim_controller: " << error.what() << '\n';
    if (rclcpp::ok()) {rclcpp::shutdown();}
    return 1;
  }
}
