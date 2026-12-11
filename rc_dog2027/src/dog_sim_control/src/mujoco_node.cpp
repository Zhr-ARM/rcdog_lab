#include <chrono>
#include <csignal>
#include <exception>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "controller_manager/controller_manager.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "hardware_interface/component_parser.hpp"
#include "hardware_interface/resource_manager.hpp"
#include "lifecycle_msgs/msg/state.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rosgraph_msgs/msg/clock.hpp"

#include "dog_sim_control/mujoco_runtime.hpp"
#include "dog_sim_control/mujoco_system.hpp"
#include "dog_sim_control/sim_sdk.hpp"

namespace
{
volatile std::sig_atomic_t g_signal_stop = 0;
void on_stop_signal(int) {g_signal_stop = 1;}

void log_final_state(
  const std::shared_ptr<rclcpp::Node> & node, dog_sim_control::MujocoRuntime & runtime)
{
  const std::lock_guard<std::recursive_mutex> lock(runtime.mutex());
  const auto * model = runtime.model();
  const auto * data = runtime.data();
  const int base = mj_name2id(model, mjOBJ_BODY, "base_link");
  if (base < 0) {return;}
  const auto * pos = data->xpos + 3 * base;
  const auto * quat = data->xquat + 4 * base;
  RCLCPP_INFO(node->get_logger(),
    "Final base_link time=%.6f pos=[%.6f %.6f %.6f] quat(wxyz)=[%.6f %.6f %.6f %.6f] contacts=%d",
    data->time, pos[0], pos[1], pos[2], quat[0], quat[1], quat[2], quat[3], data->ncon);
}
}  // namespace

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv, rclcpp::InitOptions{}, rclcpp::SignalHandlerOptions::None);
  std::signal(SIGINT, on_stop_signal);
  std::signal(SIGTERM, on_stop_signal);
  try {
    auto settings = std::make_shared<rclcpp::Node>("dog_sim_control");
    const auto scene = settings->declare_parameter<std::string>("scene", "");
    const auto robot_description = settings->declare_parameter<std::string>("robot_description", "");
    const bool gui = settings->declare_parameter<bool>("gui", true);
    const double duration = settings->declare_parameter<double>("duration", 0.0);

    dog_sim_control::RuntimeOptions options;
    options.fixed_base = settings->declare_parameter<bool>("fixed_base", false);
    options.paused = settings->declare_parameter<bool>("paused", false);
    options.timestep = settings->declare_parameter<double>("timestep", 0.001);
    options.initial_keyframe = settings->declare_parameter<std::string>("initial_keyframe", "zero");
    const double base_z = settings->declare_parameter<double>("initial_base_height", 0.0472294933);
    if (base_z >= 0.0) {
      options.initial_base_height = base_z;
    } else {
      options.initial_base_height.reset();
    }
    options.wait_for_command = settings->declare_parameter<bool>("wait_for_command", true);

    const bool kb_enabled = settings->declare_parameter<bool>("keyboard.enabled", true) && gui;
    options.keyboard.enabled = kb_enabled;
    options.keyboard.max_vx = settings->declare_parameter<double>("keyboard.max_vx", 1.0);
    options.keyboard.max_vy = settings->declare_parameter<double>("keyboard.max_vy", 1.0);
    options.keyboard.max_wz = settings->declare_parameter<double>("keyboard.max_wz", 1.0);
    options.keyboard.initial_gear = settings->declare_parameter<double>("keyboard.initial_gear", 1.0);
    options.keyboard.gui_timeout = settings->declare_parameter<double>("keyboard.gui_timeout", 0.25);

    auto runtime = std::make_shared<dog_sim_control::MujocoRuntime>(scene, options);
    runtime->sdk().reset();
    RCLCPP_INFO(settings->get_logger(), "Startup SDK software zero set once (pose=%s)",
      options.initial_keyframe.c_str());

    auto executor = std::make_shared<rclcpp::executors::MultiThreadedExecutor>();
    auto resources = std::make_unique<hardware_interface::ResourceManager>();
    const auto infos = hardware_interface::parse_control_resources_from_urdf(robot_description);
    if (infos.empty()) {
      throw std::runtime_error("robot_description contains no <ros2_control> block");
    }
    auto hardware = std::make_unique<dog_sim_control::MujocoSystem>(runtime);
    if (hardware->on_init(infos.at(0)) != hardware_interface::CallbackReturn::SUCCESS) {
      throw std::runtime_error("Cannot initialize MujocoSystem");
    }
    resources->import_component(std::move(hardware), infos.at(0));
    resources->load_urdf(robot_description, true, false);
    rclcpp_lifecycle::State active(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE, "active");
    if (resources->set_component_state(infos.at(0).name, active) !=
      hardware_interface::return_type::OK)
    {
      throw std::runtime_error("Cannot activate MujocoSystem");
    }

    auto manager = std::make_shared<controller_manager::ControllerManager>(
      std::move(resources), executor);
    auto clock_pub = settings->create_publisher<rosgraph_msgs::msg::Clock>("/clock", 1);

    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr vel_pub;
    rclcpp::TimerBase::SharedPtr kb_timer;
    if (kb_enabled) {
      vel_pub = settings->create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 1);
      kb_timer = settings->create_wall_timer(std::chrono::milliseconds(20),
        [runtime, vel_pub] {
          const auto cmd = runtime->keyboard_command();
          geometry_msgs::msg::Twist msg;
          msg.linear.x = cmd.velocity[0];
          msg.linear.y = cmd.velocity[1];
          msg.angular.z = cmd.velocity[2];
          vel_pub->publish(msg);
        });
      RCLCPP_INFO(settings->get_logger(),
        "GUI keyboard active: WASDQE drive, Ctrl+Up/Down gear, Space pause (/cmd_vel 50 Hz)");
    }

    executor->add_node(settings);
    executor->add_node(manager);

    const double control_period = 1.0 / manager->get_parameter("update_rate").as_int();
    double last_update = -control_period;
    bool wait_logged = options.wait_for_command;
    auto last_maint = std::chrono::steady_clock::now();

    runtime->set_control_callback([&](double time, double period) {
        if (g_signal_stop || !rclcpp::ok() || (duration > 0.0 && time >= duration)) {
          runtime->request_stop();
          return;
        }
        rosgraph_msgs::msg::Clock clk;
        const rclcpp::Time stamp(static_cast<int64_t>(time * 1e9), RCL_ROS_TIME);
        clk.clock = stamp;
        clock_pub->publish(clk);

        if (wait_logged && !runtime->waiting_for_command()) {
          RCLCPP_INFO(settings->get_logger(),
            "Startup command received; physical simulation unlocked (paused=%s)",
            runtime->paused() ? "true" : "false");
          wait_logged = false;
        }
        const auto now = std::chrono::steady_clock::now();
        const bool maint = period == 0.0 &&
          std::chrono::duration<double>(now - last_maint).count() >= control_period;
        if (time - last_update + 1e-10 >= control_period || maint) {
          const auto dt = rclcpp::Duration::from_seconds(period == 0.0 ? 0.0 : control_period);
          manager->read(stamp, dt);
          manager->update(stamp, dt);
          manager->write(stamp, dt);
          last_update = time;
          last_maint = now;
        }
      });

    if (options.wait_for_command) {
      RCLCPP_INFO(settings->get_logger(),
        "Standby at time=0: waiting for nonzero P/D/feedforward in SimSdk");
    }

    std::atomic<bool> ros_done{false};
    std::exception_ptr ros_err;
    std::thread ros_thread([&] {
        try {executor->spin();}
        catch (...) {ros_err = std::current_exception(); runtime->request_stop();}
        ros_done.store(true);
      });
    while (!executor->is_spinning() && !ros_done.load()) {std::this_thread::yield();}

    std::exception_ptr loop_err;
    try {
      if (g_signal_stop || !rclcpp::ok() || !runtime->running()) {
        runtime->request_stop();
      } else if (gui) {
        runtime->run_gui();
      } else {
        auto deadline = std::chrono::steady_clock::now();
        const auto step_dur = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::duration<double>(options.timestep));
        while (!g_signal_stop && rclcpp::ok() && runtime->running()) {
          if (runtime->paused() || runtime->waiting_for_command()) {
            runtime->process_control();
          } else {
            runtime->step();
          }
          deadline += step_dur;
          std::this_thread::sleep_until(deadline);
        }
      }
    } catch (...) {loop_err = std::current_exception();}

    runtime->set_control_callback({});
    if (kb_timer) {kb_timer->cancel();}
    if (vel_pub) {vel_pub->publish(geometry_msgs::msg::Twist{});}
    log_final_state(settings, *runtime);
    executor->cancel();
    ros_thread.join();
    if (loop_err) {std::rethrow_exception(loop_err);}
    if (ros_err) {std::rethrow_exception(ros_err);}
    rclcpp::shutdown();
    return 0;
  } catch (const std::exception & error) {
    std::cerr << "dog_sim_control: " << error.what() << '\n';
    if (rclcpp::ok()) {rclcpp::shutdown();}
    return 1;
  }
}
