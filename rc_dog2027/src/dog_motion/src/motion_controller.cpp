#include "dog_motion/motion_controller.hpp"
#include "dog_motion/gamepad_mapping.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <geometry_msgs/msg/twist.hpp>
#include <geometry_msgs/msg/vector3.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/create_publisher.hpp>
#include <rclcpp/logging.hpp>

namespace dog_motion
{
namespace
{
constexpr double kPi = 3.14159265358979323846;
}  // namespace

std::int64_t MotionController::steady_ns() noexcept
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::steady_clock::now().time_since_epoch()).count();
}

MotionController::~MotionController() {stop_infer_worker();}

controller_interface::CallbackReturn MotionController::on_init()
{
  try {
    auto_declare<std::string>("mode", "rl");
    auto_declare<std::string>("model_dir", "");
    auto_declare<int>("inference_threads", 1);

    std::vector<double> def_stand, def_lie;
    for (int i = 0; i < 4; ++i) {
      def_stand.insert(def_stand.end(), {0.0, -2.11744715, 1.45661824});
      def_lie.insert(def_lie.end(), {0.0, -1.25, 0.05});
    }
    auto_declare<std::vector<double>>("stand_position", def_stand);
    auto_declare<std::vector<double>>("lie_position", def_lie);
    auto_declare<std::vector<double>>("p", {35, 35, 36, 35, 35, 36, 35, 35, 36, 35, 35, 36});
    auto_declare<std::vector<double>>("d", {1.6, 1.6, 2.4, 1.6, 1.6, 2.4, 1.6, 1.6, 2.4, 1.6, 1.6, 2.4});
    auto_declare<std::vector<double>>("rise_torque_ff", {0, -4, 0, 0, -4, 0, 0, -4, 0, 0, -4, 0});
    auto_declare<std::vector<double>>(
      "torque_ff", {-2.7, 0.4, 3.6, 2.7, 0.4, 3.6, -2.9, 0.4, 3.8, 2.9, 0.4, 3.8});
    auto_declare<double>("hold_time", 0.5);
    auto_declare<double>("transition_time", 2.5);
    auto_declare<double>("feedforward_transition_time", 1.0);
    auto_declare<double>("lie_ff_release_time", 0.6);
    auto_declare<double>("lie_transition_time", 2.5);
    auto_declare<double>("lie_relax_time", 0.5);
    auto_declare<double>("lie_hold_d", 1.0);

    auto_declare<double>("handoff_time", 0.4);
    auto_declare<double>("imu_timeout", 0.2);
    auto_declare<double>("policy_output_timeout", 0.15);
    auto_declare<double>("input_timeout", 0.25);
    auto_declare<double>("max_tilt_deg", 60.0);
    auto_declare<double>("fault_damping_kd", 1.8);
    const RlCommandLimits limits;
    auto declare3 = [this](const char * name, const VelocityCommand & values) {
        auto_declare<std::vector<double>>(name, {values.begin(), values.end()});
      };
    declare3("rl_command_velocity_limit", limits.velocity);
    auto_declare<double>("rl_command_reverse_limit", limits.reverse);
    declare3("rl_command_acceleration_limit", limits.acceleration);
    declare3("rl_command_deceleration_limit", limits.deceleration);
    auto_declare<std::vector<double>>("rl_kp_override", {0.0, 0.0, 0.0});
    auto_declare<std::vector<double>>("rl_kd_override", {0.0, 0.0, 0.0});
    auto_declare<std::vector<double>>("rl_target_rate_override", {0.0, 0.0, 0.0});

    KinematicConfig kc;
    auto_declare<double>("kinematic.frequency_hz", kc.frequency_hz);
    auto_declare<double>("kinematic.max_frequency_hz", kc.max_frequency_hz);
    auto_declare<double>("kinematic.duty_factor", kc.duty_factor);
    auto_declare<double>("kinematic.swing_height", kc.swing_height);
    auto_declare<double>("kinematic.swing_rise_fraction", kc.swing_rise_fraction);
    auto_declare<double>("kinematic.swing_velocity_match", kc.swing_velocity_match);
    auto_declare<double>("kinematic.stance_arch_depth", kc.stance_arch_depth);
    auto_declare<std::vector<double>>("kinematic.command_limit", {0.50, 0.50, 0.80});
    auto_declare<std::vector<double>>("kinematic.command_acceleration_limit", {1.80, 1.50, 2.50});
    auto_declare<double>("kinematic.command_filter_window", kc.command_filter_window);
    auto_declare<double>("kinematic.velocity_deadband", kc.velocity_deadband);
    auto_declare<std::vector<double>>("kinematic.phase_offsets", {0.0, 0.5, 0.5, 0.0});
    auto_declare<std::vector<double>>(
      "kinematic.nominal_foot_offset", {0, 0, 0.0175, 0, 0, 0.0175, 0, 0, 0.0175, 0, 0, 0.0175});
    auto_declare<double>("kinematic.max_half_stride_x", kc.max_half_stride_x);
    auto_declare<double>("kinematic.max_half_stride_y", kc.max_half_stride_y);
    auto_declare<double>("kinematic.mode_blend_duration", kc.mode_blend_duration);
    auto_declare<double>("kinematic.gain_blend_duration", kc.gain_blend_duration);
    auto_declare<bool>("kinematic.step_in_place", kc.step_in_place);
    auto_declare<std::vector<double>>("kinematic.stance_kp", {55.0, 55.0, 82.0});
    auto_declare<std::vector<double>>("kinematic.stance_kd", {2.3, 1.6, 2.3});
    auto_declare<std::vector<double>>("kinematic.swing_kp", {32.0, 32.0, 50.0});
    auto_declare<std::vector<double>>("kinematic.swing_kd", {1.2, 1.1, 1.4});
    auto_declare<std::vector<double>>("kinematic.hold_kp", {45.0, 45.0, 45.0});
    auto_declare<std::vector<double>>("kinematic.hold_kd", {1.5, 1.5, 1.5});
    auto_declare<bool>("kinematic.imu.enabled", kc.imu.enabled);
    auto_declare<std::vector<double>>("kinematic.imu.kp_rp", {0.55, 0.55});
    auto_declare<std::vector<double>>("kinematic.imu.kd_rp", {0.035, 0.035});
    auto_declare<double>("kinematic.imu.yaw_rate_kp", kc.imu.yaw_rate_kp);

    auto_declare<bool>("gamepad_input", false);
    declare3("gamepad_min_velocity", {0.0, 0.0, 0.0});
    auto_declare<std::string>("velocity_topic", "/cmd_vel");
    auto_declare<std::string>("posture_topic", "/dog_motion/posture");
    auto_declare<std::string>("estop_topic", "/dog_motion/estop");
    return controller_interface::CallbackReturn::SUCCESS;
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_node()->get_logger(), "on_init failed: %s", e.what());
    return controller_interface::CallbackReturn::ERROR;
  }
}

controller_interface::InterfaceConfiguration
MotionController::command_interface_configuration() const
{
  controller_interface::InterfaceConfiguration cfg{
    controller_interface::interface_configuration_type::INDIVIDUAL, {}};
  cfg.names.reserve(kJointCount * 4U);
  for (const char * j : dog_hw::kJointNames) {
    for (const char * c : dog_hw::kCommandInterfaces) {
      cfg.names.push_back(std::string(j) + "/" + c);
    }
  }
  return cfg;
}

controller_interface::InterfaceConfiguration
MotionController::state_interface_configuration() const
{
  controller_interface::InterfaceConfiguration cfg{
    controller_interface::interface_configuration_type::INDIVIDUAL, {}};
  cfg.names.reserve(kJointCount * 3U + dog_hw::kImuStateCount);
  for (const char * j : dog_hw::kJointNames) {
    for (const char * s : dog_hw::kStateInterfaces) {
      cfg.names.push_back(std::string(j) + "/" + s);
    }
  }
  for (const char * s : dog_hw::kImuInterfaces) {
    cfg.names.push_back(std::string(dog_hw::kImuSensorName) + "/" + s);
  }
  return cfg;
}

controller_interface::CallbackReturn MotionController::on_configure(
  const rclcpp_lifecycle::State &)
{
  try {
    auto n = get_node();
    auto get12 = [&](const char * k) {
        const auto v = n->get_parameter(k).as_double_array();
        if (v.size() != kJointCount) {throw std::invalid_argument(std::string(k) + " must have 12 items");}
        Joints out{}; std::copy(v.begin(), v.end(), out.begin()); return out;
      };
    auto get3 = [&](const char * k) {
        const auto v = n->get_parameter(k).as_double_array();
        if (v.size() != 3U) {throw std::invalid_argument(std::string(k) + " must have 3 items");}
        return Vec3{v[0], v[1], v[2]};
      };
    auto get2 = [&](const char * k) {
        const auto v = n->get_parameter(k).as_double_array();
        if (v.size() != 2U) {throw std::invalid_argument(std::string(k) + " must have 2 items");}
        return std::array<double, 2>{v[0], v[1]};
      };

    mode_ = n->get_parameter("mode").as_string();
    if (mode_ != "stand" && mode_ != "kinematic" && mode_ != "rl") {
      throw std::invalid_argument("mode must be stand, kinematic, or rl");
    }

    stand_cfg_.position = get12("stand_position");
    stand_cfg_.lie_position = get12("lie_position");
    stand_cfg_.p = get12("p");
    stand_cfg_.d = get12("d");
    stand_cfg_.rise_torque_ff = get12("rise_torque_ff");
    stand_cfg_.torque_ff = get12("torque_ff");
    stand_cfg_.hold_time = n->get_parameter("hold_time").as_double();
    stand_cfg_.transition_time = n->get_parameter("transition_time").as_double();
    stand_cfg_.feedforward_transition_time = n->get_parameter("feedforward_transition_time").as_double();
    stand_cfg_.lie_ff_release_time = n->get_parameter("lie_ff_release_time").as_double();
    stand_cfg_.lie_transition_time = n->get_parameter("lie_transition_time").as_double();
    stand_cfg_.lie_relax_time = n->get_parameter("lie_relax_time").as_double();
    stand_cfg_.lie_hold_d = n->get_parameter("lie_hold_d").as_double();
    stand_ = std::make_unique<StandController>(stand_cfg_);

    handoff_time_ = n->get_parameter("handoff_time").as_double();
    imu_timeout_ = n->get_parameter("imu_timeout").as_double();
    policy_output_timeout_ = n->get_parameter("policy_output_timeout").as_double();
    input_timeout_ = n->get_parameter("input_timeout").as_double();
    max_tilt_deg_ = n->get_parameter("max_tilt_deg").as_double();
    fault_damping_kd_ = n->get_parameter("fault_damping_kd").as_double();
    if (handoff_time_ <= 0.0 || imu_timeout_ <= 0.0 || policy_output_timeout_ <= 0.0 ||
      input_timeout_ <= 0.0 || max_tilt_deg_ <= 5.0 || fault_damping_kd_ < 0.0)
    {
      throw std::invalid_argument("Invalid timing/safety parameters");
    }
    min_upright_cos_ = std::cos(max_tilt_deg_ * kPi / 180.0);

    GamepadMapping gamepad{};
    if (mode_ != "rl") {
      KinematicConfig kc;
      kc.frequency_hz = n->get_parameter("kinematic.frequency_hz").as_double();
      kc.max_frequency_hz = n->get_parameter("kinematic.max_frequency_hz").as_double();
      kc.duty_factor = n->get_parameter("kinematic.duty_factor").as_double();
      kc.swing_height = n->get_parameter("kinematic.swing_height").as_double();
      kc.swing_rise_fraction = n->get_parameter("kinematic.swing_rise_fraction").as_double();
      kc.swing_velocity_match = n->get_parameter("kinematic.swing_velocity_match").as_double();
      kc.stance_arch_depth = n->get_parameter("kinematic.stance_arch_depth").as_double();
      kc.command_limit = get3("kinematic.command_limit");
      gamepad.scale = kc.command_limit;
      gamepad.reverse = kc.command_limit[0];
      kc.command_acceleration_limit = get3("kinematic.command_acceleration_limit");
      kc.command_filter_window = n->get_parameter("kinematic.command_filter_window").as_double();
      kc.velocity_deadband = n->get_parameter("kinematic.velocity_deadband").as_double();
      const auto po = n->get_parameter("kinematic.phase_offsets").as_double_array();
      if (po.size() == 4U) {std::copy(po.begin(), po.end(), kc.phase_offsets.begin());}
      kc.nominal_foot_offset = get12("kinematic.nominal_foot_offset");
      kc.max_half_stride_x = n->get_parameter("kinematic.max_half_stride_x").as_double();
      kc.max_half_stride_y = n->get_parameter("kinematic.max_half_stride_y").as_double();
      kc.mode_blend_duration = n->get_parameter("kinematic.mode_blend_duration").as_double();
      kc.gain_blend_duration = n->get_parameter("kinematic.gain_blend_duration").as_double();
      kc.step_in_place = n->get_parameter("kinematic.step_in_place").as_bool();
      kc.stance_kp = get3("kinematic.stance_kp");
      kc.stance_kd = get3("kinematic.stance_kd");
      kc.swing_kp = get3("kinematic.swing_kp");
      kc.swing_kd = get3("kinematic.swing_kd");
      kc.hold_kp = get3("kinematic.hold_kp");
      kc.hold_kd = get3("kinematic.hold_kd");
      kc.imu.enabled = n->get_parameter("kinematic.imu.enabled").as_bool();
      kc.imu.kp_rp = get2("kinematic.imu.kp_rp");
      kc.imu.kd_rp = get2("kinematic.imu.kd_rp");
      kc.imu.yaw_rate_kp = n->get_parameter("kinematic.imu.yaw_rate_kp").as_double();
      kinematic_ = std::make_unique<KinematicController>(kc, stand_cfg_.position);
    } else {
      const auto model_dir = n->get_parameter("model_dir").as_string();
      const int threads = static_cast<int>(n->get_parameter("inference_threads").as_int());
      const RlCommandLimits limits{
        get3("rl_command_velocity_limit"), n->get_parameter("rl_command_reverse_limit").as_double(),
        get3("rl_command_acceleration_limit"), get3("rl_command_deceleration_limit")};
      gamepad.scale = limits.velocity;
      gamepad.reverse = limits.reverse;
      rl_ = std::make_unique<RlController>(model_dir, threads, limits);
      const auto & c = rl_->contract();
      for (std::size_t j = 0U; j < kJointCount; ++j) {
        if (std::abs(stand_cfg_.position[j] - c.defaults[j]) > 1.0e-5) {
          throw std::invalid_argument("stand_position differs from model default_pos");
        }
      }
      RCLCPP_INFO(n->get_logger(),
        "RL commands vx=[-%.2f,%.2f] vy=%.2f yaw=%.2f accel=[%.2f,%.2f,%.2f] decel=[%.2f,%.2f,%.2f]",
        limits.reverse, limits.velocity[0], limits.velocity[1], limits.velocity[2],
        limits.acceleration[0], limits.acceleration[1], limits.acceleration[2],
        limits.deceleration[0], limits.deceleration[1], limits.deceleration[2]);

      rl_kp_ = c.p;
      const auto kp_ovr = get3("rl_kp_override");
      if (kp_ovr[0] > 0.0 || kp_ovr[1] > 0.0 || kp_ovr[2] > 0.0) {
        for (std::size_t leg = 0U; leg < 4U; ++leg) {
          for (std::size_t a = 0U; a < 3U; ++a) {rl_kp_[3 * leg + a] = kp_ovr[a];}
        }
      }
      rl_kd_ = c.d;
      const auto kd_ovr = get3("rl_kd_override");
      if (kd_ovr[0] > 0.0 || kd_ovr[1] > 0.0 || kd_ovr[2] > 0.0) {
        for (std::size_t leg = 0U; leg < 4U; ++leg) {
          for (std::size_t a = 0U; a < 3U; ++a) {rl_kd_[3 * leg + a] = kd_ovr[a];}
        }
      }
      limiter_ = std::make_unique<TargetLimiter>(c);
      const auto rate_ovr = get3("rl_target_rate_override");
      if (rate_ovr[0] > 0.0 || rate_ovr[1] > 0.0 || rate_ovr[2] > 0.0) {
        Joints rates{};
        for (std::size_t leg = 0U; leg < 4U; ++leg) {
          for (std::size_t a = 0U; a < 3U; ++a) {rates[3 * leg + a] = rate_ovr[a];}
        }
        limiter_->set_rates(rates);
      }
      JointFeedback warm; warm.position = c.defaults;
      rl_->update(warm, BodyState{}, VelocityCommand{});
      RCLCPP_INFO(n->get_logger(),
        "RL model [%s] ready (%.2f ms, max_tilt=%.0f deg, Kp=[%.1f,%.1f,%.1f], Kd=[%.2f,%.2f,%.2f], rates=[%.1f,%.1f,%.1f])",
        c.release_id.c_str(), rl_->policy_ms(), max_tilt_deg_,
        rl_kp_[0], rl_kp_[1], rl_kp_[2], rl_kd_[0], rl_kd_[1], rl_kd_[2],
        limiter_->rates()[0], limiter_->rates()[1], limiter_->rates()[2]);
      rl_->reset();
    }

    // Exactly one input writes vel_buf_. /cmd_vel always uses SI units.
    using Twist = geometry_msgs::msg::Twist;
    using Axes = geometry_msgs::msg::Vector3;
    const auto topic = n->get_parameter("velocity_topic").as_string();
    if (n->get_parameter("gamepad_input").as_bool()) {
      gamepad.minimum = get3("gamepad_min_velocity");
      // Mirror requests for the existing recorder outside the realtime update loop.
      auto requests = rclcpp::create_publisher<Twist>(*n, topic, rclcpp::QoS(1));
      vel_sub_ = n->create_subscription<Axes>(
        "/dog_motion/joy_axes", rclcpp::QoS(1),
        [this, gamepad, requests](const Axes & axes) {
          const auto v = gamepad.map({axes.x, axes.y, axes.z});
          if (!v) {return;}
          vel_buf_.publish(VelSample{*v, steady_ns()});
          Twist msg;
          msg.linear.x = (*v)[0];
          msg.linear.y = (*v)[1];
          msg.angular.z = (*v)[2];
          requests->publish(msg);
        });
    } else {
      vel_sub_ = n->create_subscription<Twist>(
        topic, rclcpp::QoS(1), [this](const Twist & m) {
          vel_buf_.publish(VelSample{{m.linear.x, m.linear.y, m.angular.z}, steady_ns()});
        });
    }

    posture_sub_ = n->create_subscription<std_msgs::msg::String>(
      n->get_parameter("posture_topic").as_string(), rclcpp::QoS(1).reliable(),
      [this](const std_msgs::msg::String::SharedPtr m) {
        if (m->data == "toggle") {pending_action_.store(kActTogglePosture, std::memory_order_release);}
        else if (m->data == "stand") {pending_action_.store(kActStand, std::memory_order_release);}
        else if (m->data == "lie") {pending_action_.store(kActLie, std::memory_order_release);}
        else if (m->data == "toggle_kinematic") {
          pending_action_.store(kActToggleKinematic, std::memory_order_release);
        }
      });

    estop_sub_ = n->create_subscription<std_msgs::msg::Bool>(
      n->get_parameter("estop_topic").as_string(), rclcpp::QoS(1).reliable(),
      [this](const std_msgs::msg::Bool::SharedPtr m) {
        if (m->data) {estop_flag_.store(true, std::memory_order_release);}
      });

    return controller_interface::CallbackReturn::SUCCESS;
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_node()->get_logger(), "on_configure failed: %s", e.what());
    return controller_interface::CallbackReturn::ERROR;
  }
}

controller_interface::CallbackReturn MotionController::on_activate(
  const rclcpp_lifecycle::State &)
{
  if (command_interfaces_.size() != kJointCount * 4U ||
    state_interfaces_.size() != kJointCount * 3U + dog_hw::kImuStateCount)
  {
    RCLCPP_ERROR(get_node()->get_logger(), "Mismatched hardware interface counts");
    return controller_interface::CallbackReturn::ERROR;
  }
  auto find_cmd = [this](const std::string & full_name)
    -> hardware_interface::LoanedCommandInterface * {
      const auto it = std::find_if(
        command_interfaces_.begin(), command_interfaces_.end(),
        [&full_name](const auto & item) {return item.get_name() == full_name;});
      return it != command_interfaces_.end() ? &(*it) : nullptr;
    };
  auto find_state = [this](const std::string & full_name)
    -> hardware_interface::LoanedStateInterface * {
      const auto it = std::find_if(
        state_interfaces_.begin(), state_interfaces_.end(),
        [&full_name](const auto & item) {return item.get_name() == full_name;});
      return it != state_interfaces_.end() ? &(*it) : nullptr;
    };

  for (std::size_t j = 0U; j < kJointCount; ++j) {
    const std::string jname{dog_hw::kJointNames[j]};
    for (std::size_t c = 0U; c < 4U; ++c) {
      const std::string full = jname + "/" + dog_hw::kCommandInterfaces[c];
      cmd_ptrs_[j][c] = find_cmd(full);
      if (cmd_ptrs_[j][c] == nullptr) {
        RCLCPP_ERROR(get_node()->get_logger(), "Missing command interface: %s", full.c_str());
        return controller_interface::CallbackReturn::ERROR;
      }
    }
    for (std::size_t s = 0U; s < 3U; ++s) {
      const std::string full = jname + "/" + dog_hw::kStateInterfaces[s];
      jstate_ptrs_[j][s] = find_state(full);
      if (jstate_ptrs_[j][s] == nullptr) {
        RCLCPP_ERROR(get_node()->get_logger(), "Missing state interface: %s", full.c_str());
        return controller_interface::CallbackReturn::ERROR;
      }
    }
  }
  for (std::size_t k = 0U; k < dog_hw::kImuStateCount; ++k) {
    const std::string full = std::string(dog_hw::kImuSensorName) + "/" + dog_hw::kImuInterfaces[k];
    imu_ptrs_[k] = find_state(full);
    if (imu_ptrs_[k] == nullptr) {
      RCLCPP_ERROR(get_node()->get_logger(), "Missing IMU state interface: %s", full.c_str());
      return controller_interface::CallbackReturn::ERROR;
    }
  }

  read_hardware_states();
  last_sent_ = JointCommand{};
  last_sent_.position = joints_.position;
  write_hardware_commands(last_sent_);

  vel_buf_.publish(VelSample{});
  pending_action_.store(kActNone, std::memory_order_relaxed);
  estop_flag_.store(false, std::memory_order_relaxed);
  phase_ = Phase::Waiting;
  input_unlocked_ = false;
  reset_rl_ = true;
  lie_after_exit_ = false;
  policy_updates_ = 0U;
  max_policy_ms_ = 0.0;

  if (mode_ == "rl") {start_infer_worker();}
  RCLCPP_INFO(get_node()->get_logger(),
    "MotionController activated at 1000 Hz (mode=%s, stand=%.2fs)",
    mode_.c_str(), stand_->duration());
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn MotionController::on_deactivate(
  const rclcpp_lifecycle::State &)
{
  stop_infer_worker();
  last_sent_.p.fill(0.0);
  last_sent_.d.fill(0.0);
  last_sent_.torque_ff.fill(0.0);
  write_hardware_commands(last_sent_);
  RCLCPP_INFO(get_node()->get_logger(),
    "MotionController deactivated (RL updates=%lu, peak=%.2f ms)",
    static_cast<unsigned long>(policy_updates_), max_policy_ms_);
  return controller_interface::CallbackReturn::SUCCESS;
}

void MotionController::read_hardware_states() noexcept
{
  for (std::size_t j = 0U; j < kJointCount; ++j) {
    joints_.position[j] = jstate_ptrs_[j][0]->get_value();
    joints_.velocity[j] = jstate_ptrs_[j][1]->get_value();
    joints_.effort[j] = jstate_ptrs_[j][2]->get_value();
  }
  body_.orientation_xyzw = {
    imu_ptrs_[0]->get_value(), imu_ptrs_[1]->get_value(),
    imu_ptrs_[2]->get_value(), imu_ptrs_[3]->get_value()};
  body_.angular_velocity = {
    imu_ptrs_[4]->get_value(), imu_ptrs_[5]->get_value(), imu_ptrs_[6]->get_value()};
  body_.age_s = imu_ptrs_[10]->get_value();
}

void MotionController::write_hardware_commands(const JointCommand & cmd) noexcept
{
  for (std::size_t j = 0U; j < kJointCount; ++j) {
    cmd_ptrs_[j][0]->set_value(cmd.position[j]);
    cmd_ptrs_[j][1]->set_value(cmd.torque_ff[j]);
    cmd_ptrs_[j][2]->set_value(cmd.p[j]);
    cmd_ptrs_[j][3]->set_value(cmd.d[j]);
  }
}

void MotionController::fault_damping(const std::string & reason)
{
  if (phase_ == Phase::Fault) {return;}
  phase_ = Phase::Fault;
  input_unlocked_ = false;
  reset_rl_ = true;
  last_sent_.position = joints_.position;
  last_sent_.p.fill(0.0);
  last_sent_.d.fill(fault_damping_kd_);
  last_sent_.torque_ff.fill(0.0);
  RCLCPP_ERROR(get_node()->get_logger(),
    "Safety fault triggered -> locking pure damping (Kp=0, Kd=%.1f): %s",
    fault_damping_kd_, reason.c_str());
}

bool MotionController::check_tilt_safe(const char * where)
{
  if (body_.age_s > imu_timeout_) {return true;}
  const auto & q = body_.orientation_xyzw;
  const double x = q[0], y = q[1], z = q[2], w = q[3];
  const double gz = -(1.0 - 2.0 * (x * x + y * y));
  if (-gz < min_upright_cos_) {
    const double roll = std::atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)) * 180.0 / kPi;
    const double pitch = std::asin(std::clamp(2.0 * (w * y - z * x), -1.0, 1.0)) * 180.0 / kPi;
    fault_damping(std::string(where) + " tilt exceeded (roll=" +
      std::to_string(static_cast<int>(std::llround(roll))) + " deg, pitch=" +
      std::to_string(static_cast<int>(std::llround(pitch))) + " deg)");
    return false;
  }
  return true;
}

void MotionController::handle_user_action(double now)
{
  const int act = pending_action_.exchange(kActNone, std::memory_order_acq_rel);
  if (act == kActNone) {return;}

  // In RL mode A only starts the handoff from a completed stand.
  if (mode_ == "rl" && act == kActTogglePosture) {
    if (phase_ == Phase::StandHold) {
      phase_ = Phase::WaitingRl;
      input_unlocked_ = false;
      reset_rl_ = true;
      next_policy_time_ = now;
      min_valid_seq_ = req_seq_.load(std::memory_order_relaxed) + 1U;
      RCLCPP_INFO(get_node()->get_logger(), "A pressed -> waiting for first RL target");
    }
    return;
  }

  const bool want_lie = (act == kActTogglePosture || act == kActLie);
  const bool want_stand = (act == kActTogglePosture || act == kActStand);

  if (phase_ == Phase::StandHold && want_lie) {
    stand_->reset_lie(last_sent_);
    start_time_ = now;
    phase_ = Phase::LyingDown;
    RCLCPP_INFO(get_node()->get_logger(), "Starting %.2fs smooth lie-down", stand_->lie_duration());
  } else if (phase_ == Phase::Kinematic && want_lie) {
    kinematic_->request_stop();
    lie_after_exit_ = true;
    phase_ = Phase::ExitingKinematic;
  } else if ((phase_ == Phase::WaitingRl || phase_ == Phase::Handoff || phase_ == Phase::Rl) && want_lie) {
    input_unlocked_ = false;
    reset_rl_ = true;
    min_valid_seq_ = req_seq_.load(std::memory_order_relaxed) + 1U;
    stand_->reset_lie(last_sent_);
    start_time_ = now;
    phase_ = Phase::LyingDown;
    RCLCPP_INFO(get_node()->get_logger(), "Exiting RL -> starting %.2fs smooth lie-down", stand_->lie_duration());
  } else if (phase_ == Phase::LyingHold && want_stand) {
    stand_->reset_from_gains(joints_.position, last_sent_.p, last_sent_.d);
    start_time_ = now;
    phase_ = Phase::Standing;
    RCLCPP_INFO(get_node()->get_logger(), "Starting %.2fs smooth stand-up", stand_->duration());
  } else if (act == kActToggleKinematic && kinematic_) {
    if (phase_ == Phase::StandHold) {
      kinematic_->reset(last_sent_);
      lie_after_exit_ = false;
      phase_ = Phase::Kinematic;
      RCLCPP_INFO(get_node()->get_logger(), "Entered 1000 Hz kinematic gait mode");
    } else if (phase_ == Phase::Kinematic) {
      kinematic_->request_stop();
      lie_after_exit_ = false;
      phase_ = Phase::ExitingKinematic;
    }
  }
}

void MotionController::start_infer_worker()
{
  stop_infer_worker();
  req_seq_.store(0U, std::memory_order_relaxed);
  min_valid_seq_ = 1U;
  rl_req_buf_.publish(RlRequest{});
  rl_rep_buf_.publish(RlReply{});
  infer_stop_.store(false, std::memory_order_release);
  infer_thread_ = std::thread(&MotionController::infer_loop, this);
}

void MotionController::stop_infer_worker() noexcept
{
  infer_stop_.store(true, std::memory_order_release);
  infer_cv_.notify_all();
  if (infer_thread_.joinable()) {infer_thread_.join();}
}

void MotionController::infer_loop() noexcept
{
  std::uint64_t done_seq = 0U;
  while (!infer_stop_.load(std::memory_order_acquire)) {
    {
      std::unique_lock<std::mutex> lk(infer_wake_mtx_);
      infer_cv_.wait_for(lk, std::chrono::milliseconds{1}, [&] {
        return infer_stop_.load(std::memory_order_acquire) ||
               req_seq_.load(std::memory_order_acquire) != done_seq;
      });
    }
    if (infer_stop_.load(std::memory_order_acquire)) {break;}

    const auto & req = rl_req_buf_.latest();
    if (req.seq == 0U || req.seq == done_seq) {continue;}
    done_seq = req.seq;

    RlReply rep{};
    rep.seq = req.seq;
    try {
      if (req.reset) {rl_->reset();}
      rep.target = rl_->update(req.joints, req.body, req.velocity, req.input_locked);
      rep.policy_ms = rl_->policy_ms();
      rep.valid = true;
    } catch (...) {
      rep.failed = true;
    }
    rl_rep_buf_.publish(rep);
  }
}

controller_interface::return_type MotionController::update(
  const rclcpp::Time & time, const rclcpp::Duration & period)
{
  read_hardware_states();

  if (estop_flag_.exchange(false, std::memory_order_acq_rel)) {
    fault_damping("Emergency stop (estop_topic)");
  }

  const double now = time.seconds();
  if (phase_ == Phase::Waiting) {
    stand_->reset(joints_.position);
    start_time_ = now;
    last_time_ = now;
    phase_ = Phase::Standing;
    last_sent_ = stand_->command(0.0);
    write_hardware_commands(last_sent_);
    RCLCPP_INFO(get_node()->get_logger(), "Captured initial pose -> starting %.2fs stand-up", stand_->duration());
    return controller_interface::return_type::OK;
  }

  if (phase_ == Phase::Fault) {
    write_hardware_commands(last_sent_);
    return controller_interface::return_type::OK;
  }

  // Simulation paused (period == 0): hold current command without advancing trajectories
  if (period.nanoseconds() == 0) {
    write_hardware_commands(last_sent_);
    return controller_interface::return_type::OK;
  }

  if (now + 1.0e-3 < last_time_) {
    fault_damping("Control clock jumped backwards");
    write_hardware_commands(last_sent_);
    return controller_interface::return_type::OK;
  }
  const double dt = std::max(0.0, period.seconds());
  last_time_ = now;

  handle_user_action(now);
  if (phase_ != Phase::LyingHold) {
    if (!check_tilt_safe("Active motion")) {
      write_hardware_commands(last_sent_);
      return controller_interface::return_type::OK;
    }
  }

  const auto & vs = vel_buf_.latest();
  const bool vel_fresh = vs.stamp_ns > 0 &&
    static_cast<double>(steady_ns() - vs.stamp_ns) * 1.0e-9 <= input_timeout_;
  if (!vel_fresh) {input_unlocked_ = false;}

  VelocityCommand active_vel{};
  if (vel_fresh) {
    const bool is_zero = (vs.vel[0] == 0.0 && vs.vel[1] == 0.0 && vs.vel[2] == 0.0);
    if (phase_ == Phase::WaitingRl || phase_ == Phase::Handoff || phase_ == Phase::Rl) {
      if (is_zero) {input_unlocked_ = true;}
      if (input_unlocked_) {active_vel = vs.vel;}
    } else {
      active_vel = vs.vel;
    }
  }

  const bool imu_fresh = (body_.age_s <= imu_timeout_);

  if (phase_ == Phase::Standing) {
    const double elapsed = now - start_time_;
    last_sent_ = stand_->command(elapsed);
    if (elapsed >= stand_->duration()) {
      if (mode_ == "kinematic") {
        kinematic_->reset(last_sent_);
        lie_after_exit_ = false;
        phase_ = Phase::Kinematic;
        RCLCPP_INFO(get_node()->get_logger(), "Stand complete -> entered 1000 Hz kinematic mode");
      } else {
        phase_ = Phase::StandHold;
        RCLCPP_INFO(get_node()->get_logger(), "Stand complete -> holding stand%s",
          mode_ == "rl" ? " (press A to enter RL)" : "");
      }
    }
  } else if (phase_ == Phase::StandHold) {
    last_sent_ = stand_->command(stand_->duration());
  } else if (phase_ == Phase::LyingDown) {
    const double elapsed = now - start_time_;
    last_sent_ = stand_->lie_command(elapsed);
    if (elapsed >= stand_->lie_duration()) {
      phase_ = Phase::LyingHold;
      RCLCPP_INFO(get_node()->get_logger(), "Lie-down complete (Kp=0 pure damping)");
    }
  } else if (phase_ == Phase::LyingHold) {
    last_sent_ = stand_->lie_command(stand_->lie_duration());
  } else if (phase_ == Phase::Kinematic) {
    last_sent_ = kinematic_->update(dt, active_vel, body_, imu_fresh);
  } else if (phase_ == Phase::ExitingKinematic) {
    last_sent_ = kinematic_->update(dt, VelocityCommand{0, 0, 0}, body_, imu_fresh);
    if (kinematic_->is_stopped()) {
      if (lie_after_exit_) {
        lie_after_exit_ = false;
        stand_->reset_lie(last_sent_);
        start_time_ = now;
        phase_ = Phase::LyingDown;
      } else {
        exit_from_ = last_sent_;
        start_time_ = now;
        phase_ = Phase::BlendingToStand;
      }
    }
  } else if (phase_ == Phase::BlendingToStand) {
    const double blend = smoothstep((now - start_time_) / std::max(0.05, kinematic_->mode_blend_duration()));
    const JointCommand st = stand_->command(stand_->duration());
    for (std::size_t j = 0U; j < kJointCount; ++j) {
      last_sent_.position[j] = exit_from_.position[j] + blend * (st.position[j] - exit_from_.position[j]);
      last_sent_.p[j] = exit_from_.p[j] + blend * (st.p[j] - exit_from_.p[j]);
      last_sent_.d[j] = exit_from_.d[j] + blend * (st.d[j] - exit_from_.d[j]);
      last_sent_.torque_ff[j] = exit_from_.torque_ff[j] + blend * (st.torque_ff[j] - exit_from_.torque_ff[j]);
    }
    if (blend >= 1.0) {phase_ = Phase::StandHold;}
  }

  if (phase_ == Phase::WaitingRl || phase_ == Phase::Handoff || phase_ == Phase::Rl) {
    if (rl_rep_buf_.consume_latest()) {
      const auto & rep = rl_rep_buf_.latest();
      if (rep.failed) {
        fault_damping("Invalid RL input or inference exception");
      } else if (rep.valid && rep.seq >= min_valid_seq_) {
        policy_target_ = rep.target;
        last_policy_time_ = now;
        ++policy_updates_;
        max_policy_ms_ = std::max(max_policy_ms_, rep.policy_ms);
        if (phase_ == Phase::WaitingRl) {
          handoff_from_ = last_sent_;
          limiter_->reset(last_sent_.position);
          handoff_start_ = now;
          phase_ = Phase::Handoff;
          RCLCPP_INFO(get_node()->get_logger(), "Starting %.2fs smooth stand-to-RL handoff", handoff_time_);
        }
      }
    }

    if (phase_ != Phase::Fault && now >= next_policy_time_) {
      if (!imu_fresh) {
        if (phase_ != Phase::WaitingRl) {fault_damping("IMU timeout during RL");}
      } else {
        const auto seq = req_seq_.fetch_add(1U, std::memory_order_relaxed) + 1U;
        rl_req_buf_.publish(RlRequest{joints_, body_, active_vel, seq, reset_rl_, !input_unlocked_});
        reset_rl_ = false;
        req_seq_.store(seq, std::memory_order_release);
        infer_cv_.notify_one();
        const double pdt = rl_->contract().policy_period_s;
        next_policy_time_ += pdt;
        if (next_policy_time_ <= now) {next_policy_time_ = now + pdt;}
      }
    }

    if (phase_ == Phase::Handoff || phase_ == Phase::Rl) {
      if (!imu_fresh) {
        fault_damping("IMU feedback timeout");
      } else if (now - last_policy_time_ >= policy_output_timeout_) {
        fault_damping("RL policy output timeout");
      } else {
        const double blend = smoothstep((now - handoff_start_) / handoff_time_);
        Joints desired{};
        for (std::size_t j = 0U; j < kJointCount; ++j) {
          desired[j] = handoff_from_.position[j] + blend * (policy_target_[j] - handoff_from_.position[j]);
          last_sent_.p[j] = handoff_from_.p[j] + blend * (rl_kp_[j] - handoff_from_.p[j]);
          last_sent_.d[j] = handoff_from_.d[j] + blend * (rl_kd_[j] - handoff_from_.d[j]);
          last_sent_.torque_ff[j] = (1.0 - blend) * handoff_from_.torque_ff[j];
        }
        last_sent_.position = limiter_->apply(desired, dt);
        if (phase_ == Phase::Handoff && blend >= 1.0) {
          phase_ = Phase::Rl;
          RCLCPP_INFO(get_node()->get_logger(), "RL active (stand feedforward withdrawn)");
        }
      }
    }
  }

  write_hardware_commands(last_sent_);
  return controller_interface::return_type::OK;
}

}  // namespace dog_motion

PLUGINLIB_EXPORT_CLASS(dog_motion::MotionController, controller_interface::ControllerInterface)
