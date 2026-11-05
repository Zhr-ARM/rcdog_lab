#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <geometry_msgs/msg/twist.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include "dog_control/msg/joint_command_array.hpp"
#include "dog_motion/rl_controller.hpp"
#include "dog_motion/stand_controller.hpp"

namespace dog_motion
{
using Steady = std::chrono::steady_clock;
class MotionNode : public rclcpp::Node
{
public:
  MotionNode() : Node("motion_node")
  {
    mode_ = declare_parameter<std::string>("mode", "stand");
    if (mode_ != "stand" && mode_ != "rl") {throw std::invalid_argument("mode 只支持 stand 或 rl");}
    const auto names = declare_parameter<std::vector<std::string>>(
      "joints", {kJointNames.begin(), kJointNames.end()});
    if (names != std::vector<std::string>(kJointNames.begin(), kJointNames.end())) {
      throw std::invalid_argument("joints 顺序必须与 dog_control 的十二关节按腿顺序一致");
    }
    auto array_parameter = [&](const std::string & name, const std::vector<double> & defaults) {
        const auto values = declare_parameter<std::vector<double>>(name, defaults);
        if (values.size() != kJointCount) {throw std::invalid_argument(name + " 必须有12项");}
        Joints result{}; std::copy(values.begin(), values.end(), result.begin()); return result;
      };
    std::vector<double> default_position;
    for (int i = 0; i < 4; ++i) {
      default_position.insert(default_position.end(), {0.0, -2.11744715, 1.45661824});
    }
    stand_config_.position = array_parameter("stand_position", default_position);
    stand_config_.p = array_parameter("p", std::vector<double>(12, 30.0));
    stand_config_.d = array_parameter("d", std::vector<double>(12, 1.0));
    stand_config_.rise_torque_ff = array_parameter("rise_torque_ff",
      {0,-4,0, 0,-4,0, 0,-4,0, 0,-4,0});
    stand_config_.torque_ff = array_parameter("torque_ff",
      {-2.7,.4,3.6, 2.7,.4,3.6, -2.9,.4,3.8, 2.9,.4,3.8});
    stand_config_.hold_time = declare_parameter<double>("hold_time", .5);
    stand_config_.transition_time = declare_parameter<double>("transition_time", 2.5);
    stand_config_.feedforward_transition_time = declare_parameter<double>("feedforward_transition_time", 1.0);
    stand_ = std::make_unique<StandController>(stand_config_);
    command_rate_ = declare_parameter<double>("command_rate", 200.0);
    handoff_time_ = declare_parameter<double>("handoff_time", .4);
    joint_timeout_ = declare_parameter<double>("joint_timeout", .2);
    imu_timeout_ = declare_parameter<double>("imu_timeout", .2);
    depth_timeout_ = declare_parameter<double>("depth_timeout", .5);
    input_timeout_ = declare_parameter<double>("input_timeout", .25);
    if (command_rate_ <= 0 || handoff_time_ <= 0 || joint_timeout_ <= 0 ||
      imu_timeout_ <= 0 || depth_timeout_ <= 0 || input_timeout_ <= 0)
    {throw std::invalid_argument("发送频率、交接时间和超时参数必须为正");}
    const auto model_dir = declare_parameter<std::string>("model_dir", "");
    const int threads = declare_parameter<int>("inference_threads", 2);
    if (mode_ == "rl") {
      rl_ = std::make_unique<RlController>(model_dir, threads);
      const auto & c = rl_->contract();
      for (std::size_t j = 0; j < kJointCount; ++j) {
        if (stand_config_.position[j] != c.defaults[j] ||
          stand_config_.p[j] != c.p[j] || stand_config_.d[j] != c.d[j])
        {throw std::invalid_argument("站立位置/P/D 与当前模型发布契约不一致");}
      }
      limiter_ = std::make_unique<TargetLimiter>(c);
      // 第一次 ORT 优化/分配在起立之前完成，随后清空模型历史，不占用命令发送线程。
      DepthFrame blank; blank.fill(2.0F);
      JointFeedback warmup_joints; warmup_joints.position = c.defaults;
      rl_->update(warmup_joints, BodyState{}, VelocityCommand{}, blank);
      RCLCPP_INFO(get_logger(), "模型 %s 已验证并预热，policy %.2f ms / estimator %.2f ms",
        c.release_id.c_str(), rl_->policy_ms(), rl_->estimator_ms());
      rl_->reset();
    }
    const auto state_topic = declare_parameter<std::string>("state_topic", "/joint_command_controller/states");
    const auto command_topic = declare_parameter<std::string>("command_topic", "/joint_command_controller/commands");
    const auto velocity_topic = declare_parameter<std::string>("velocity_topic", "/cmd_vel");
    const auto imu_topic = declare_parameter<std::string>("imu_topic", "/imu/data");
    const auto depth_topic = declare_parameter<std::string>("depth_topic", "/lidar/range_image");
    imu_frame_ = declare_parameter<std::string>("imu_frame", "base_link");
    lidar_frame_ = declare_parameter<std::string>("lidar_frame", "odin1");
    publisher_ = create_publisher<dog_control::msg::JointCommandArray>(command_topic, rclcpp::QoS(1).reliable());
    joint_sub_ = create_subscription<sensor_msgs::msg::JointState>(state_topic, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::JointState::ConstSharedPtr m) {receive_joints(*m);});
    if (mode_ == "rl") {
      imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(imu_topic, rclcpp::SensorDataQoS(),
        [this](sensor_msgs::msg::Imu::ConstSharedPtr m) {receive_imu(*m);});
      depth_sub_ = create_subscription<sensor_msgs::msg::Image>(depth_topic, rclcpp::SensorDataQoS(),
        [this](sensor_msgs::msg::Image::ConstSharedPtr m) {receive_depth(*m);});
      velocity_sub_ = create_subscription<geometry_msgs::msg::Twist>(velocity_topic, rclcpp::QoS(1),
        [this](geometry_msgs::msg::Twist::ConstSharedPtr m) {
          std::lock_guard<std::mutex> lock(mutex_);
          const auto received_at = Steady::now();
          if (input_received_ && std::chrono::duration<double>(received_at - input_time_).count() > input_timeout_) {
            input_unlocked_ = false;
          }
          input_time_ = received_at; input_received_ = true;
          const bool zero = m->linear.x == 0.0 && m->linear.y == 0.0 && m->angular.z == 0.0;
          // 切入 RL 后先收到零命令，再允许新的运动输入，防止起立期间积累按键。
          if (phase_ == Phase::WaitingRl || phase_ == Phase::Handoff || phase_ == Phase::Rl) {
            if (zero) {input_unlocked_ = true;}
            velocity_ = input_unlocked_ ? VelocityCommand{m->linear.x, m->linear.y, m->angular.z} :
              VelocityCommand{};
          }
        });
      inference_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
      // 独立回调组/执行线程：ONNX 推理不会持有数据锁或阻塞 200 Hz 命令发送。
      inference_timer_ = create_wall_timer(std::chrono::milliseconds(2),
        [this]() {infer();}, inference_group_);
    }
    command_timer_ = create_wall_timer(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(1.0 / command_rate_)), [this]() {send_command();});
    RCLCPP_INFO(get_logger(), "mode=%s，等待十二关节反馈后起立 %.2f 个仿真秒；命令 %.0f Hz",
      mode_.c_str(), stand_->duration(), command_rate_);
  }
  ~MotionNode() override
  {
    RCLCPP_INFO(get_logger(), "动作统计: 已发送 %lu 帧，策略 %lu 次，感知 %lu 次，最大推理 %.2f/%.2f ms",
      static_cast<unsigned long>(commands_), static_cast<unsigned long>(policy_updates_),
      static_cast<unsigned long>(estimator_updates_), max_policy_ms_, max_estimator_ms_);
  }
private:
  enum class Phase {Waiting, Standing, WaitingRl, Handoff, Rl, Fault};
  void receive_joints(const sensor_msgs::msg::JointState & m)
  {
    if (m.name.size() != 12 || m.position.size() != 12 || m.velocity.size() != 12 || m.effort.size() != 12) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "关节反馈数组长度错误，忽略此帧"); return;
    }
    JointFeedback value; std::array<bool, 12> seen{};
    for (std::size_t i = 0; i < 12; ++i) {
      const auto it = std::find(kJointNames.begin(), kJointNames.end(), m.name[i]);
      if (it == kJointNames.end()) {return;}
      const auto r = static_cast<std::size_t>(it - kJointNames.begin());
      if (seen[r]) {return;} seen[r] = true;
      value.position[r] = m.position[i]; value.velocity[r] = m.velocity[i]; value.effort[r] = m.effort[i];
    }
    std::lock_guard<std::mutex> lock(mutex_);
    joints_ = value; joint_stamp_ = rclcpp::Time(m.header.stamp).seconds(); joints_received_ = true;
  }
  void receive_imu(const sensor_msgs::msg::Imu & m)
  {
    if (m.header.frame_id != imu_frame_ || m.orientation_covariance[0] == -1.0 ||
      m.angular_velocity_covariance[0] == -1.0)
    {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "IMU 坐标系不匹配或缺少姿态/角速度"); return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    body_.orientation_xyzw = {m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w};
    body_.angular_velocity = {m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z};
    imu_stamp_ = rclcpp::Time(m.header.stamp).seconds(); imu_received_ = true;
  }
  void receive_depth(const sensor_msgs::msg::Image & m)
  {
    if (m.header.frame_id != lidar_frame_ || m.encoding != "32FC1" || m.height != 25 || m.width != 60 ||
      m.step < m.width * sizeof(float) || m.data.size() < static_cast<std::size_t>(m.step) * m.height)
    {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "距离图类型/形状/坐标系/步长错误，忽略此帧"); return;
    }
    DepthFrame frame{};
    const uint16_t endian_probe = 1;
    const bool host_big = *reinterpret_cast<const uint8_t *>(&endian_probe) == 0;
    for (std::size_t row = 0; row < 25; ++row) {
      for (std::size_t col = 0; col < 60; ++col) {
        uint32_t bits; std::memcpy(&bits, m.data.data() + row * m.step + col * 4, 4);
        if (host_big != static_cast<bool>(m.is_bigendian)) {
          bits = ((bits & 0xffU) << 24) | ((bits & 0xff00U) << 8) |
            ((bits & 0xff0000U) >> 8) | ((bits & 0xff000000U) >> 24);
        }
        std::memcpy(&frame[row * 60 + col], &bits, 4);
      }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    depth_ = frame; depth_stamp_ = rclcpp::Time(m.header.stamp).seconds(); depth_received_ = true;
  }
  bool joint_fresh(double time) const {return joints_received_ && time - joint_stamp_ <= joint_timeout_;}
  bool sensors_ready(double time) const
  {
    return joint_fresh(time) && imu_received_ && depth_received_ &&
      time - imu_stamp_ <= imu_timeout_ && time - depth_stamp_ <= depth_timeout_;
  }
  void fault(const std::string & reason)
  {
    if (phase_ == Phase::Fault) {return;}
    phase_ = Phase::Fault;
    // last_sent_ 就是最后实际发出的目标。故障后不再运行 limiter，取消旧目标的后续变化。
    RCLCPP_ERROR(get_logger(), "停止 RL 目标更新并保持最后已发送位置/P/D/前馈: %s", reason.c_str());
  }
  void send_command()
  {
    const double now = get_clock()->now().seconds();
    std::lock_guard<std::mutex> lock(mutex_);
    if (phase_ == Phase::Waiting) {
      if (!joint_fresh(now) || publisher_->get_subscription_count() == 0) {return;}
      stand_->reset(joints_.position); start_time_ = now; last_command_time_ = now;
      phase_ = Phase::Standing;
      RCLCPP_INFO(get_logger(), "捕获一次起始关节姿态，开始四秒起立；不调用 SDK reset");
    }
    if (now < last_command_time_) {fault("仿真时间回退，请重新启动本次部署");}
    const double dt = std::max(0.0, now - last_command_time_);
    // wall timer 仍会运行，但暂停仿真时不推进站立、交接和关节目标限速。
    if (phase_ != Phase::Fault && (dt > 0.0 || !sent_)) {
      if (!joint_fresh(now)) {fault("关节反馈超时");}
      if (phase_ == Phase::Standing) {
        last_sent_ = stand_->command(now - start_time_);
        if (mode_ == "rl" && now - start_time_ >= stand_->duration()) {
          phase_ = Phase::WaitingRl;
          // 此门禁只管运动输入，不阻止无键盘的 headless 零速度推理。
          input_unlocked_ = false;
          velocity_.fill(0);
          next_policy_time_ = now; reset_inference_ = true;
          RCLCPP_INFO(get_logger(), "起立完成，等待 IMU/雷达和首个策略目标；请松开按键后重新按下");
        }
      }
      if (phase_ == Phase::Handoff || phase_ == Phase::Rl) {
        if (!sensors_ready(now)) {fault("关节、IMU 或雷达数据持续超时");}
        if (phase_ != Phase::Fault) {
          const double blend = smoothstep((now - handoff_start_) / handoff_time_);
          Joints desired{};
          for (std::size_t j = 0; j < 12; ++j) {
            desired[j] = handoff_from_.position[j] + blend *
              (policy_target_[j] - handoff_from_.position[j]);
            last_sent_.p[j] = rl_->contract().p[j]; last_sent_.d[j] = rl_->contract().d[j];
            last_sent_.torque_ff[j] = (1.0 - blend) * handoff_from_.torque_ff[j];
          }
          last_sent_.position = limiter_->apply(desired, dt);
          if (phase_ == Phase::Handoff && blend >= 1.0) {
            phase_ = Phase::Rl; RCLCPP_INFO(get_logger(), "已进入 RL，站立额外前馈已退出");
          }
        }
      }
      last_command_time_ = now;
    }
    dog_control::msg::JointCommandArray output;
    output.position = last_sent_.position; output.p = last_sent_.p;
    output.d = last_sent_.d; output.torque_ff = last_sent_.torque_ff;
    publisher_->publish(output); sent_ = true; ++commands_;
  }
  void infer()
  {
    JointFeedback joints; BodyState body; DepthFrame depth; VelocityCommand velocity{};
    double time; bool reset = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (phase_ != Phase::WaitingRl && phase_ != Phase::Handoff && phase_ != Phase::Rl) {return;}
      time = get_clock()->now().seconds();
      if (time < next_policy_time_) {return;}
      if (!sensors_ready(time)) {
        if (phase_ != Phase::WaitingRl) {fault("策略更新时必要传感反馈超时");}
        return;
      }
      joints = joints_; body = body_; depth = depth_; reset = reset_inference_;
      reset_inference_ = false;
      const bool input_fresh = input_received_ &&
        std::chrono::duration<double>(Steady::now() - input_time_).count() <= input_timeout_;
      if (!input_fresh) {input_unlocked_ = false;}
      if (input_unlocked_ && input_fresh) {velocity = velocity_;}
      // 超时后只使用真实最新反馈计算一次，不补造过去的十帧观测。
      next_policy_time_ += .02;
      if (next_policy_time_ <= time) {next_policy_time_ = time + .02;}
    }
    try {
      if (reset) {rl_->reset();}
      const auto target = rl_->update(joints, body, velocity, depth);
      std::lock_guard<std::mutex> lock(mutex_);
      if (phase_ == Phase::Fault) {return;}
      policy_target_ = target; ++policy_updates_;
      if ((policy_updates_ - 1) % 5 == 0) {++estimator_updates_;}
      max_policy_ms_ = std::max(max_policy_ms_, rl_->policy_ms());
      max_estimator_ms_ = std::max(max_estimator_ms_, rl_->estimator_ms());
      if (phase_ == Phase::WaitingRl) {
        handoff_from_ = last_sent_;
        // 这是连续命令源交接，不是训练 episode 重生；从最后已发目标开始才能避免跟踪误差变成跳变。
        // 本体观测仍使用实测关节位置，SDK 与机器人实际状态均不重置。
        limiter_->reset(last_sent_.position);
        handoff_start_ = get_clock()->now().seconds(); phase_ = Phase::Handoff;
        RCLCPP_INFO(get_logger(), "开始 %.2f 秒站立到 RL 交接，P/D 保持不变，前馈平滑归零", handoff_time_);
      }
      if (rl_->policy_ms() > 20.0 || rl_->estimator_ms() > 100.0) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
          "推理耗时偏高: policy %.2f ms，estimator %.2f ms", rl_->policy_ms(), rl_->estimator_ms());
      }
    } catch (const std::exception & error) {
      std::lock_guard<std::mutex> lock(mutex_); fault(error.what());
    }
  }
  std::string mode_, imu_frame_, lidar_frame_;
  std::mutex mutex_;
  StandConfig stand_config_;
  std::unique_ptr<StandController> stand_;
  std::unique_ptr<RlController> rl_;
  std::unique_ptr<TargetLimiter> limiter_;
  Phase phase_{Phase::Waiting};
  JointFeedback joints_; BodyState body_; DepthFrame depth_{}; VelocityCommand velocity_{};
  JointCommand last_sent_, handoff_from_; Joints policy_target_{};
  bool joints_received_{false}, imu_received_{false}, depth_received_{false};
  bool input_received_{false}, input_unlocked_{false}, reset_inference_{true}, sent_{false};
  double joint_stamp_{0}, imu_stamp_{0}, depth_stamp_{0}, start_time_{0};
  double last_command_time_{0}, next_policy_time_{0}, handoff_start_{0};
  double command_rate_{200}, handoff_time_{.4}, joint_timeout_{.2}, imu_timeout_{.2};
  double depth_timeout_{.5}, input_timeout_{.25}, max_policy_ms_{0}, max_estimator_ms_{0};
  uint64_t commands_{0}, policy_updates_{0}, estimator_updates_{0};
  Steady::time_point input_time_{};
  rclcpp::Publisher<dog_control::msg::JointCommandArray>::SharedPtr publisher_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr velocity_sub_;
  rclcpp::CallbackGroup::SharedPtr inference_group_;
  rclcpp::TimerBase::SharedPtr command_timer_, inference_timer_;
};
}
int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    auto node = std::make_shared<dog_motion::MotionNode>();
    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 3);
    executor.add_node(node); executor.spin(); executor.remove_node(node);
  } catch (const std::exception & error) {
    RCLCPP_ERROR(rclcpp::get_logger("motion_node"), "%s", error.what());
    rclcpp::shutdown(); return 1;
  }
  rclcpp::shutdown(); return 0;
}
