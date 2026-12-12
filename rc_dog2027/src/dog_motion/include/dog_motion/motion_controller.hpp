#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <controller_interface/controller_interface.hpp>
#include <rclcpp/subscription_base.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>

#include "description/hardware_common.hpp"
#include "dog_motion/kinematic_controller.hpp"
#include "dog_motion/motion_types.hpp"
#include "dog_motion/rl_controller.hpp"
#include "dog_motion/stand_controller.hpp"

namespace dog_motion
{

class MotionController final : public controller_interface::ControllerInterface
{
public:
  MotionController() = default;
  ~MotionController() override;

  controller_interface::CallbackReturn on_init() override;
  controller_interface::CallbackReturn on_configure(
    const rclcpp_lifecycle::State & previous_state) override;
  controller_interface::CallbackReturn on_activate(
    const rclcpp_lifecycle::State & previous_state) override;
  controller_interface::CallbackReturn on_deactivate(
    const rclcpp_lifecycle::State & previous_state) override;

  controller_interface::InterfaceConfiguration command_interface_configuration() const override;
  controller_interface::InterfaceConfiguration state_interface_configuration() const override;

  controller_interface::return_type update(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  enum class Phase
  {
    Waiting, Standing, StandHold, LyingDown, LyingHold,
    Kinematic, ExitingKinematic, BlendingToStand,
    WaitingRl, Handoff, Rl, Fault
  };

  enum ActionCode : int
  {
    kActNone = 0,
    kActTogglePosture = 1,
    kActStand = 2,
    kActLie = 3,
    kActToggleKinematic = 4
  };

  struct VelSample
  {
    VelocityCommand vel{};
    std::int64_t stamp_ns{0};
  };

  struct RlRequest
  {
    JointFeedback joints{};
    BodyState body{};
    VelocityCommand velocity{};
    std::uint64_t seq{0U};
    bool reset{false};
    bool input_locked{true};
  };

  struct RlReply
  {
    Joints target{};
    double policy_ms{0.0};
    std::uint64_t seq{0U};
    bool valid{false};
    bool failed{false};
  };

  static std::int64_t steady_ns() noexcept;
  void read_hardware_states() noexcept;
  void write_hardware_commands(const JointCommand & cmd) noexcept;
  void fault_damping(const std::string & reason);
  bool check_tilt_safe(const char * where);
  void handle_user_action(double now);
  void start_infer_worker();
  void stop_infer_worker() noexcept;
  void infer_loop() noexcept;

  std::string mode_{"rl"};
  StandConfig stand_cfg_{};
  std::unique_ptr<StandController> stand_;
  std::unique_ptr<KinematicController> kinematic_;
  std::unique_ptr<RlController> rl_;
  std::unique_ptr<TargetLimiter> limiter_;

  double handoff_time_{0.4};
  double imu_timeout_{0.2};
  double policy_output_timeout_{0.15};
  double input_timeout_{0.25};
  double max_tilt_deg_{60.0};
  double min_upright_cos_{0.5};
  double fault_damping_kd_{1.8};
  Joints rl_kp_{}, rl_kd_{};

  std::array<std::array<hardware_interface::LoanedCommandInterface *, 4>, kJointCount> cmd_ptrs_{};
  std::array<std::array<hardware_interface::LoanedStateInterface *, 3>, kJointCount> jstate_ptrs_{};
  std::array<hardware_interface::LoanedStateInterface *, dog_hw::kImuStateCount> imu_ptrs_{};

  Phase phase_{Phase::Waiting};
  JointFeedback joints_{};
  BodyState body_{};
  JointCommand last_sent_{}, handoff_from_{}, exit_from_{};
  Joints policy_target_{};

  bool lie_after_exit_{false};
  bool input_unlocked_{false};
  bool reset_rl_{true};
  double start_time_{0.0};
  double last_time_{0.0};
  double next_policy_time_{0.0};
  double handoff_start_{0.0};
  double last_policy_time_{0.0};
  double max_policy_ms_{0.0};
  std::uint64_t policy_updates_{0U};

  dog_hw::TripleBuffer<VelSample> vel_buf_{};
  std::atomic<int> pending_action_{kActNone};
  std::atomic<bool> estop_flag_{false};

  dog_hw::TripleBuffer<RlRequest> rl_req_buf_{};
  dog_hw::TripleBuffer<RlReply> rl_rep_buf_{};
  std::atomic<std::uint64_t> req_seq_{0U};
  std::uint64_t min_valid_seq_{1U};
  std::atomic<bool> infer_stop_{false};
  std::mutex infer_wake_mtx_;
  std::condition_variable infer_cv_;
  std::thread infer_thread_;

  rclcpp::SubscriptionBase::SharedPtr vel_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr posture_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr estop_sub_;
};

}  // namespace dog_motion
