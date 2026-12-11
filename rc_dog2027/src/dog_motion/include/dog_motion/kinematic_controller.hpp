#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "dog_motion/leg_kinematics.hpp"
#include "dog_motion/motion_types.hpp"

namespace dog_motion
{

struct ImuStabilizerConfig
{
  bool enabled{true};
  std::array<double, 2> reference_rp{0.0, 0.0};
  std::array<double, 2> kp_rp{0.55, 0.55};
  std::array<double, 2> kd_rp{0.035, 0.035};
  std::array<double, 2> place_gain_rp{0.05, 0.05};
  double angle_filter_tau{0.02};
  double rate_filter_tau{0.03};
  double swing_compensation_scale{0.35};
  double max_z_offset{0.05};
  double max_xy_offset{0.035};
  double yaw_rate_kp{0.45};
  double max_yaw_rate_correction{0.35};
};

struct KinematicConfig
{
  double frequency_hz{1.55};
  double max_frequency_hz{1.90};
  double duty_factor{0.62};
  double swing_height{0.11};
  double swing_rise_fraction{0.38};
  double swing_velocity_match{0.15};
  double stance_arch_depth{0.0};

  VelocityCommand command_limit{0.50, 0.50, 0.80};
  VelocityCommand command_acceleration_limit{1.80, 1.50, 2.50};
  double command_filter_window{0.08};
  double velocity_deadband{0.01};

  std::array<double, 4> phase_offsets{0.0, 0.5, 0.5, 0.0};
  Joints nominal_foot_offset{0, 0, 0.0175, 0, 0, 0.0175, 0, 0, 0.0175, 0, 0, 0.0175};
  double max_half_stride_x{0.145};
  double max_half_stride_y{0.115};

  double mode_blend_duration{0.25};
  double gain_blend_duration{0.06};
  bool step_in_place{false};

  Vec3 stance_kp{55.0, 55.0, 82.0};
  Vec3 stance_kd{2.3, 1.6, 2.3};
  Vec3 swing_kp{32.0, 32.0, 50.0};
  Vec3 swing_kd{1.2, 1.1, 1.4};
  Vec3 hold_kp{45.0, 45.0, 45.0};
  Vec3 hold_kd{1.5, 1.5, 1.5};

  Joints stance_torque_ff{
    -4.644, 0.688, 6.192,  4.644, 0.688, 6.192,
    -4.988, 0.688, 6.536,  4.988, 0.688, 6.536};
  Joints hold_torque_ff{
    -2.7, 0.4, 3.6,  2.7, 0.4, 3.6,
    -2.9, 0.4, 3.8,  2.9, 0.4, 3.8};
  Joints swing_torque_ff{};

  ImuStabilizerConfig imu{};
};

class KinematicController
{
public:
  static constexpr std::size_t kMaxFilterSamples = 256U;

  KinematicController(const KinematicConfig & config, const Joints & stand_position);

  void reset(const JointCommand & from_command) noexcept;
  void request_stop() noexcept {stop_requested_ = true;}
  bool is_stopped() const noexcept;
  double mode_blend_duration() const noexcept {return config_.mode_blend_duration;}

  JointCommand update(
    double dt, const VelocityCommand & raw_command,
    const BodyState & body, bool imu_valid) noexcept;

private:
  enum class State {Hold, Walking, Stopping};

  void compute_all_stance_windows();
  double leg_phase(std::size_t leg, double gait_phase) const noexcept;
  double stance_weight(double leg_ph, double freq) const noexcept;
  bool in_all_stance(double gait_phase) const noexcept;
  bool crossed_all_stance_midpoint(double prev_phase, double next_phase) const noexcept;
  VelocityCommand filter_command(double dt, const VelocityCommand & raw_command) noexcept;
  void update_imu_filter(double dt, const BodyState & body, bool imu_valid) noexcept;

  KinematicConfig config_;
  std::array<Vec3, 4> nominal_feet_{};
  std::array<Vec3, 4> nominal_joints_{};
  std::vector<double> all_stance_midpoints_;
  double starting_phase_{0.0};

  State state_{State::Hold};
  bool stop_requested_{false};
  double phase_{0.0};
  double enter_elapsed_{0.0};
  double walk_gain_blend_{0.0};
  JointCommand enter_from_{};

  VelocityCommand accel_vel_{};
  std::array<VelocityCommand, kMaxFilterSamples> filter_ring_{};
  std::size_t filter_window_{0U};
  std::size_t filter_head_{0U};
  std::size_t filter_count_{0U};
  VelocityCommand filter_sum_{};

  double imu_weight_{0.0};
  double roll_filt_{0.0}, pitch_filt_{0.0};
  double wx_filt_{0.0}, wy_filt_{0.0}, wz_filt_{0.0};
};

}  // namespace dog_motion
