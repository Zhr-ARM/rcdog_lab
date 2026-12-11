#include "dog_motion/kinematic_controller.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dog_motion
{
namespace
{
constexpr double kPi = 3.14159265358979323846;

double wrap_phase(double phase) noexcept
{
  const double w = phase - std::floor(phase);
  return w >= 1.0 ? 0.0 : w;
}

bool phase_crossed(double prev, double next, double target) noexcept
{
  return next >= prev ? (prev < target && target <= next) : (prev < target || target <= next);
}

double swing_vertical_profile(double u, double rise_frac) noexcept
{
  if (u <= 0.0 || u >= 1.0) {return 0.0;}
  if (u < rise_frac) {return smoothstep(u / rise_frac);}
  if (u <= 1.0 - rise_frac) {return 1.0;}
  return 1.0 - smoothstep((u - (1.0 - rise_frac)) / rise_frac);
}

double swing_horizontal_profile(double u, double duty, double vel_match) noexcept
{
  const double s = smoothstep(u);
  const double slope = -vel_match * (1.0 - duty) / duty;
  return -0.5 + s + slope * (u - s);
}

double norm_inf(const VelocityCommand & v) noexcept
{
  return std::max({std::abs(v[0]), std::abs(v[1]), std::abs(v[2])});
}

double ema_alpha(double dt, double tau) noexcept
{
  if (dt <= 0.0) {return 0.0;}
  return tau <= 1.0e-6 ? 1.0 : (dt / (tau + dt));
}

void quat_to_rp(const std::array<double, 4> & q, double & roll, double & pitch) noexcept
{
  const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (!std::isfinite(n) || n < 1.0e-6) {roll = pitch = 0.0; return;}
  const double x = q[0] / n, y = q[1] / n, z = q[2] / n, w = q[3] / n;
  roll = std::atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y));
  pitch = std::asin(std::clamp(2.0 * (w * y - z * x), -1.0, 1.0));
}
}  // namespace

KinematicController::KinematicController(const KinematicConfig & config, const Joints & stand_position)
: config_(config)
{
  if (config_.frequency_hz <= 0.0 || config_.frequency_hz > 2.0 ||
    config_.max_frequency_hz < config_.frequency_hz || config_.max_frequency_hz > 2.0 ||
    config_.duty_factor <= 0.5 || config_.duty_factor >= 1.0 ||
    config_.swing_height < 0.0 || config_.swing_rise_fraction <= 0.05 ||
    config_.swing_rise_fraction > 0.5)
  {
    throw std::invalid_argument("Invalid KinematicConfig gait parameters");
  }
  for (std::size_t leg = 0U; leg < 4U; ++leg) {
    const Vec3 sq{stand_position[3 * leg], stand_position[3 * leg + 1], stand_position[3 * leg + 2]};
    const Vec3 bf = LegKinematics::forward_kinematics(leg, sq);
    nominal_feet_[leg] = {
      bf[0] + config_.nominal_foot_offset[3 * leg + 0],
      bf[1] + config_.nominal_foot_offset[3 * leg + 1],
      bf[2] + config_.nominal_foot_offset[3 * leg + 2]};
    nominal_joints_[leg] = LegKinematics::inverse_kinematics(leg, nominal_feet_[leg]);
  }
  compute_all_stance_windows();
}

void KinematicController::compute_all_stance_windows()
{
  std::vector<double> bounds{0.0};
  for (double off : config_.phase_offsets) {
    bounds.push_back(wrap_phase(-off));
    bounds.push_back(wrap_phase(config_.duty_factor - off));
  }
  std::sort(bounds.begin(), bounds.end());
  bounds.erase(std::unique(bounds.begin(), bounds.end(),
    [](double a, double b) {return std::abs(a - b) < 1.0e-9;}), bounds.end());

  all_stance_midpoints_.clear();
  double best = -1.0;
  for (std::size_t i = 0U; i < bounds.size(); ++i) {
    const double s = bounds[i];
    const double f = (i + 1U < bounds.size()) ? bounds[i + 1U] : 1.0;
    const double mid = 0.5 * (s + f);
    if (in_all_stance(mid)) {
      all_stance_midpoints_.push_back(mid);
      if (f - s > best) {best = f - s; starting_phase_ = mid;}
    }
  }
  if (all_stance_midpoints_.empty()) {
    starting_phase_ = 0.0;
    all_stance_midpoints_.push_back(0.0);
  }
}

double KinematicController::leg_phase(std::size_t leg, double gp) const noexcept
{
  return wrap_phase(gp + config_.phase_offsets[leg]);
}

bool KinematicController::in_all_stance(double gp) const noexcept
{
  for (std::size_t leg = 0U; leg < 4U; ++leg) {
    if (leg_phase(leg, gp) >= config_.duty_factor) {return false;}
  }
  return true;
}

bool KinematicController::crossed_all_stance_midpoint(double prev, double next) const noexcept
{
  for (double mid : all_stance_midpoints_) {
    if (phase_crossed(prev, next, mid)) {return true;}
  }
  return false;
}

double KinematicController::stance_weight(double leg_ph, double freq) const noexcept
{
  const double overlap = std::min(config_.duty_factor - 0.5, 0.5);
  const double width = (config_.gain_blend_duration > 0.0) ?
    std::clamp(config_.gain_blend_duration * freq, 1.0e-4, overlap) : overlap;
  const double rs = 0.5 * (overlap - width), re = rs + width;
  const double fs = 0.5 + rs, fe = fs + width;
  if (leg_ph < rs) {return 0.0;}
  if (leg_ph < re) {return smoothstep((leg_ph - rs) / width);}
  if (leg_ph < fs) {return 1.0;}
  if (leg_ph < fe) {return 1.0 - smoothstep((leg_ph - fs) / width);}
  return 0.0;
}

void KinematicController::reset(const JointCommand & from) noexcept
{
  state_ = State::Hold;
  stop_requested_ = false;
  phase_ = starting_phase_;
  enter_elapsed_ = 0.0;
  walk_gain_blend_ = 0.0;
  enter_from_ = from;
  accel_vel_.fill(0.0);
  filter_window_ = 0U;
  filter_head_ = 0U;
  filter_count_ = 0U;
  filter_sum_.fill(0.0);
  imu_weight_ = 0.0;
  roll_filt_ = pitch_filt_ = wx_filt_ = wy_filt_ = wz_filt_ = 0.0;
}

bool KinematicController::is_stopped() const noexcept
{
  return stop_requested_ && state_ == State::Hold && walk_gain_blend_ <= 1.0e-6;
}

void KinematicController::update_imu_filter(double dt, const BodyState & body, bool imu_valid) noexcept
{
  const bool use = config_.imu.enabled && imu_valid;
  if (dt > 0.0) {
    const double step = dt / 0.20;
    imu_weight_ = use ? std::min(1.0, imu_weight_ + step) : std::max(0.0, imu_weight_ - step);
  }
  if (!use) {return;}
  double r = 0.0, p = 0.0;
  quat_to_rp(body.orientation_xyzw, r, p);
  const double wx = std::isfinite(body.angular_velocity[0]) ? body.angular_velocity[0] : 0.0;
  const double wy = std::isfinite(body.angular_velocity[1]) ? body.angular_velocity[1] : 0.0;
  const double wz = std::isfinite(body.angular_velocity[2]) ? body.angular_velocity[2] : 0.0;
  const double aa = ema_alpha(dt, config_.imu.angle_filter_tau);
  const double ar = ema_alpha(dt, config_.imu.rate_filter_tau);
  roll_filt_ += aa * (r - roll_filt_);
  pitch_filt_ += aa * (p - pitch_filt_);
  wx_filt_ += ar * (wx - wx_filt_);
  wy_filt_ += ar * (wy - wy_filt_);
  wz_filt_ += ar * (wz - wz_filt_);
}

VelocityCommand KinematicController::filter_command(
  double dt, const VelocityCommand & raw) noexcept
{
  VelocityCommand target{};
  if (!stop_requested_) {
    for (std::size_t i = 0U; i < 3U; ++i) {
      const double lim = std::abs(config_.command_limit[i]);
      const double v = std::clamp(raw[i], -lim, lim);
      target[i] = std::abs(v) < config_.velocity_deadband ? 0.0 : v;
    }
  }
  if (dt > 0.0) {
    for (std::size_t i = 0U; i < 3U; ++i) {
      const double step = std::max(0.0, config_.command_acceleration_limit[i]) * dt;
      accel_vel_[i] += std::clamp(target[i] - accel_vel_[i], -step, step);
    }
  }
  if (config_.command_filter_window <= 0.0 || dt <= 0.0) {return accel_vel_;}

  const auto win = std::clamp<std::size_t>(
    static_cast<std::size_t>(std::llround(config_.command_filter_window / dt)),
    1U, kMaxFilterSamples);
  if (filter_window_ != win) {
    filter_window_ = win;
    for (std::size_t k = 0U; k < win; ++k) {filter_ring_[k] = accel_vel_;}
    filter_head_ = 0U;
    filter_count_ = win;
    for (std::size_t i = 0U; i < 3U; ++i) {
      filter_sum_[i] = accel_vel_[i] * static_cast<double>(win);
    }
    return accel_vel_;
  }

  if (filter_count_ == win) {
    for (std::size_t i = 0U; i < 3U; ++i) {filter_sum_[i] -= filter_ring_[filter_head_][i];}
  } else {
    ++filter_count_;
  }
  filter_ring_[filter_head_] = accel_vel_;
  for (std::size_t i = 0U; i < 3U; ++i) {filter_sum_[i] += accel_vel_[i];}
  filter_head_ = (filter_head_ + 1U) % win;

  VelocityCommand out{};
  const double inv = 1.0 / static_cast<double>(filter_count_);
  for (std::size_t i = 0U; i < 3U; ++i) {
    out[i] = filter_sum_[i] * inv;
    if (std::abs(out[i]) < 1.0e-5 && target[i] == 0.0 && accel_vel_[i] == 0.0) {out[i] = 0.0;}
  }
  return out;
}

JointCommand KinematicController::update(
  double dt, const VelocityCommand & raw_command, const BodyState & body, bool imu_valid) noexcept
{
  enter_elapsed_ += dt;
  const double enter_blend = (config_.mode_blend_duration > 0.0) ?
    smoothstep(enter_elapsed_ / config_.mode_blend_duration) : 1.0;

  update_imu_filter(dt, body, imu_valid);
  const double iw = smoothstep(imu_weight_);

  const VelocityCommand v_filt = filter_command(dt, raw_command);
  const bool raw_nz = !stop_requested_ && norm_inf(raw_command) > config_.velocity_deadband;
  const bool filt_nz = norm_inf(v_filt) > config_.velocity_deadband;
  const bool want_walk = !stop_requested_ && (config_.step_in_place || raw_nz || filt_nz);

  VelocityCommand v_eff = v_filt;
  if (state_ != State::Hold && iw > 0.0 && config_.imu.yaw_rate_kp > 0.0) {
    const double corr = std::clamp(
      config_.imu.yaw_rate_kp * (v_filt[2] - wz_filt_),
      -config_.imu.max_yaw_rate_correction, config_.imu.max_yaw_rate_correction);
    const double lim = std::abs(config_.command_limit[2]);
    v_eff[2] = std::clamp(v_filt[2] + iw * corr, -lim, lim);
  }

  double util = 0.0;
  for (std::size_t i = 0U; i < 3U; ++i) {
    if (config_.command_limit[i] > 1.0e-6) {
      util = std::max(util, std::abs(v_filt[i]) / config_.command_limit[i]);
    }
  }
  const double lx = std::max(std::abs(config_.command_limit[0]), 0.1);
  const double ly = std::max(std::abs(config_.command_limit[1]), 0.1);
  for (std::size_t leg = 0U; leg < 4U; ++leg) {
    const double vfx = v_eff[0] - v_eff[2] * nominal_feet_[leg][1];
    const double vfy = v_eff[1] + v_eff[2] * nominal_feet_[leg][0];
    util = std::max(util, std::hypot(vfx / lx, vfy / ly));
  }
  const double freq = std::clamp(
    config_.frequency_hz + std::clamp(util, 0.0, 1.0) * (config_.max_frequency_hz - config_.frequency_hz),
    0.1, 2.0);

  if (state_ == State::Hold) {
    if (want_walk && enter_blend >= 1.0) {
      walk_gain_blend_ = std::min(1.0, walk_gain_blend_ + dt / 0.06);
      if (walk_gain_blend_ >= 1.0) {state_ = State::Walking; phase_ = starting_phase_;}
    } else {
      walk_gain_blend_ = std::max(0.0, walk_gain_blend_ - dt / 0.10);
    }
  } else if (state_ == State::Walking) {
    walk_gain_blend_ = 1.0;
    phase_ = wrap_phase(phase_ + freq * dt);
    if (!want_walk) {state_ = State::Stopping;}
  } else {
    walk_gain_blend_ = 1.0;
    if (want_walk) {
      state_ = State::Walking;
      phase_ = wrap_phase(phase_ + freq * dt);
    } else {
      const double next = wrap_phase(phase_ + freq * dt);
      if (crossed_all_stance_midpoint(phase_, next) && !filt_nz) {
        phase_ = starting_phase_;
        state_ = State::Hold;
      } else {
        phase_ = next;
      }
    }
  }

  const double wb = smoothstep(walk_gain_blend_);
  const double stance_dur = config_.duty_factor / freq;
  std::array<double, 4> half_dx{}, half_dy{};
  double max_ell = 1.0;
  const double ldx = std::max(config_.max_half_stride_x, 0.02);
  const double ldy = std::max(config_.max_half_stride_y, 0.02);
  for (std::size_t leg = 0U; leg < 4U; ++leg) {
    half_dx[leg] = 0.5 * (v_eff[0] - v_eff[2] * nominal_feet_[leg][1]) * stance_dur;
    half_dy[leg] = 0.5 * (v_eff[1] + v_eff[2] * nominal_feet_[leg][0]) * stance_dur;
    max_ell = std::max(max_ell, std::hypot(half_dx[leg] / ldx, half_dy[leg] / ldy));
  }
  const double s_scale = 1.0 / max_ell;

  const double r_err = roll_filt_ - config_.imu.reference_rp[0];
  const double p_err = pitch_filt_ - config_.imu.reference_rp[1];
  const double u_roll = iw * (config_.imu.kp_rp[0] * r_err + config_.imu.kd_rp[0] * wx_filt_);
  const double u_pitch = iw * (config_.imu.kp_rp[1] * p_err + config_.imu.kd_rp[1] * wy_filt_);
  const double r_dx = std::clamp(iw * config_.imu.place_gain_rp[1] * (p_err + 0.12 * wy_filt_),
    -config_.imu.max_xy_offset, config_.imu.max_xy_offset);
  const double r_dy = std::clamp(-iw * config_.imu.place_gain_rp[0] * (r_err + 0.12 * wx_filt_),
    -config_.imu.max_xy_offset, config_.imu.max_xy_offset);

  JointCommand cmd{};
  for (std::size_t leg = 0U; leg < 4U; ++leg) {
    Vec3 foot = nominal_feet_[leg];
    double sw = 0.5, att_scale = 1.0;
    if (state_ != State::Hold) {
      const double lp = leg_phase(leg, phase_);
      sw = stance_weight(lp, freq);
      att_scale = config_.imu.swing_compensation_scale + sw * (1.0 - config_.imu.swing_compensation_scale);
      const double dx = half_dx[leg] * s_scale, dy = half_dy[leg] * s_scale;
      if (lp < config_.duty_factor) {
        const double s_st = lp / config_.duty_factor;
        foot[0] += 2.0 * (0.5 - s_st) * dx;
        foot[1] += 2.0 * (0.5 - s_st) * dy;
        if (config_.stance_arch_depth != 0.0) {
          foot[2] -= config_.stance_arch_depth * std::sin(kPi * s_st);
        }
      } else {
        const double s_sw = (lp - config_.duty_factor) / (1.0 - config_.duty_factor);
        const double h = swing_horizontal_profile(s_sw, config_.duty_factor, config_.swing_velocity_match);
        const double pw = smoothstep(s_sw);
        foot[0] += 2.0 * h * dx + pw * r_dx;
        foot[1] += 2.0 * h * dy + pw * r_dy;
        foot[2] += config_.swing_height * swing_vertical_profile(s_sw, config_.swing_rise_fraction);
      }
    }
    foot[2] += std::clamp(att_scale * (u_roll * nominal_feet_[leg][1] - u_pitch * nominal_feet_[leg][0]),
      -config_.imu.max_z_offset, config_.imu.max_z_offset);
    const Vec3 q = (state_ == State::Hold && iw <= 1.0e-6) ?
      nominal_joints_[leg] : LegKinematics::inverse_kinematics(leg, foot);

    for (std::size_t a = 0U; a < 3U; ++a) {
      const std::size_t j = 3U * leg + a;
      const double wkp = config_.swing_kp[a] + sw * (config_.stance_kp[a] - config_.swing_kp[a]);
      const double wkd = config_.swing_kd[a] + sw * (config_.stance_kd[a] - config_.swing_kd[a]);
      const double wff = config_.swing_torque_ff[j] + sw * (config_.stance_torque_ff[j] - config_.swing_torque_ff[j]);
      const double tp = config_.hold_kp[a] + wb * (wkp - config_.hold_kp[a]);
      const double td = config_.hold_kd[a] + wb * (wkd - config_.hold_kd[a]);
      const double tff = config_.hold_torque_ff[j] + wb * (wff - config_.hold_torque_ff[j]);
      cmd.position[j] = enter_from_.position[j] + enter_blend * (q[a] - enter_from_.position[j]);
      cmd.p[j] = enter_from_.p[j] + enter_blend * (tp - enter_from_.p[j]);
      cmd.d[j] = enter_from_.d[j] + enter_blend * (td - enter_from_.d[j]);
      cmd.torque_ff[j] = enter_from_.torque_ff[j] + enter_blend * (tff - enter_from_.torque_ff[j]);
    }
  }
  return cmd;
}

}  // namespace dog_motion
