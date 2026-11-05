// Per-joint target contract, independent of MuJoCo and ONNX for CPU testing.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <stdexcept>

namespace rcdog {
class JointTargetLimiter {
 public:
  static constexpr std::size_t kCount = 12;
  using Angles = std::array<double, kCount>;
  using Actions = std::array<float, kCount>;
  using Clip = std::array<double, 2>;

  // Old artifacts leave this default object disabled.
  void Configure(double factor, const Angles& rates, const Angles& hard_lower,
                 const Angles& hard_upper, const std::array<bool, kCount>& limited) {
    if (!std::isfinite(factor) || factor <= 0 || factor > 1)
      throw std::runtime_error("joint_target_limit_factor must be finite and in (0,1]");
    for (std::size_t i=0; i<kCount; ++i) {
      if (!limited[i] || !std::isfinite(hard_lower[i]) || !std::isfinite(hard_upper[i])
          || hard_lower[i] >= hard_upper[i])
        throw std::runtime_error("Target limits require finite, limited joint ranges for every joint");
      if (!std::isfinite(rates[i]) || rates[i] <= 0)
        throw std::runtime_error("joint_target_velocity_limits must be finite and positive");
      const double center=(hard_lower[i]+hard_upper[i])*0.5;
      const double half_width=(hard_upper[i]-hard_lower[i])*0.5*factor;
      lower_[i]=center-half_width; upper_[i]=center+half_width;
    }
    rates_=rates; enabled_=true; initialized_=false;
  }
  void Reset(const Angles& actual, const Clip& clip) {
    CheckClip(clip);
    for (std::size_t i=0; i<kCount; ++i) {
      if (!std::isfinite(actual[i])) throw std::runtime_error("Non-finite reset joint position");
      previous_[i]=std::clamp(actual[i],clip[0],clip[1]);
      if (enabled_) {
        const auto bounds=Envelope(i,clip);
        previous_[i]=std::clamp(previous_[i],bounds[0],bounds[1]);
      }
    }
    initialized_=true;
  }
  Angles Apply(const Angles& defaults, const Actions& raw, double scale,
               const Clip& clip, double physics_dt) {
    Angles scales{};
    scales.fill(scale);
    return Apply(defaults, raw, scales, clip, physics_dt);
  }
  Angles Apply(const Angles& defaults, const Actions& raw, const Angles& scales,
               const Clip& clip, double physics_dt) {
    CheckClip(clip);
    if (enabled_ && (!initialized_ || !std::isfinite(physics_dt) || physics_dt<=0))
      throw std::runtime_error("Target limiter requires reset state and a positive physics dt");
    Angles result{};
    for (std::size_t i=0; i<kCount; ++i) {
      const double nominal=defaults[i]+scales[i]*raw[i];
      if (!std::isfinite(nominal)) throw std::runtime_error("Non-finite nominal joint target");
      double target=std::clamp(nominal,clip[0],clip[1]);
      if (enabled_) {
        const auto bounds=Envelope(i,clip);
        const double joint_target=std::clamp(target,bounds[0],bounds[1]);
        if (joint_target!=target) ++angle_limit_hits_;
        const double bound=rates_[i]*physics_dt;
        target=previous_[i]+std::clamp(joint_target-previous_[i],-bound,bound);
        if (std::abs(joint_target-previous_[i])>bound) ++rate_limit_hits_;
        // Match training's final projection, including floating roundoff.
        target=std::clamp(target,bounds[0],bounds[1]);
      }
      result[i]=target;
    }
    previous_=result;
    return result;
  }
  bool enabled() const { return enabled_; }
  uint64_t angle_limit_hits() const { return angle_limit_hits_; }
  uint64_t rate_limit_hits() const { return rate_limit_hits_; }
  const Angles& targets() const { return previous_; }
  const Angles& lower() const { return lower_; }
  const Angles& upper() const { return upper_; }
 private:
  bool enabled_=false, initialized_=false;
  Angles lower_{},upper_{},rates_{},previous_{};
  uint64_t angle_limit_hits_=0,rate_limit_hits_=0;
  Clip Envelope(std::size_t joint,const Clip& clip) const {
    const Clip bounds{std::max(lower_[joint],clip[0]),std::min(upper_[joint],clip[1])};
    if (bounds[0]>=bounds[1])
      throw std::runtime_error("Absolute clip and per-joint target envelope do not overlap");
    return bounds;
  }
  static void CheckClip(const Clip& clip) {
    if (!std::isfinite(clip[0]) || !std::isfinite(clip[1]) || clip[0]>clip[1])
      throw std::runtime_error("action_target_clip must be a finite ordered pair");
  }
};
}  // namespace rcdog
