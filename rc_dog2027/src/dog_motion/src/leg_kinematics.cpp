#include "dog_motion/leg_kinematics.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dog_motion
{
namespace
{
constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;

constexpr double kHipX = 0.165;
constexpr double kHipY = 0.053;
constexpr double kThighOffsetX = 0.0597;
constexpr double kThighOffsetY = 0.0175;
constexpr double kCalfOffsetX = -0.0659554994684;
constexpr double kCalfOffsetY = 0.1025;
constexpr double kCalfOffsetZ = 0.188811737162;

constexpr double kFootInCalfX = -0.0059134977839;
constexpr double kFootInCalfY = 0.0001;
constexpr double kFootInCalfZ = -0.2145412304478;

constexpr double kHipMin = -0.68, kHipMax = 0.68;
constexpr double kThighMin = -3.32, kThighMax = 0.32;
constexpr double kCalfMin = 0.01, kCalfMax = 2.10;

double wrap_pi(double angle) noexcept
{
  angle = std::fmod(angle + kPi, kTwoPi);
  if (angle < 0.0) {angle += kTwoPi;}
  return angle - kPi;
}

void leg_signs(std::size_t leg, double & sx, double & sy)
{
  switch (leg) {
    case 0: sx = 1.0; sy = 1.0; return;
    case 1: sx = 1.0; sy = -1.0; return;
    case 2: sx = -1.0; sy = 1.0; return;
    case 3: sx = -1.0; sy = -1.0; return;
    default: throw std::out_of_range("leg index must be 0..3");
  }
}

double thigh_length() noexcept {static const double v = std::hypot(kCalfOffsetX, kCalfOffsetZ); return v;}
double calf_length() noexcept {static const double v = std::hypot(kFootInCalfX, kFootInCalfZ); return v;}
double thigh_alpha() noexcept {static const double v = std::atan2(kCalfOffsetX, kCalfOffsetZ); return v;}
double calf_alpha() noexcept {static const double v = std::atan2(kFootInCalfX, kFootInCalfZ); return v;}
}  // namespace

Vec3 LegKinematics::hip_in_base(std::size_t leg)
{
  double sx = 0.0, sy = 0.0;
  leg_signs(leg, sx, sy);
  return {sx * kHipX, sy * kHipY, 0.0};
}

Vec3 LegKinematics::forward_kinematics(std::size_t leg, const Vec3 & joints)
{
  double sx = 0.0, sy = 0.0;
  leg_signs(leg, sx, sy);
  const double q0 = joints[0], q1 = joints[1], q2 = joints[2];
  const double l1 = thigh_length(), l2 = calf_length();
  const double t1 = q1 + thigh_alpha();
  const double t2 = q1 + q2 + calf_alpha();
  const double u = l1 * std::sin(t1) + l2 * std::sin(t2);
  const double w = l1 * std::cos(t1) + l2 * std::cos(t2);
  const double dy = sy * (kThighOffsetY + kCalfOffsetY) + kFootInCalfY;
  return {
    sx * kHipX + u + sx * kThighOffsetX,
    sy * kHipY + std::cos(q0) * dy - std::sin(q0) * w,
    std::sin(q0) * dy + std::cos(q0) * w};
}

Vec3 LegKinematics::inverse_kinematics(std::size_t leg, const Vec3 & foot_in_base)
{
  double sx = 0.0, sy = 0.0;
  leg_signs(leg, sx, sy);
  const double px = foot_in_base[0] - sx * kHipX;
  const double py = foot_in_base[1] - sy * kHipY;
  const double pz = foot_in_base[2];
  const double dy = sy * (kThighOffsetY + kCalfOffsetY) + kFootInCalfY;

  const double zprime = -std::sqrt(std::max(1.0e-6, py * py + pz * pz - dy * dy));
  const double q0 = std::clamp(
    wrap_pi(std::atan2(pz, py) - std::atan2(zprime, dy)), kHipMin, kHipMax);

  const double l1 = thigh_length(), l2 = calf_length();
  const double a1 = thigh_alpha(), a2 = calf_alpha();
  const double u = px - sx * kThighOffsetX;
  const double r = std::clamp(std::hypot(u, zprime), std::abs(l2 - l1) + 0.015, l1 + l2 - 0.005);
  const double cos_d = std::clamp((r * r - l1 * l1 - l2 * l2) / (2.0 * l1 * l2), -1.0, 1.0);
  const double delta = -std::acos(cos_d);

  double q1 = std::atan2(u, zprime) - std::atan2(l2 * std::sin(delta), l1 + l2 * std::cos(delta)) - a1;
  while (q1 > kThighMax + 0.5 * kPi) {q1 -= kTwoPi;}
  while (q1 < kThighMin - 0.5 * kPi) {q1 += kTwoPi;}

  double q2 = delta - (a2 - a1);
  while (q2 < -0.5 * kPi) {q2 += kTwoPi;}
  while (q2 > 1.5 * kPi) {q2 -= kTwoPi;}

  return {q0, std::clamp(q1, kThighMin, kThighMax), std::clamp(q2, kCalfMin, kCalfMax)};
}

}  // namespace dog_motion
