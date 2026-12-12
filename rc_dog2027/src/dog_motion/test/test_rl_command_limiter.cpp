#include "dog_motion/gamepad_mapping.hpp"
#include "dog_motion/rl_command_limiter.hpp"

#include <iostream>
#include <limits>
#include <random>

using dog_motion::RlCommandLimiter;
using dog_motion::RlCommandLimits;
using dog_motion::VelocityCommand;

namespace
{
void check(bool ok, const char * message)
{
  if (!ok) {throw std::runtime_error(message);}
}

template<typename F>
void rejects(F fn)
{
  try {fn();} catch (const std::invalid_argument &) {return;}
  throw std::runtime_error("invalid input accepted");
}

bool near(double a, double b) {return std::abs(a - b) < 1.e-12;}
}  // namespace

int main()
{
  const RlCommandLimits limits;
  RlCommandLimiter gate(limits, 0.02);
  const VelocityCommand forward{0.50, 0.0, 0.0}, full{0.50, 0.25, 0.70};
  VelocityCommand v{};
  check(near(gate.update(forward)[0], 0.012), "first tick");
  for (int i = 1; i < 42; ++i) {v = gate.update(forward);}
  check(v == forward && near(gate.update({})[0], 0.476), "forward or release");
  for (int i = 0; i < 20; ++i) {v = gate.update({-0.5, 0.0, 0.0});}
  check(v[0] == 0.0 && near(gate.update({-0.5, 0.0, 0.0})[0], -0.012), "reversal");

  gate.reset();
  v = gate.update(full);
  check(near(v[2], 0.016) && near(v[0] / 0.50, v[2] / 0.70), "synchronized rise");
  for (int i = 0; i < 50; ++i) {v = gate.update(full);}
  for (std::size_t i = 0; i < 3; ++i) {
    check(near(v[i], full[i] / std::sqrt(3.0)), "ellipsoid");
  }
  gate.reset();
  check(gate.update(forward, true) == VelocityCommand{}, "locked first request");
  for (int i = 0; i < 60; ++i) {v = gate.update({0.30, 0.0, 0.56});}
  for (int i = 0; i < 13; ++i) {v = gate.update(full, true);}
  check(v[0] == 0.0 && near(v[2], 0.30), "independent timeout braking");

  gate.reset();
  for (int i = 0; i < 50; ++i) {v = gate.update({0.12, 0.0, 0.35});}
  bool saw_zero = false;
  for (int i = 0; i < 50; ++i) {
    v = gate.update({-0.25, 0.0, (i % 9 < 5) ? 0.70 : 0.0});
    saw_zero |= v[0] == 0.0;
  }
  check(saw_zero && v[0] < 0.0, "changing yaw blocked reversal");

  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  for (double bad : {0.0, -1.0, nan, inf}) {
    auto p = limits;
    rejects([&] {RlCommandLimiter invalid(p, bad);});
    p.velocity[1] = bad;
    rejects([&] {RlCommandLimiter invalid(p, 0.02);});
    p = limits; p.reverse = bad;
    rejects([&] {RlCommandLimiter invalid(p, 0.02);});
    p = limits; p.acceleration[2] = bad;
    rejects([&] {RlCommandLimiter invalid(p, 0.02);});
    p = limits; p.deceleration[0] = bad;
    rejects([&] {RlCommandLimiter invalid(p, 0.02);});
  }
  gate.reset();
  gate.update(forward);
  rejects([&] {gate.update({0.0, 0.0, nan});});
  rejects([&] {gate.update({0.0, inf, 0.0});});
  rejects([&] {gate.update({std::numeric_limits<double>::max(), 0.0, 0.0});});
  check(near(gate.update(forward)[0], 0.024), "invalid input changed state");

  auto custom = limits;
  custom.reverse = 0.32;
  RlCommandLimiter asym(custom, 0.02);
  for (int i = 0; i < 90; ++i) {v = asym.update({-1.0, 0.0, 0.0});}
  check(near(v[0], -0.32), "independent reverse limit");
  std::mt19937 gen(9200);
  std::uniform_real_distribution<double> random(-1.5, 1.5);
  for (int i = 0; i < 50000; ++i) {
    const auto prev = v;
    v = asym.update({random(gen), random(gen), random(gen)}, i % 19 == 0);
    const double vx_max = v[0] < 0 ? custom.reverse : custom.velocity[0];
    check(std::hypot(v[0] / vx_max, v[1] / 0.25, v[2] / 0.70) <= 1 + 1.e-12, "speed");
    for (std::size_t j = 0; j < 3; ++j) {
      const bool braking = std::abs(v[j]) < std::abs(prev[j]);
      const double rate = braking ? custom.deceleration[j] : custom.acceleration[j];
      check(std::abs(v[j] - prev[j]) <= rate * 0.02 + 1.e-12, "slew");
      check(v[j] * prev[j] >= 0, "skipped zero");
    }
  }
  const dog_motion::GamepadMapping stick{{1.0, 0.5, 1.5}, 1.5, {0.28, 0.16, 0.48}};
  check(stick.map({}).value() == VelocityCommand{}, "neutral stick");
  check(stick.map({1, 0, 0}).value() == VelocityCommand{1, 0, 0}, "full forward");
  check(stick.map({-1, 0, 0}).value() == VelocityCommand{-1.5, 0, 0}, "full reverse");
  check(stick.map({0, -1, 1}).value() == VelocityCommand{0, -0.5, 1.5}, "side and yaw");
  check(near(stick.map({-.5, 0, 0}).value()[0], -.89), "reverse response");
  check(near(stick.map({0, .5, 0}).value()[1], .33), "lateral response");
  check(near(stick.map({0, 0, -.5}).value()[2], -.99), "in-place turn");
  check(!stick.map({nan, 0, 0}) && !stick.map({0, inf, 0}) && !stick.map({0, 0, 1.01}),
    "invalid axes must not count as centered");
  const dog_motion::GamepadMapping slow{{.10, .08, .15}, .12, stick.minimum};
  check(near(slow.map({-.1, 0, 0}).value()[0], -.12), "minimum respects lower reverse limit");
  const dog_motion::GamepadMapping linear{{1.0, .5, 1.5}, 1.5, {}};
  check(linear.map({.5, -.5, .5}).value() == VelocityCommand{.5, -.25, .75}, "linear");
  auto selected = limits;
  selected.velocity = stick.scale;
  selected.reverse = stick.reverse;
  RlCommandLimiter from_stick(selected, .02);
  const auto mixed = stick.map({-1, 1, -1}).value();
  for (int i = 0; i < 150; ++i) {v = from_stick.update(mixed);}
  for (int i = 0; i < 3; ++i) {
    check(near(v[i], mixed[i] / std::sqrt(3.0)), "apply joint limit once after mapping");
  }
  for (int i = 0; i < 100; ++i) {v = from_stick.update(mixed, true);}
  check(v == VelocityCommand{}, "stale stick brakes");
  std::cout << "RL command limiter checks passed (50000 random ticks)\n";
}
