#include "sim_controller/keyboard_teleop.hpp"

#include <algorithm>
#include <stdexcept>

namespace sim_controller
{

KeyboardTeleop::KeyboardTeleop(KeyboardTeleopOptions options)
: options_(options), gear_(options.initial_gear), enabled_(options.enabled)
{
  if (options.max_vx < 0 || options.max_vy < 0 || options.max_wz < 0 ||
    options.linear_acceleration <= 0 || options.angular_acceleration <= 0 ||
    options.gui_timeout <= 0 || gear_ < 0.1 || gear_ > 1.0)
  {
    throw std::invalid_argument("Invalid keyboard speed, acceleration, gear or GUI timeout");
  }
}

void KeyboardTeleop::clear_unlocked()
{
  down_.fill(false);
  target_.fill(0.0);
  current_.fill(0.0);
}

bool KeyboardTeleop::fresh_unlocked()
{
  if (last_poll_ == std::chrono::steady_clock::time_point{} ||
    std::chrono::duration<double>(std::chrono::steady_clock::now() - last_poll_).count() >
    options_.gui_timeout)
  {
    clear_unlocked();
    accepting_input_ = false;
    return false;
  }
  return true;
}

void KeyboardTeleop::update_target_unlocked()
{
  target_ = {
    (int(down_[0]) - int(down_[1])) * options_.max_vx * gear_,
    (int(down_[2]) - int(down_[3])) * options_.max_vy * gear_,
    (int(down_[4]) - int(down_[5])) * options_.max_wz * gear_};
}

void KeyboardTeleop::key_event(DriveKey key, bool pressed)
{
  const std::lock_guard<std::mutex> lock(mutex_);
  fresh_unlocked();
  // RELEASE 总能清键；清空之后只允许新的 PRESS 恢复，适配器不传 REPEAT。
  down_[static_cast<std::size_t>(key)] = pressed && enabled_ && accepting_input_;
  update_target_unlocked();
}

void KeyboardTeleop::toggle_enabled()
{
  const std::lock_guard<std::mutex> lock(mutex_);
  enabled_ = !enabled_;
  clear_unlocked();
}

void KeyboardTeleop::change_gear(double change)
{
  const std::lock_guard<std::mutex> lock(mutex_);
  gear_ = std::clamp(gear_ + change, 0.1, 1.0);
  update_target_unlocked();
}

void KeyboardTeleop::clear()
{
  const std::lock_guard<std::mutex> lock(mutex_);
  clear_unlocked();
}

void KeyboardTeleop::heartbeat(bool accept_input)
{
  const std::lock_guard<std::mutex> lock(mutex_);
  last_poll_ = std::chrono::steady_clock::now();
  accepting_input_ = accept_input;
  if (!accept_input) {clear_unlocked();}
}

void KeyboardTeleop::advance(double simulation_period)
{
  const std::lock_guard<std::mutex> lock(mutex_);
  if (!fresh_unlocked() || !enabled_ || !accepting_input_) {return;}
  // 复用 sim2sim 的速度斜坡，变化量按仿真时间计算，不按界面帧率计算。
  for (std::size_t axis = 0; axis < current_.size(); ++axis) {
    const double rate = axis == 2 ? options_.angular_acceleration : options_.linear_acceleration;
    const double delta = rate * simulation_period;
    current_[axis] += std::clamp(target_[axis] - current_[axis], -delta, delta);
  }
}

KeyboardCommand KeyboardTeleop::snapshot()
{
  const std::lock_guard<std::mutex> lock(mutex_);
  fresh_unlocked();
  return {current_, gear_, enabled_, accepting_input_};
}

}  // namespace sim_controller
