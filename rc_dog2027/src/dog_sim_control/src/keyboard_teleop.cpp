#include "dog_sim_control/keyboard_teleop.hpp"

#include <algorithm>
#include <stdexcept>

namespace dog_sim_control
{

KeyboardTeleop::KeyboardTeleop(KeyboardTeleopOptions options)
: options_(options), gear_(options.initial_gear), enabled_(options.enabled)
{
  if (options.max_vx < 0.0 || options.max_vy < 0.0 || options.max_wz < 0.0 ||
    options.gui_timeout <= 0.0 || gear_ < 0.1 || gear_ > 1.0)
  {
    throw std::invalid_argument("Invalid keyboard teleop options");
  }
}

void KeyboardTeleop::clear_unlocked()
{
  down_.fill(false);
  velocity_.fill(0.0);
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

void KeyboardTeleop::update_velocity_unlocked()
{
  velocity_ = {
    (static_cast<int>(down_[0]) - static_cast<int>(down_[1])) * options_.max_vx * gear_,
    (static_cast<int>(down_[2]) - static_cast<int>(down_[3])) * options_.max_vy * gear_,
    (static_cast<int>(down_[4]) - static_cast<int>(down_[5])) * options_.max_wz * gear_};
}

void KeyboardTeleop::key_event(DriveKey key, bool pressed)
{
  const std::lock_guard<std::mutex> lock(mutex_);
  fresh_unlocked();
  down_[static_cast<std::size_t>(key)] = pressed && enabled_ && accepting_input_;
  update_velocity_unlocked();
}

void KeyboardTeleop::change_gear(double delta)
{
  const std::lock_guard<std::mutex> lock(mutex_);
  gear_ = std::clamp(gear_ + delta, 0.1, 1.0);
  update_velocity_unlocked();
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
  if (!accept_input) {
    clear_unlocked();
  }
}

KeyboardCommand KeyboardTeleop::snapshot()
{
  const std::lock_guard<std::mutex> lock(mutex_);
  fresh_unlocked();
  return {velocity_, gear_, enabled_, accepting_input_};
}

}  // namespace dog_sim_control
