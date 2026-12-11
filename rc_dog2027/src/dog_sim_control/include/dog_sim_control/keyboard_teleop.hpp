#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <mutex>

namespace dog_sim_control
{

enum class DriveKey : std::size_t
{
  Forward = 0, Backward = 1, Left = 2, Right = 3, TurnLeft = 4, TurnRight = 5
};

struct KeyboardTeleopOptions
{
  bool enabled{true};
  double max_vx{1.0};
  double max_vy{1.0};
  double max_wz{1.0};
  double initial_gear{1.0};
  double gui_timeout{0.25};
};

struct KeyboardCommand
{
  std::array<double, 3> velocity{};
  double gear{1.0};
  bool enabled{true};
  bool accepting_input{false};
};

class KeyboardTeleop
{
public:
  explicit KeyboardTeleop(KeyboardTeleopOptions options = {});
  void key_event(DriveKey key, bool pressed);
  void change_gear(double delta);
  void clear();
  void heartbeat(bool accept_input);
  KeyboardCommand snapshot();

private:
  void clear_unlocked();
  bool fresh_unlocked();
  void update_velocity_unlocked();

  KeyboardTeleopOptions options_;
  std::mutex mutex_;
  std::array<bool, 6> down_{};
  std::array<double, 3> velocity_{};
  double gear_{1.0};
  bool enabled_{true};
  bool accepting_input_{false};
  std::chrono::steady_clock::time_point last_poll_{};
};

}  // namespace dog_sim_control
