#pragma once

#include <array>
#include <chrono>
#include <mutex>

namespace sim_controller
{

enum class DriveKey {Forward, Backward, Left, Right, TurnLeft, TurnRight};

struct KeyboardTeleopOptions
{
  bool enabled{false};
  double max_vx{1.2};
  double max_vy{1.2};
  double max_wz{2.0};
  double linear_acceleration{1.5};
  double angular_acceleration{3.0};
  double initial_gear{0.5};
  double gui_timeout{0.25};
};

struct KeyboardCommand
{
  std::array<double, 3> velocity{};
  double gear{0.5};
  bool enabled{false};
  bool accepting_input{false};
};

// 只生成机身速度指令，不接触 ROS、SDK 或机器人关节。
class KeyboardTeleop
{
public:
  explicit KeyboardTeleop(KeyboardTeleopOptions options = {});
  void key_event(DriveKey key, bool pressed);
  void toggle_enabled();
  void change_gear(double change);
  void clear();
  void heartbeat(bool accept_input);
  void advance(double simulation_period);
  KeyboardCommand snapshot();

private:
  void clear_unlocked();
  void update_target_unlocked();
  bool fresh_unlocked();
  KeyboardTeleopOptions options_;
  std::mutex mutex_;
  std::array<bool, 6> down_{};
  std::array<double, 3> target_{};
  std::array<double, 3> current_{};
  double gear_;
  bool enabled_;
  bool accepting_input_{false};
  std::chrono::steady_clock::time_point last_poll_{};
};

}  // namespace sim_controller
