#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <mujoco/mujoco.h>

#include "dog_sim_control/keyboard_teleop.hpp"

namespace dog_sim_control
{

class SimSdk;

struct RuntimeOptions
{
  double timestep{0.001};
  bool fixed_base{false};
  bool paused{false};
  std::string initial_keyframe{"zero"};
  std::optional<double> initial_base_height{0.0472294933};
  bool wait_for_command{true};
  KeyboardTeleopOptions keyboard{};
};

class MujocoRuntime
{
public:
  explicit MujocoRuntime(const std::string & scene_path, RuntimeOptions options = {});
  ~MujocoRuntime();
  MujocoRuntime(const MujocoRuntime &) = delete;
  MujocoRuntime & operator=(const MujocoRuntime &) = delete;

  SimSdk & sdk() noexcept;
  mjModel * model() noexcept {return model_;}
  mjData * data() noexcept {return data_;}
  std::recursive_mutex & mutex() noexcept {return mutex_;}

  void step();
  void process_control();
  void run_gui();
  void request_stop() noexcept {stop_requested_.store(true);}
  bool running() const noexcept {return !stop_requested_.load();}
  bool paused() const noexcept {return paused_.load();}
  void set_paused(bool paused);
  bool waiting_for_command() const noexcept {return waiting_for_command_.load();}

  void set_control_callback(std::function<void(double, double)> callback);
  KeyboardCommand keyboard_command() {return keyboard_.snapshot();}

private:
  void restore_fixed_base_unlocked();
  void release_startup_gate_unlocked();

  mjModel * model_{nullptr};
  mjData * data_{nullptr};
  std::recursive_mutex mutex_;
  std::unique_ptr<SimSdk> sdk_;
  std::function<void(double, double)> control_callback_;
  RuntimeOptions options_;
  KeyboardTeleop keyboard_;
  std::atomic<bool> stop_requested_{false};
  std::atomic<bool> paused_{false};
  std::atomic<bool> waiting_for_command_{false};
  std::atomic<unsigned> step_requests_{0U};
  int base_qpos_adr_{-1};
  int base_dof_adr_{-1};
  std::vector<mjtNum> initial_base_pose_;
};

}  // namespace dog_sim_control
