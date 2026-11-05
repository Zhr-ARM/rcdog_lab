#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <mujoco/mujoco.h>
#include "sim_controller/keyboard_teleop.hpp"
#include "sim_controller/mujoco_sensors.hpp"

namespace sim_controller
{

class SimSdk;

struct RuntimeOptions
{
  double timestep{0.001};
  bool fixed_base{false};
  bool paused{false};
  // 通用 SDK 默认仍使用 home；ROS 起立入口可选择 zero（模型 qpos0）。
  std::string initial_keyframe{"home"};
  std::optional<double> initial_base_height{};
  bool wait_for_command{false};
  KeyboardTeleopOptions keyboard{};
};

// model/data 只有本运行器拥有；SDK、控制器和界面不能另起物理循环。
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

  // 显式单步可越过用户暂停；启动门关闭时只维护控制，不推进物理。
  void step();
  void run_gui();
  void request_stop() noexcept;
  bool running() const noexcept {return !stop_requested_.load();}
  bool paused() const noexcept {return paused_.load();}
  void set_paused(bool paused);
  bool waiting_for_command() const noexcept {return waiting_for_command_.load();}

  // period=0 表示只运行管理循环，不推进轨迹或物理时间。
  void set_control_callback(std::function<void(double, double)> callback);
  void process_control();
  // 采样钩子与 CM 管理钩子独立，均在唯一世界锁内调用。注册时采一次 time=0 初始帧。
  void set_post_step_callback(std::function<void(const mjModel *, mjData *)> callback);
  void set_point_cloud_provider(std::function<PointCloudSample()> provider);
  KeyboardCommand keyboard_command() {return keyboard_.snapshot();}

private:
  void restore_fixed_base_unlocked();
  void release_startup_gate_unlocked();
  PointCloudSample point_cloud_snapshot();

  mjModel * model_{nullptr};
  mjData * data_{nullptr};
  std::recursive_mutex mutex_;
  std::unique_ptr<SimSdk> sdk_;
  std::function<void(double, double)> control_callback_;
  std::function<void(const mjModel *, mjData *)> post_step_callback_;
  std::function<PointCloudSample()> point_cloud_provider_;
  RuntimeOptions options_;
  KeyboardTeleop keyboard_;
  std::atomic<bool> stop_requested_{false};
  std::atomic<bool> paused_{false};
  std::atomic<bool> waiting_for_command_{false};
  std::atomic<unsigned> step_requests_{0};
  int base_qpos_address_{-1};
  int base_dof_address_{-1};
  std::vector<mjtNum> initial_base_pose_;
};

}  // namespace sim_controller
