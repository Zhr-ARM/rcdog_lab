#include "sim_controller/mujoco_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <thread>
#include <utility>

#include <GLFW/glfw3.h>
#include "glfw_adapter.h"
#include "simulate.h"
#include "sim_controller/sim_sdk.hpp"
#if defined(__linux__)
#define GLFW_EXPOSE_NATIVE_X11
#include <GLFW/glfw3native.h>
#endif

namespace sim_controller
{
namespace
{

class PointCloudScene
{
public:
  explicit PointCloudScene(mujoco::Simulate & viewer)
  : viewer_(viewer), scene_(std::make_unique<mjvScene>())
  {
    mjv_defaultScene(scene_.get());
    mjv_makeScene(nullptr, scene_.get(), 2200);
    viewer_.user_scn = scene_.get();
  }

  ~PointCloudScene()
  {
    // 本对象晚于 viewer 创建、早于 viewer 销毁；先解除非拥有指针再释放场景。
    viewer_.user_scn = nullptr;
    mjv_freeScene(scene_.get());
  }

  void update(const PointCloudSample & cloud, bool visible)
  {
    // 每次替换当前扫描，不能逐帧追加，避免累积旧扫描或被原生场景重建覆盖。
    scene_->ngeom = 0;
    if (!visible || cloud.points.empty()) {return;}
    const auto budget = static_cast<std::size_t>(std::min(scene_->maxgeom, viewer_.scn.maxgeom));
    if (budget == 0) {return;}
    const auto stride = std::max<std::size_t>(1, (cloud.points.size() + budget - 1) / budget);
    const mjtNum size[3]{0.012, 0, 0};
    const mjtNum identity[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (std::size_t index = 0; index < cloud.points.size() &&
      scene_->ngeom < static_cast<int>(budget); index += stride)
    {
      const auto & point = cloud.points[index];
      const float t = std::clamp(static_cast<float>(point.distance / cloud.range_max), 0.0f, 1.0f);
      const float rgba[4]{1 - t, 0.4f + 0.5f * t, t, 1};
      auto & geom = scene_->geoms[scene_->ngeom++];
      mjv_initGeom(&geom, mjGEOM_SPHERE, size, point.world.data(), identity, rgba);
      geom.category = mjCAT_DECOR;
      geom.objtype = mjOBJ_UNKNOWN;
      geom.objid = -1;
      geom.emission = 0.4f;
    }
    // 官方 RenderLoop 追加 user_scn 时还会按主场景剩余容量截断，不修改物理 geom。
  }

private:
  mujoco::Simulate & viewer_;
  std::unique_ptr<mjvScene> scene_;
};

// 原生 Simulate 使用独立的渲染快照。它的滑块、重置和历史回放因此无法
// 绕过 SDK 改写真实物理状态；键盘控制只提交给唯一的物理运行器。
class ControlledAdapter final : public mujoco::GlfwAdapter
{
public:
  ControlledAdapter(std::function<void(int)> callback, KeyboardTeleop & keyboard,
    bool available, std::function<bool()> running)
  : callback_(std::move(callback)), keyboard_(keyboard), available_(available),
    running_(std::move(running)), window_(glfwGetCurrentContext())
  {
#if defined(__linux__)
    if (available_) {
      display_ = glfwGetX11Display();
      const std::array<int, 6> keys{
        GLFW_KEY_W, GLFW_KEY_S, GLFW_KEY_A, GLFW_KEY_D, GLFW_KEY_Q, GLFW_KEY_E};
      for (std::size_t index = 0; index < keys.size(); ++index) {
        // X11 下 GLFW scancode 就是服务器 keycode，避免受当前字符布局影响。
        physical_codes_[index] = glfwGetKeyScancode(keys[index]);
      }
    }
#endif
  }

  mujoco::Simulate * viewer{nullptr};
  int tracking_body{-1};
  bool show_cloud{true};

  // 调用者已持有 Simulate 界面锁；仅切换渲染相机，不修改物理模型或状态。
  void follow_base(bool follow)
  {
    if (!viewer || tracking_body < 0) {return;}
    viewer->cam.type = follow ? mjCAMERA_TRACKING : mjCAMERA_FREE;
    viewer->cam.trackbodyid = follow ? tracking_body : -1;
    viewer->cam.fixedcamid = -1;
    viewer->camera = follow ? 1 : 0;
    viewer->pending_.ui_update_rendering = true;
  }

  void PollEvents() override
  {
    // GLFW 回调和 window user pointer 仍由原生适配器拥有，不替换底层回调。
    refresh_input_permission();
    mujoco::GlfwAdapter::PollEvents();
    refresh_input_permission();
  }

protected:
  void OnKey(int key, int scancode, int act) override
  {
    refresh_input_permission();
    const bool editing = viewer && (viewer->ui0.editsect || viewer->ui1.editsect);
    const bool modified = IsAltKeyPressed() || IsCtrlKeyPressed() || IsShiftKeyPressed();
    DriveKey drive{};
    const bool drive_key = to_drive_key(key, drive);
    // 点云是界面功能，不依赖驾驶键盘开关，stand 模式也可用 F9 查看。
    if (!editing && !modified && key == GLFW_KEY_F9 && act == GLFW_PRESS) {
      show_cloud = !show_cloud;
      return;
    }
    if (available_ && drive_key && act == GLFW_RELEASE) {keyboard_.key_event(drive, false);}
    if (available_ && !editing && !modified) {
      if (key == GLFW_KEY_F8 && act == GLFW_PRESS) {
        block_held_keys();
        keyboard_.toggle_enabled();
        return;
      }
      if (key == GLFW_KEY_F11 && act == GLFW_PRESS && viewer) {
        follow_base(viewer->cam.type != mjCAMERA_TRACKING);
        return;
      }
      if (drive_key && keyboard_.snapshot().enabled) {
        // 清空后忽略自动重复事件，必须松开再按才能恢复移动。
        if (act == GLFW_PRESS && !blocked_until_release_[static_cast<std::size_t>(drive)]) {
          keyboard_.key_event(drive, true);
        }
        return;
      }
    }
    if (available_ && !editing && IsCtrlKeyPressed() && !IsAltKeyPressed() &&
      !IsShiftKeyPressed() && act == GLFW_PRESS &&
      (key == GLFW_KEY_UP || key == GLFW_KEY_DOWN))
    {
      keyboard_.change_gear(key == GLFW_KEY_UP ? 0.1 : -0.1);
      return;
    }
    // UI 文本编辑时按键交还原生界面，不能抢走正在输入的字符。
    if (editing) {mujoco::GlfwAdapter::OnKey(key, scancode, act); return;}
    if (key == GLFW_KEY_SPACE || key == GLFW_KEY_RIGHT) {
      if (act == GLFW_PRESS) {block_held_keys(); keyboard_.clear(); callback_(key);}
      return;
    }
    // Backspace 原本会重置世界；界面不能触发物理重置或额外的软件置零。
    if (key == GLFW_KEY_BACKSPACE || key == GLFW_KEY_LEFT) {return;}
    mujoco::GlfwAdapter::OnKey(key, scancode, act);
  }

private:
  static bool to_drive_key(int key, DriveKey & drive)
  {
    switch (key) {
      case GLFW_KEY_W: drive = DriveKey::Forward; return true;
      case GLFW_KEY_S: drive = DriveKey::Backward; return true;
      case GLFW_KEY_A: drive = DriveKey::Left; return true;
      case GLFW_KEY_D: drive = DriveKey::Right; return true;
      case GLFW_KEY_Q: drive = DriveKey::TurnLeft; return true;
      case GLFW_KEY_E: drive = DriveKey::TurnRight; return true;
      default: return false;
    }
  }
  void refresh_input_permission()
  {
    const bool editing = viewer && (viewer->ui0.editsect || viewer->ui1.editsect);
    const bool allowed = available_ && glfwGetWindowAttrib(window_, GLFW_FOCUSED) &&
      !glfwWindowShouldClose(window_) && !editing && running_();
    const bool previously_allowed = keyboard_.snapshot().accepting_input;
    update_physical_blocks(!allowed || !previously_allowed);
    keyboard_.heartbeat(allowed);
  }
  void block_held_keys() {update_physical_blocks(true);}
  void update_physical_blocks(bool block_down)
  {
#if defined(__linux__)
    if (!display_) {return;}
    char physical[32]{};
    XQueryKeymap(display_, physical);
    for (std::size_t index = 0; index < physical_codes_.size(); ++index) {
      const int code = physical_codes_[index];
      const bool down = code > 0 && code < 256 &&
        (static_cast<unsigned char>(physical[code / 8]) & (1U << (code % 8)));
      // GLFW 会在失焦时合成 RELEASE，返回焦点后的自动重复又可能变成 PRESS。
      // 不能用这两个事件解除禁入；只有 X11 物理 keymap 确认松开后才允许新按键。
      if (!down) {blocked_until_release_[index] = false;}
      else if (block_down) {blocked_until_release_[index] = true;}
    }
#else
    (void)block_down;
#endif
  }
  std::function<void(int)> callback_;
  KeyboardTeleop & keyboard_;
  bool available_;
  std::function<bool()> running_;
  GLFWwindow * window_;
  std::array<bool, 6> blocked_until_release_{};
#if defined(__linux__)
  Display * display_{nullptr};
  std::array<int, 6> physical_codes_{};
#endif
};

}  // namespace

MujocoRuntime::MujocoRuntime(const std::string & scene_path, RuntimeOptions options)
: options_(options), keyboard_(options.keyboard), paused_(options.paused),
  waiting_for_command_(options.wait_for_command)
{
  if (!std::isfinite(options.timestep) || options.timestep <= 0.0) {
    throw std::invalid_argument("timestep must be finite and positive");
  }
  if (mj_version() != mjVERSION_HEADER || mj_version() != 3013000) {
    throw std::runtime_error("MuJoCo headers and core must both be 3.13.0");
  }
  char error[2048]{};
  model_ = mj_loadXML(scene_path.c_str(), nullptr, error, sizeof(error));
  if (!model_) {throw std::runtime_error(std::string("Cannot load scene: ") + error);}
  try {
    model_->opt.timestep = options.timestep;
    data_ = mj_makeData(model_);
    if (!data_) {throw std::runtime_error("Cannot allocate MuJoCo data");}
    if (options.initial_keyframe == "zero") {
      // 仅在启动时恢复模型的 qpos0；这与 SDK 的软件置零是两件事。
      mj_resetData(model_, data_);
    } else {
      const int key = mj_name2id(model_, mjOBJ_KEY, options.initial_keyframe.c_str());
      if (key < 0) {
        throw std::runtime_error("Missing initial keyframe: " + options.initial_keyframe);
      }
      mj_resetDataKeyframe(model_, data_, key);
    }
    const int base = mj_name2id(model_, mjOBJ_JOINT, "floating_base");
    if (options.initial_base_height) {
      if (!std::isfinite(*options.initial_base_height)) {
        throw std::invalid_argument("initial_base_height must be finite");
      }
      if (base < 0 || model_->jnt_type[base] != mjJNT_FREE) {
        throw std::runtime_error("initial_base_height requires floating_base free joint");
      }
      // 出生高度只设一次；之后自由基座完全由重力、接触与电机力矩决定。
      data_->qpos[model_->jnt_qposadr[base] + 2] = *options.initial_base_height;
    }
    mj_forward(model_, data_);
    if (options.fixed_base) {
      if (base < 0 || model_->jnt_type[base] != mjJNT_FREE) {
        throw std::runtime_error("fixed_base requires floating_base free joint");
      }
      base_qpos_address_ = model_->jnt_qposadr[base];
      base_dof_address_ = model_->jnt_dofadr[base];
      initial_base_pose_.assign(data_->qpos + base_qpos_address_,
        data_->qpos + base_qpos_address_ + 7);
    }
    sdk_ = std::make_unique<SimSdk>(model_, data_, mutex_);
  } catch (...) {
    if (data_) {mj_deleteData(data_);}
    mj_deleteModel(model_);
    data_ = nullptr;
    model_ = nullptr;
    throw;
  }
}

MujocoRuntime::~MujocoRuntime()
{
  request_stop();
  sdk_.reset();
  if (data_) {mj_deleteData(data_);}
  if (model_) {mj_deleteModel(model_);}
}

SimSdk & MujocoRuntime::sdk() noexcept {return *sdk_;}

void MujocoRuntime::restore_fixed_base_unlocked()
{
  if (!options_.fixed_base) {return;}
  // 仅供悬空调试：固定机身不是实机动力学，不应拿它验证站立或行走稳定性。
  std::copy(initial_base_pose_.begin(), initial_base_pose_.end(),
    data_->qpos + base_qpos_address_);
  std::fill_n(data_->qvel + base_dof_address_, 6, 0.0);
}

void MujocoRuntime::step()
{
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (waiting_for_command()) {
    // 初始 time=0 期间仍让 ControllerManager 完成 spawner/激活/命令写入。
    // 启动门不能被单步或直接调用 step() 绕过，也不修改用户的 paused 状态。
    if (control_callback_) {control_callback_(data_->time, 0.0);}
    release_startup_gate_unlocked();
    return;
  }
  restore_fixed_base_unlocked();
  keyboard_.advance(model_->opt.timestep);
  if (control_callback_) {control_callback_(data_->time, model_->opt.timestep);}
  sdk_->apply_commands_unlocked();
  mj_step(model_, data_);
  restore_fixed_base_unlocked();
  // step 后刷新派生状态，反馈和 IMU 与当前 qpos/qvel 对应。
  mj_forward(model_, data_);
  if (post_step_callback_) {post_step_callback_(model_, data_);}
}

void MujocoRuntime::set_control_callback(std::function<void(double, double)> callback)
{
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  control_callback_ = std::move(callback);
}

void MujocoRuntime::process_control()
{
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (paused() || waiting_for_command()) {keyboard_.clear();}
  if (control_callback_) {control_callback_(data_->time, 0.0);}
  release_startup_gate_unlocked();
}

void MujocoRuntime::set_post_step_callback(
  std::function<void(const mjModel *, mjData *)> callback)
{
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  post_step_callback_ = std::move(callback);
  // 待命门还未打开时也必须交付初始传感帧，避免上层等传感器、下层等命令的死锁。
  if (post_step_callback_) {post_step_callback_(model_, data_);}
}

void MujocoRuntime::set_paused(bool paused)
{
  paused_.store(paused);
  if (paused) {keyboard_.clear();}
}

void MujocoRuntime::set_point_cloud_provider(std::function<PointCloudSample()> provider)
{
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  point_cloud_provider_ = std::move(provider);
}

PointCloudSample MujocoRuntime::point_cloud_snapshot()
{
  std::function<PointCloudSample()> provider;
  {
    const std::lock_guard<std::recursive_mutex> lock(mutex_);
    provider = point_cloud_provider_;
  }
  // 取传感快照时不持物理锁或 viewer 锁；采样端永远不反向获取 viewer 锁。
  return provider ? provider() : PointCloudSample{};
}

void MujocoRuntime::release_startup_gate_unlocked()
{
  if (!waiting_for_command()) {return;}
  // 直接检查已写入 SDK 的执行参数，避免额外订阅上层话题或在控制器就绪前放行。
  // 全零帧不代表电机已开始保持；收到任意非零 P/D/前馈后只解锁这一次。
  const bool has_actuation = std::any_of(
    sdk_->commands_.begin(), sdk_->commands_.end(), [](const auto & command) {
      return command.p != 0.0 || command.d != 0.0 || command.torque_ff != 0.0;
    });
  if (has_actuation) {waiting_for_command_.store(false);}
}

void MujocoRuntime::request_stop() noexcept {stop_requested_.store(true);}

void MujocoRuntime::run_gui()
{
  mjvCamera camera;
  mjvOption visual_options;
  mjvPerturb perturb;
  mjv_defaultCamera(&camera);
  mjv_defaultOption(&visual_options);
  // 正常界面显示 URDF 原色外观，隐藏用于物理接触的半透明碰撞几何。
  visual_options.geomgroup[1] = 1;
  visual_options.geomgroup[4] = 0;
  mjv_defaultPerturb(&perturb);
  auto adapter = std::make_unique<ControlledAdapter>([this](int key) {
      if (key == GLFW_KEY_SPACE) {set_paused(!paused());}
      if (key == GLFW_KEY_RIGHT && paused() && !waiting_for_command()) {
        step_requests_.fetch_add(1);
      }
    }, keyboard_, options_.keyboard.enabled,
    [this] {return !paused() && !waiting_for_command() && running();});
  auto * adapter_ptr = adapter.get();
  // Simulate 含有较大的原生 UI 数组，应与官方示例一样放在堆上。
  auto viewer_owner = std::make_unique<mujoco::Simulate>(
    std::move(adapter), &camera, &visual_options, &perturb, true);
  auto & viewer = *viewer_owner;
  PointCloudScene cloud_scene(viewer);
  adapter_ptr->viewer = &viewer;
  adapter_ptr->tracking_body = mj_name2id(model_, mjOBJ_BODY, "base_link");
  // passive 界面的 run 只用于状态显示，不负责推进物理。
  viewer.run = paused() || waiting_for_command() ? 0 : 1;

  // 这里的 model/data 属于显示副本，GUI 的原生编辑功能不能越过控制接口。
  mjModel * display_model = mj_copyModel(nullptr, model_);
  mjData * display_data = display_model ? mj_copyData(nullptr, display_model, data_) : nullptr;
  if (!display_model || !display_data) {
    if (display_data) {mj_deleteData(display_data);}
    if (display_model) {mj_deleteModel(display_model);}
    throw std::runtime_error("Cannot allocate GUI snapshot");
  }
  std::exception_ptr physics_error;
  std::thread physics([&] {
      try {
        viewer.Load(display_model, display_data, "rcdog controlled simulation");
        if (options_.keyboard.enabled) {
          const mujoco::MutexLock view_lock(viewer.mtx);
          // Load/RenderLoop 会初始化相机，因此在加载完成后只设置一次跟随。
          // 后续鼠标旋转、缩放以及原生 Esc 自由视角都继续生效，不逐帧覆盖它们。
          adapter_ptr->follow_base(true);
          viewer.cam.distance = 3.5;
          viewer.cam.azimuth = 135.0;
          viewer.cam.elevation = -22.0;
        }
        const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::duration<double>(model_->opt.timestep));
        auto deadline = std::chrono::steady_clock::now();
        auto next_display = deadline;
        while (running() && !viewer.exitrequest.load()) {
          if (waiting_for_command()) {
            process_control();
          } else if (!paused()) {
            step();
          } else if (step_requests_.load() != 0U) {
            step_requests_.fetch_sub(1);
            step();
          } else {
            process_control();
          }
          const auto now = std::chrono::steady_clock::now();
          if (now >= next_display) {
            const auto cloud = point_cloud_snapshot();
            const mujoco::MutexLock view_lock(viewer.mtx);
            // 运行状态由 Runtime 决定，原生叠加文字必须与 Space 的实际状态一致。
            viewer.run = paused() || waiting_for_command() ? 0 : 1;
            {
              const std::lock_guard<std::recursive_mutex> state_lock(mutex_);
              mj_copyData(display_data, display_model, data_);
            }
            // 禁止渲染副本的滑块、关键帧或重置反过来修改这份最新快照。
            viewer.pending_.reset = false;
            viewer.pending_.load_key = false;
            viewer.pending_.load_from_history = false;
            viewer.pending_.zero_ctrl = false;
            viewer.qpos_.assign(display_data->qpos, display_data->qpos + model_->nq);
            viewer.qpos_prev_ = viewer.qpos_;
            viewer.ctrl_.assign(display_data->ctrl, display_data->ctrl + model_->nu);
            viewer.ctrl_prev_ = viewer.ctrl_;
            cloud_scene.update(cloud, adapter_ptr->show_cloud);
            viewer.Sync();
            next_display = now + std::chrono::milliseconds(16);
          }
          deadline += period;
          if (deadline < now - std::chrono::milliseconds(20)) {deadline = now;}
          std::this_thread::sleep_until(deadline);
        }
      } catch (...) {
        physics_error = std::current_exception();
        request_stop();
      }
      viewer.exitrequest.store(1);
    });
  std::exception_ptr render_error;
  try {
    viewer.RenderLoop();
  } catch (...) {
    render_error = std::current_exception();
  }
  request_stop();
  keyboard_.clear();
  physics.join();
  mj_deleteData(display_data);
  mj_deleteModel(display_model);
  if (render_error) {std::rethrow_exception(render_error);}
  if (physics_error) {std::rethrow_exception(physics_error);}
}

}  // namespace sim_controller
