#include "dog_sim_control/mujoco_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <thread>
#include <utility>

#include <GLFW/glfw3.h>
#include "glfw_adapter.h"
#include "glfw_dispatch.h"
#include "simulate.h"
#include "dog_sim_control/sim_sdk.hpp"
#if defined(__linux__)
#define GLFW_EXPOSE_NATIVE_X11
#include <GLFW/glfw3native.h>
#endif

namespace dog_sim_control
{
namespace
{

class ControlledAdapter final : public mujoco::GlfwAdapter
{
public:
  ControlledAdapter(
    std::function<void(int)> callback, KeyboardTeleop & keyboard,
    bool available, std::function<bool()> running)
  : callback_(std::move(callback)), keyboard_(keyboard), available_(available),
    running_(std::move(running)), window_(glfwGetCurrentContext())
  {
#if defined(__linux__)
    if (available_) {
      display_ = glfwGetX11Display();
      const std::array<int, 6> keys{
        GLFW_KEY_W, GLFW_KEY_S, GLFW_KEY_A, GLFW_KEY_D, GLFW_KEY_Q, GLFW_KEY_E};
      for (std::size_t i = 0U; i < keys.size(); ++i) {
        physical_codes_[i] = glfwGetKeyScancode(keys[i]);
      }
    }
#endif
  }

  mujoco::Simulate * viewer{nullptr};
  int tracking_body{-1};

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

    if (available_ && drive_key && act == GLFW_RELEASE) {
      keyboard_.key_event(drive, false);
    }
    if (available_ && !editing && !modified) {
      if (key == GLFW_KEY_F11 && act == GLFW_PRESS && viewer) {
        follow_base(viewer->cam.type != mjCAMERA_TRACKING);
        return;
      }
      if (drive_key && keyboard_.snapshot().enabled) {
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
    if (editing) {
      mujoco::GlfwAdapter::OnKey(key, scancode, act);
      return;
    }
    if (key == GLFW_KEY_SPACE || key == GLFW_KEY_RIGHT) {
      if (act == GLFW_PRESS) {
        block_held_keys();
        keyboard_.clear();
        callback_(key);
      }
      return;
    }
    if (key == GLFW_KEY_BACKSPACE || key == GLFW_KEY_LEFT) {
      return;
    }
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
    for (std::size_t i = 0U; i < physical_codes_.size(); ++i) {
      const int code = physical_codes_[i];
      const bool down = code > 0 && code < 256 &&
        (static_cast<unsigned char>(physical[code / 8]) & (1U << (code % 8)));
      if (!down) {blocked_until_release_[i] = false;}
      else if (block_down) {blocked_until_release_[i] = true;}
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
: options_(std::move(options)), keyboard_(options_.keyboard), paused_(options_.paused),
  waiting_for_command_(options_.wait_for_command)
{
  if (!std::isfinite(options_.timestep) || options_.timestep <= 0.0) {
    throw std::invalid_argument("timestep must be finite and positive");
  }
  if (mj_version() != mjVERSION_HEADER) {
    throw std::runtime_error("MuJoCo header/library version mismatch");
  }
  char error[2048]{};
  model_ = mj_loadXML(scene_path.c_str(), nullptr, error, sizeof(error));
  if (!model_) {
    throw std::runtime_error(std::string("Cannot load MJCF scene: ") + error);
  }
  try {
    model_->opt.timestep = options_.timestep;
    data_ = mj_makeData(model_);
    if (!data_) {throw std::runtime_error("Cannot allocate mjData");}
    if (options_.initial_keyframe == "zero") {
      mj_resetData(model_, data_);
    } else {
      const int key = mj_name2id(model_, mjOBJ_KEY, options_.initial_keyframe.c_str());
      if (key < 0) {throw std::runtime_error("Missing keyframe: " + options_.initial_keyframe);}
      mj_resetDataKeyframe(model_, data_, key);
    }
    const int base = mj_name2id(model_, mjOBJ_JOINT, "floating_base");
    if (options_.initial_base_height) {
      if (base < 0 || model_->jnt_type[base] != mjJNT_FREE) {
        throw std::runtime_error("floating_base free joint required");
      }
      data_->qpos[model_->jnt_qposadr[base] + 2] = *options_.initial_base_height;
    }
    mj_forward(model_, data_);
    if (options_.fixed_base) {
      if (base < 0 || model_->jnt_type[base] != mjJNT_FREE) {
        throw std::runtime_error("fixed_base requires floating_base free joint");
      }
      base_qpos_adr_ = model_->jnt_qposadr[base];
      base_dof_adr_ = model_->jnt_dofadr[base];
      initial_base_pose_.assign(data_->qpos + base_qpos_adr_, data_->qpos + base_qpos_adr_ + 7);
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
  std::copy(initial_base_pose_.begin(), initial_base_pose_.end(), data_->qpos + base_qpos_adr_);
  std::fill_n(data_->qvel + base_dof_adr_, 6, 0.0);
}

void MujocoRuntime::release_startup_gate_unlocked()
{
  if (waiting_for_command() && sdk_->has_actuation_unlocked()) {
    waiting_for_command_.store(false);
  }
}

void MujocoRuntime::step()
{
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (waiting_for_command()) {
    if (control_callback_) {control_callback_(data_->time, 0.0);}
    release_startup_gate_unlocked();
    return;
  }
  restore_fixed_base_unlocked();
  if (control_callback_) {control_callback_(data_->time, model_->opt.timestep);}
  sdk_->apply_commands_unlocked();
  mj_step(model_, data_);
  restore_fixed_base_unlocked();
  mj_forward(model_, data_);
}

void MujocoRuntime::process_control()
{
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (paused() || waiting_for_command()) {keyboard_.clear();}
  if (control_callback_) {control_callback_(data_->time, 0.0);}
  release_startup_gate_unlocked();
}

void MujocoRuntime::set_control_callback(std::function<void(double, double)> callback)
{
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  control_callback_ = std::move(callback);
}

void MujocoRuntime::set_paused(bool paused)
{
  paused_.store(paused);
  if (paused) {keyboard_.clear();}
}

void MujocoRuntime::run_gui()
{
  mjvCamera camera;
  mjvOption visual_options;
  mjvPerturb perturb;
  mjv_defaultCamera(&camera);
  mjv_defaultOption(&visual_options);
  visual_options.geomgroup[1] = 1;
  visual_options.geomgroup[4] = 0;
  mjv_defaultPerturb(&perturb);

  auto adapter = std::make_unique<ControlledAdapter>(
    [this](int key) {
      if (key == GLFW_KEY_SPACE) {set_paused(!paused());}
      if (key == GLFW_KEY_RIGHT && paused() && !waiting_for_command()) {
        step_requests_.fetch_add(1U);
      }
    },
    keyboard_, options_.keyboard.enabled,
    [this] {return !paused() && !waiting_for_command() && running();});
  auto * adapter_ptr = adapter.get();
  auto viewer_owner = std::make_unique<mujoco::Simulate>(
    std::move(adapter), &camera, &visual_options, &perturb, true);
  auto & viewer = *viewer_owner;
  adapter_ptr->viewer = &viewer;
  adapter_ptr->tracking_body = mj_name2id(model_, mjOBJ_BODY, "base_link");
  viewer.run = paused() || waiting_for_command() ? 0 : 1;

  mjModel * display_model = mj_copyModel(nullptr, model_);
  mjData * display_data = display_model ? mj_copyData(nullptr, display_model, data_) : nullptr;
  if (!display_model || !display_data) {
    if (display_data) {mj_deleteData(display_data);}
    if (display_model) {mj_deleteModel(display_model);}
    throw std::runtime_error("Cannot allocate GUI display snapshot");
  }

  std::exception_ptr physics_error;
  std::thread physics([&] {
      try {
        viewer.Load(display_model, display_data, "rcdog controlled simulation");
        if (options_.keyboard.enabled) {
          const mujoco::MutexLock view_lock(viewer.mtx);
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
            step_requests_.fetch_sub(1U);
            step();
          } else {
            process_control();
          }
          const auto now = std::chrono::steady_clock::now();
          if (now >= next_display) {
            const mujoco::MutexLock view_lock(viewer.mtx);
            viewer.run = paused() || waiting_for_command() ? 0 : 1;
            {
              const std::lock_guard<std::recursive_mutex> state_lock(mutex_);
              mj_copyData(display_data, display_model, data_);
            }
            viewer.pending_.reset = false;
            viewer.pending_.load_key = false;
            viewer.pending_.load_from_history = false;
            viewer.pending_.zero_ctrl = false;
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
      ::glfwPostEmptyEvent();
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
  viewer_owner.reset();
  mj_deleteData(display_data);
  mj_deleteModel(display_model);
  mujoco::Glfw().glfwTerminate();
  if (render_error) {std::rethrow_exception(render_error);}
  if (physics_error) {std::rethrow_exception(physics_error);}
}

}  // namespace dog_sim_control
