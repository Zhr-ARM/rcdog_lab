#pragma once

#include <array>
#include <cstddef>
#include <mutex>

#include <mujoco/mujoco.h>

namespace sim_controller
{

inline constexpr std::size_t kJointCount = 12;
// 固定编号：FL、FR、RL、RR，每条腿依次为 hip、thigh、calf。
inline constexpr std::array<const char *, kJointCount> kJointNames{
  "fl_hip_joint", "fl_thigh_joint", "fl_calf_joint",
  "fr_hip_joint", "fr_thigh_joint", "fr_calf_joint",
  "rl_hip_joint", "rl_thigh_joint", "rl_calf_joint",
  "rr_hip_joint", "rr_thigh_joint", "rr_calf_joint"};

// 来自参考项目 real 配置的模组安装方向；不是旧控制器的 logical 坐标映射。
inline constexpr std::array<double, kJointCount> kMotorDirections{
  -1.0, -1.0, -1.0,
  -1.0, 1.0, 1.0,
  1.0, -1.0, -1.0,
  1.0, 1.0, 1.0};
// 仅表示外置减速：小腿模组转动 2 rad，对应 URDF 关节转动 1 rad。
inline constexpr std::array<double, kJointCount> kReductions{
  1.0, 1.0, 2.0,
  1.0, 1.0, 2.0,
  1.0, 1.0, 2.0,
  1.0, 1.0, 2.0};

struct MotorState
{
  double position{0.0};  // 模组输出端位置，rad，相对于最近一次软件置零。
  double velocity{0.0};  // 模组输出端速度，rad/s，软件置零不会改变速度。
  double torque{0.0};    // 模组输出端驱动力矩，Nm。
};

class MujocoRuntime;
class MujocoSystem;

// 模拟电机 SDK：不拥有 model/data/mutex，其生命周期必须覆盖 SDK。
// 对外位置、速度、力矩及 PD 增益均属于模组输出端，不是 URDF 关节侧。
class SimSdk
{
public:
  SimSdk(mjModel * model, mjData * data, std::recursive_mutex & mutex);

  // 只缓存命令；目标速度固定为 0。真正的 PD 在下一物理步执行。
  void write_command(double p, double d, double position, double torque_ff, int joint_id);
  // 将当前物理关节角记为软件零位；保留 p/d/前馈，目标位置改为 0。
  void reset();
  MotorState read_command(int joint_id);

private:
  friend class MujocoRuntime;
  // ros2_control 需要读软件零位来维持绝对 URDF 坐标，不扩展电机 SDK 的三函数接口。
  friend class MujocoSystem;

  struct Command
  {
    double p{0.0};
    double d{0.0};
    double position{0.0};
    double torque_ff{0.0};
  };

  struct Binding
  {
    int qpos_address{0};
    int dof_address{0};
    int actuator_id{0};
  };

  static std::size_t checked_index(int joint_id);
  // 调用者先持有同一把 mutex，再调用本函数和 mj_step；不能启动第二个物理循环。
  void apply_commands_unlocked();

  mjModel * model_;
  mjData * data_;
  std::recursive_mutex & mutex_;
  std::array<Binding, kJointCount> bindings_{};
  std::array<Command, kJointCount> commands_{};
  std::array<double, kJointCount> zero_offsets_{};
};

}  // namespace sim_controller
