#include "sim_controller/sim_sdk.hpp"

#include <stdexcept>
#include <string>

namespace sim_controller
{

SimSdk::SimSdk(mjModel * model, mjData * data, std::recursive_mutex & mutex)
: model_(model), data_(data), mutex_(mutex)
{
  if (model_ == nullptr || data_ == nullptr) {
    throw std::invalid_argument("SimSdk requires a MuJoCo model and data");
  }

  std::lock_guard<std::recursive_mutex> lock(mutex_);
  std::array<int, kJointCount> joint_ids{};
  std::array<int, kJointCount> actuator_ids{};
  for (std::size_t index = 0; index < kJointCount; ++index) {
    const std::string joint_name{kJointNames[index]};
    const std::string actuator_name = joint_name + "_motor";
    const int joint = mj_name2id(model_, mjOBJ_JOINT, joint_name.c_str());
    const int actuator = mj_name2id(model_, mjOBJ_ACTUATOR, actuator_name.c_str());
    if (joint < 0 || actuator < 0) {
      throw std::invalid_argument("Missing joint or motor actuator: " + joint_name);
    }
    if (model_->jnt_type[joint] != mjJNT_HINGE) {
      throw std::invalid_argument("SDK joint must be a hinge: " + joint_name);
    }
    if (model_->actuator_trntype[actuator] != mjTRN_JOINT ||
      model_->actuator_trnid[2 * actuator] != joint)
    {
      throw std::invalid_argument("Motor actuator is not bound to joint: " + joint_name);
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (joint_ids[previous] == joint || actuator_ids[previous] == actuator) {
        throw std::invalid_argument("Duplicate SDK joint or actuator binding: " + joint_name);
      }
    }
    joint_ids[index] = joint;
    actuator_ids[index] = actuator;
    // MuJoCo joint id、qpos 地址、自由度地址不是同一个编号，必须分别保存。
    bindings_[index] = Binding{
      model_->jnt_qposadr[joint], model_->jnt_dofadr[joint], actuator};
  }
}

std::size_t SimSdk::checked_index(int joint_id)
{
  if (joint_id < 0 || joint_id >= static_cast<int>(kJointCount)) {
    throw std::out_of_range("SDK joint_id must be in [0, 11]");
  }
  return static_cast<std::size_t>(joint_id);
}

void SimSdk::write_command(
  double p, double d, double position, double torque_ff, int joint_id)
{
  const std::size_t index = checked_index(joint_id);
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  // 四个分量在同一临界区更新，物理线程不会读到半条命令。
  commands_[index] = Command{p, d, position, torque_ff};
}

void SimSdk::reset()
{
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  for (std::size_t index = 0; index < kJointCount; ++index) {
    // 仅改变读数的参考零位，不调用 mj_resetData，也不改动真实 qpos/qvel。
    zero_offsets_[index] = data_->qpos[bindings_[index].qpos_address];
    commands_[index].position = 0.0;
  }
}

MotorState SimSdk::read_command(int joint_id)
{
  const std::size_t index = checked_index(joint_id);
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const auto & binding = bindings_[index];
  const double direction = kMotorDirections[index];
  const double reduction = kReductions[index];
  // 逐字段赋值，避免增加速度后沿用旧的两字段聚合初始化而把力矩填进速度。
  // qfrc_actuator 不含重力和接触力；除以外置减速比还原到模组输出端。
  MotorState state;
  state.position = direction * reduction *
    (data_->qpos[binding.qpos_address] - zero_offsets_[index]);
  state.velocity = direction * reduction * data_->qvel[binding.dof_address];
  state.torque = direction * data_->qfrc_actuator[binding.dof_address] / reduction;
  return state;
}

void SimSdk::apply_commands_unlocked()
{
  for (std::size_t index = 0; index < kJointCount; ++index) {
    const auto & binding = bindings_[index];
    const auto & command = commands_[index];
    const double direction = kMotorDirections[index];
    const double reduction = kReductions[index];
    const double position = direction * reduction *
      (data_->qpos[binding.qpos_address] - zero_offsets_[index]);
    const double velocity = direction * reduction * data_->qvel[binding.dof_address];

    // 模拟 J60 模组内的 PD，目标速度固定为零；对外增益属于模组输出端。
    const double motor_torque = command.p * (command.position - position) -
      command.d * velocity + command.torque_ff;
    // 当前 MJCF 使用 gear=1 的纯力矩 motor；外置减速只在此处换算一次。
    data_->ctrl[binding.actuator_id] = direction * reduction * motor_torque;
  }
}

}  // namespace sim_controller
