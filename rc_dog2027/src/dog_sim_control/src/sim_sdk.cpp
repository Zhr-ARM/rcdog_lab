#include "dog_sim_control/sim_sdk.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace dog_sim_control
{

SimSdk::SimSdk(mjModel * model, mjData * data, std::recursive_mutex & mutex)
: model_(model), data_(data), mutex_(mutex)
{
  if (!model_ || !data_) {
    throw std::invalid_argument("SimSdk requires valid mjModel and mjData");
  }
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  for (std::size_t i = 0U; i < dog_hw::kJointCount; ++i) {
    const std::string jname{dog_hw::kJointNames[i]};
    const std::string aname = jname + "_motor";
    const int jid = mj_name2id(model_, mjOBJ_JOINT, jname.c_str());
    const int aid = mj_name2id(model_, mjOBJ_ACTUATOR, aname.c_str());
    if (jid < 0 || aid < 0 || model_->jnt_type[jid] != mjJNT_HINGE ||
      model_->actuator_trntype[aid] != mjTRN_JOINT || model_->actuator_trnid[2 * aid] != jid)
    {
      throw std::invalid_argument("Missing or invalid MuJoCo joint/actuator: " + jname);
    }
    bindings_[i] = {model_->jnt_qposadr[jid], model_->jnt_dofadr[jid], aid};
  }
}

void SimSdk::reset()
{
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  for (std::size_t i = 0U; i < dog_hw::kJointCount; ++i) {
    zero_offsets_[i] = data_->qpos[bindings_[i].qpos_adr];
    commands_[i].position = 0.0;
  }
}

void SimSdk::zero_all()
{
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  commands_.fill({});
}

void SimSdk::write_all(const std::array<dog_hw::MotorCommand, dog_hw::kJointCount> & commands)
{
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  for (std::size_t i = 0U; i < dog_hw::kJointCount; ++i) {
    commands_[i] = dog_hw::quantize_j60_command(commands[i]);
  }
}

void SimSdk::read_all(
  std::array<dog_hw::MotorState, dog_hw::kJointCount> & states,
  std::array<double, dog_hw::kJointCount> & zero_offsets) const
{
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  zero_offsets = zero_offsets_;
  for (std::size_t i = 0U; i < dog_hw::kJointCount; ++i) {
    const auto & b = bindings_[i];
    const double dir = kSimDirections[i];
    const double red = kSimReductions[i];
    states[i].motor_id = static_cast<std::uint8_t>(i % dog_hw::kMotorsPerBus);
    states[i].position = dir * red * (data_->qpos[b.qpos_adr] - zero_offsets_[i]);
    states[i].velocity = dir * red * data_->qvel[b.dof_adr];
    states[i].torque = dir * data_->qfrc_actuator[b.dof_adr] / red;
  }
}

bool SimSdk::has_actuation_unlocked() const noexcept
{
  // J60 16-bit signed torque [-40, 40] encodes 0.0 as 32768 (~0.00061 Nm); threshold > 1 LSB.
  for (const auto & c : commands_) {
    if (c.kp > 0.0 || c.kd > 0.0 || std::abs(c.torque) > 1.5e-3) {
      return true;
    }
  }
  return false;
}

void SimSdk::apply_commands_unlocked() noexcept
{
  for (std::size_t i = 0U; i < dog_hw::kJointCount; ++i) {
    const auto & b = bindings_[i];
    const auto & c = commands_[i];
    const double dir = kSimDirections[i];
    const double red = kSimReductions[i];
    const double pos = dir * red * (data_->qpos[b.qpos_adr] - zero_offsets_[i]);
    const double vel = dir * red * data_->qvel[b.dof_adr];
    const double motor_torque = c.kp * (c.position - pos) - c.kd * vel + c.torque;
    data_->ctrl[b.actuator_id] = dir * red * motor_torque;
  }
}

}  // namespace dog_sim_control
