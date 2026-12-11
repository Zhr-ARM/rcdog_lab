#pragma once

#include <array>
#include <mutex>

#include <mujoco/mujoco.h>

#include "description/hardware_common.hpp"

namespace dog_sim_control
{

inline constexpr std::array<double, dog_hw::kJointCount> kSimDirections{
  -1.0, -1.0, -1.0,
  -1.0,  1.0,  1.0,
   1.0, -1.0, -1.0,
   1.0,  1.0,  1.0};

inline constexpr std::array<double, dog_hw::kJointCount> kSimReductions{
  1.0, 1.0, 2.0,
  1.0, 1.0, 2.0,
  1.0, 1.0, 2.0,
  1.0, 1.0, 2.0};

class MujocoRuntime;

class SimSdk
{
public:
  SimSdk(mjModel * model, mjData * data, std::recursive_mutex & mutex);

  void reset();
  void zero_all();
  void write_all(const std::array<dog_hw::MotorCommand, dog_hw::kJointCount> & commands);
  void read_all(
    std::array<dog_hw::MotorState, dog_hw::kJointCount> & states,
    std::array<double, dog_hw::kJointCount> & zero_offsets) const;

private:
  friend class MujocoRuntime;

  struct Binding
  {
    int qpos_adr{0};
    int dof_adr{0};
    int actuator_id{0};
  };

  bool has_actuation_unlocked() const noexcept;
  void apply_commands_unlocked() noexcept;

  mjModel * model_;
  mjData * data_;
  std::recursive_mutex & mutex_;
  std::array<Binding, dog_hw::kJointCount> bindings_{};
  std::array<dog_hw::MotorCommand, dog_hw::kJointCount> commands_{};
  std::array<double, dog_hw::kJointCount> zero_offsets_{};
};

}  // namespace dog_sim_control
