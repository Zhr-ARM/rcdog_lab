# dog_control

RCDog 的 12 关节 `ros2_control` 命令控制器。插件名为 `dog_control/JointCommandController`，仿真中的运行名为 `joint_command_controller`。接收一整帧位置、P、D、前馈力矩，写入硬件的四个命令接口，并发布完整关节反馈。

## 接口合同

所有输入与反馈都使用 **URDF 关节侧坐标**，硬件插件负责电机安装方向、软件零位和外置减速比换算。

| 通道 | 消息/接口 | 内容 |
| --- | --- | --- |
| `~/commands` | `dog_control/msg/JointCommandArray` | `float64[12] position, p, d, torque_ff` |
| 硬件命令 | `position`, `effort`, `kp`, `kd` | 分别对应 `position`, `torque_ff`, `p`, `d` |
| 硬件状态 | `position`, `velocity`, `effort` | 实际关节位置、速度、驱动力矩 |
| `~/states` | `sensor_msgs/msg/JointState` | `header.stamp`、`name`、`position`、`velocity`、`effort` |

位置单位 rad，速度 rad/s，前馈和驱动力矩 Nm，P 为 Nm/rad，D 为 Nm·s/rad。目标速度固定为零，关节侧控制含义为：

```text
torque = p * (position_target - position) - d * velocity + torque_ff
```

四个数组都必须含 12 个数，编号固定如下；配置 `joints` 使用同一完整顺序。

| ID | 关节名称 |
| --- | --- |
| 0 | fl_hip_joint |
| 1 | fl_thigh_joint |
| 2 | fl_calf_joint |
| 3 | fr_hip_joint |
| 4 | fr_thigh_joint |
| 5 | fr_calf_joint |
| 6 | rl_hip_joint |
| 7 | rl_thigh_joint |
| 8 | rl_calf_joint |
| 9 | rr_hip_joint |
| 10 | rr_thigh_joint |
| 11 | rr_calf_joint |

启用时以当前实际关节位置作为目标，P/D/前馈为零；停用时把 P/D/前馈清零。接收端只保留最新整帧，下一次控制更新统一写入 12 个关节。命令保持到下一帧或控制器停用。配置阶段检查 12 个唯一且非空的关节名称，激活时检查所需接口完整性。

按当前约定，不检查命令的 NaN/Inf 或 P/D 非负性，也不检查反馈数值或据此清零。停用期间执行的消息回调丢弃命令，重新激活时清空已缓存命令。

`state_publish_rate` 默认 100 Hz，非正值关闭状态发布但仍每周期读取状态。反馈使用 `SensorDataQoS`；订阅者需兼容 best effort。通用配置参考保留在 `config/controllers.yaml`，仿真实际配置位于 `sim_controller/config/controllers.yaml`。

仿真 time=0 等待或暂停时，管理循环以 period=0 调用 update，状态按墙钟节拍重发，消息时间戳仍是当前仿真时间；迟加入的上层订阅者也能取得完整状态。

## 构建与运行示例

```bash
cd rc_dog2027
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to bring_up
source install/setup.bash
ros2 launch bring_up sim.launch.py
```

仿真控制更新为 500 Hz，物理步长 1 ms。该 launch 现在默认启用自由基座与 `dog_motion/motion_node`，从零关节趴伏姿态自动起立。

本包保留独立的控制器启动入口；已有 ControllerManager 和对应硬件接口时可以单独执行：

```bash
ros2 launch dog_control controllers.launch.py
```

该 launch 只 spawn `joint_state_broadcaster` 和 `joint_command_controller`，不启动仿真器或动作节点，也不包含 MuJoCo 逻辑。`bring_up` 总 launch 包含此入口，未来实机编排也可以复用。

查看完整关节反馈：

```bash
ros2 topic echo /joint_command_controller/states --qos-reliability best_effort
```
