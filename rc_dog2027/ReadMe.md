# RCDog Lab — Zero-Copy 1000 Hz ROS 2 Control Stack

基于 **ROS 2 Humble** 与 **ros2_control** 的四足机器人仿真/实机统一控制栈（V2 零拷贝高频架构，兼容 **DreamWaQ** 与 **HIMLoco** 通用 JSON 推理）。

## 包结构（6 Packages，0 自定义消息）

| 包名 | 职责 |
| :--- | :--- |
| `description` | 参数化 `urdf/robot.urdf.xacro`（`backend:=sim\|real` 自动挂载插件）、MJCF 赛场及公共无锁 `TripleBuffer` 头库 `hardware_common.hpp` |
| `dog_sim_control` | 1000 Hz MuJoCo 3.13.0 物理后端 + 内嵌 `ControllerManager` + `MujocoSystem`（12 关节 + 11 维 IMU 接口）+ 60 FPS `WASDQE` 键盘可视化 |
| `dog_real_control` | 实机双插件：`J60System`（4 路 SocketCAN 独立 500 Hz 无锁收发、失联保护、退出 3s 缓降）+ `WitImuSensor`（串口低延迟定长状态机 + 30 Hz 巴特沃斯滤波） |
| `dog_motion` | 1000 Hz 进程内 `dog_motion/MotionController` 插件（平滑起立/卧倒、1000 Hz 解析逆运动学位控、通用 ONNX Runtime 1.23.2 后台异步推理与 60° 倾角安全哨兵） |
| `dog_teleop` | 手柄归一化输入（`/dog_motion/joy_axes`、`/dog_motion/posture`、`/dog_motion/estop`） |
| `bring_up` | 模块化总启动入口 `sim.launch.py` 与 `real.launch.py` |

## 构建

环境依赖：Ubuntu 22.04、ROS 2 Humble（`ros2_control`、`ros2_controllers`、`xacro`）、GLFW3、`pip install mujoco==3.13.0 onnxruntime==1.23.2`。

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --parallel-workers 2 --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

> 实机工控机无需安装 MuJoCo，构建时跳过仿真包即可：
> `colcon build --symlink-install --packages-ignore dog_sim_control --cmake-args -DCMAKE_BUILD_TYPE=Release`

## 手柄与速度配置

只在 `src/dog_motion/config/motion.yaml` 里设置 RL 满杆速度。纵向为正时使用 `rl_command_velocity_limit[0]`，为负时使用 `rl_command_reverse_limit`（填正数）。横移和偏航使用前一数组的第二、第三项。多轴按椭球约束等比例缩小。起步和松杆分别使用 `rl_command_acceleration_limit` 和 `rl_command_deceleration_limit`。手柄离开死区时的低速响应由 `gamepad_min_velocity` 决定，三项设为 0 即为线性。独立的运动学模式使用 `kinematic.command_limit`。

- 使用符号链接安装后，修改现有 YAML 只需重启对应节点。同一个已加载工作区的终端无需重新 source。普通安装仍需重建对应包。查看启动日志 `RL commands` 确认生效值。
- 实机默认 `use_teleop:=true`，仿真可选 `use_gamepad:=true`。手柄模式只接收 `/dog_motion/joy_axes`，消息为 `geometry_msgs/Vector3`，xyz 分别是归一化纵向、横向、偏航输入。控制器将换算后的请求发布到 `/cmd_vel` 供记录，单位为 m/s 和 rad/s。此值在联合限速与加减速处理之前。手柄模式不接收外部速度输入。
- 使用外部 `/cmd_vel` 时，实机选择 `use_teleop:=false`，仿真关闭手柄和键盘。独立启动 `motion.launch.py` 默认为外部输入，配套使用手柄时加 `gamepad_input:=true`。外部 Twist 直接使用物理单位，不经过摇杆换算。手柄的轴、方向、死区和按键在 `dog_teleop/config/teleop.yaml`。手柄断流时控制器按 `input_timeout` 处理，RL 重新接收输入需先回中。
- RL 模式起立后保持站姿，按 A 进入策略，B 卧倒，RB 急停。仿真无手柄时可通过姿态话题发送 `toggle`。默认实机策略、独立分发的权重及校验见 [模型说明](src/dog_motion/models/README.md)，仿真默认策略另行选择。9200 训练时纵向请求为 ±1.0 m/s，前进或后退设置为 1.50 m/s 会超出该范围。配置值不代表实机可达到的速度。
- 本分支实机映射对应 MID360 在前的特定接线。请核对 [腿位和记录说明](src/bring_up/scripts/README.md)、实机 Xacro 中的 IMU 安装偏航以及标零姿势。默认启动会使能并按当前位置设零。

## 运行

```bash
# 1. 仿真启动（默认 mode:=rl，GUI 内支持 WASDQE 移动、Ctrl+上下方向键换挡、空格暂停）
ros2 launch bring_up sim.launch.py

# 2. 切换运动模式（rl | kinematic | stand）
ros2 launch bring_up sim.launch.py mode:=kinematic
ros2 launch bring_up sim.launch.py mode:=stand

# 3. 切换 DreamWaQ（policy_config.json）或 HIMLoco（*.onnx.control.json）模型目录
ros2 launch bring_up sim.launch.py model_dir:=/path/to/model_dir

# 4. 姿态切换（站立 / 趴下）与状态查看
ros2 topic pub --once /dog_motion/posture std_msgs/msg/String "{data: lie}"
ros2 topic pub --once /dog_motion/posture std_msgs/msg/String "{data: stand}"
ros2 topic echo /joint_states
ros2 topic echo /imu/data

# 5. 实机启动（默认 mode:=rl，关闭外部状态广播可加 publish_states:=false）
ros2 launch bring_up real.launch.py mode:=rl
```
