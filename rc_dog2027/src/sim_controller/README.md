# sim_controller

为当前 RCDog MuJoCo 模型提供 C++ 仿真电机 SDK、`ros2_control` 硬件插件及原生界面运行器。SDK 接口采用电机模组输出端坐标，每个物理步执行一次 PD，再把力矩交给模型中的关节执行器。物理周期为 1 ms，`ros2_control` 更新周期为 2 ms。本包保留后端 `launch/sim.launch.py` 和 `config/controllers.yaml`，不依赖 `dog_motion` 或 `bring_up`；完整仿真由 `bring_up` 组合各包入口。

## 构建与启动

使用 ROS 2 Humble、`ros2_control`、`ros2_controllers`、GLFW、X11 和 MuJoCo 3.13.0。CMake 使用当前 Python 环境中的同版本核心库和头文件，首次构建获取 MuJoCo 官方 Simulate 与 lodepng 源码。

```bash
cd rc_dog2027
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to bring_up
source install/setup.bash
ros2 launch bring_up sim.launch.py
```

`bring_up` 总入口组合本包后端、`dog_control` 控制器入口和所选的 `dog_motion` 动作入口；动作模式和总入口参数见 `bring_up` 文档。后端读取本包 `config/controllers.yaml`，控制器入口 spawn `joint_state_broadcaster` 与 `joint_command_controller`。全 12 关节从 URDF 零角度的趴伏构型开始，出生基座高度 0.0472294933 m；每次启动在初始化姿态后调用一次 SDK `reset()`。物理时间先在 0 等待非零 PD/前馈真正写入 SDK。上层在完整反馈和命令订阅者齐备后开始动作计时，默认保持起始目标 0.5 秒、用五次曲线在 2.5 秒内过渡到站立角并加入起立助力，再用 1 秒平滑增加最终站立前馈。合计 4 个仿真秒完成目标和前馈过渡，之后持续保持，ROS 准备耗时不计入。

全程关节侧 P=30、D=1 不变。起立前馈为 `4*b*(1-b)*rise_torque_ff`，其中 `b` 是五次位置插值系数，默认峰值助力为每腿 `[0, -4, 0]` Nm；最后 1 秒保持站姿，把最终 `torque_ff` 从零平滑增加至配置值。上层只分阶段调整位置目标和前馈，底层 SDK 继续逐步执行收到的 PD/前馈命令。两种前馈都是轨迹或固定姿态估计，不是自动重力补偿；参数和完整前馈数组见 [dog_motion](../dog_motion/README.md)。

命令采用 **URDF 关节侧的绝对位置（rad）、P、D、前馈力矩（Nm）**，固定 FL/FR/RL/RR，各腿 hip/thigh/calf。硬件插件负责换算为模组侧 SDK 命令，目标速度固定为零；导出 `position/velocity/effort` 三个关节侧状态。`/joint_command_controller/states` 以默认 100 Hz 发布带时间戳的完整 `JointState`，使用 `SensorDataQoS`。消息和配置详见 [dog_control](../dog_control/README.md)。该 ROS 接口与下文 SDK 的软件零位、模组侧单位不同。

启动参数示例：

```bash
# 无界面完成起立并保持到 8 个仿真秒；duration=0 表示持续运行。
ros2 launch bring_up sim.launch.py headless:=true duration:=8.0
# 打开界面后先保持暂停。
ros2 launch sim_controller sim.launch.py paused:=true
# 只启动后端，不运行上层动作，也不等待非零命令。
ros2 launch sim_controller sim.launch.py keyboard:=false
```

`fixed_base` 现在默认 false，起立由真实关节力矩、重力和接触完成。设为 true 才启用原有固定基座关节调试方式，不能用该模式验证站立。`initial_keyframe` 默认 `zero` 表示模型 qpos0，`initial_base_height` 只覆盖一次出生高度，负值保留关键帧高度。总入口按所选动作决定 `wait_for_command`，独立于用户 `paused`：启动门解锁不会取消暂停，全零增益/前馈也不会解锁。通用 C++ `RuntimeOptions` 默认仍加载 home，便于独立 C++ 调用。站立配置与动作范围见 [dog_motion](../dog_motion/README.md)。

## 单独启动后端

```bash
ros2 launch sim_controller sim.launch.py
```

此入口只启动 MuJoCo 和内嵌 ControllerManager，不 spawn 控制器，也不启动上层动作；单独使用时 `wait_for_command` 默认 false，物理时间正常推进。

若需分终端组装起立链路，可以显式打开等待门，再分别启动各包入口：

```bash
# 终端 1：等待控制命令后再推进物理时间。
ros2 launch sim_controller sim.launch.py wait_for_command:=true
# 终端 2：已有 ControllerManager 后加载并激活控制器。
ros2 launch dog_control controllers.launch.py
# 终端 3：控制器就绪后发送站立动作。
ros2 launch dog_motion stand.launch.py
```

## 原生界面

界面使用 MuJoCo 官方 Simulate，渲染独立的状态副本。鼠标和 Camera 控件照常使用，控制键为：

正常显示保留 URDF 各外观部件的原始 RGBA（含透明度），默认显示 group 1 外观、隐藏 group 4 碰撞体；站立动作不改变机器人配色。

| 按键 | 行为 |
| --- | --- |
| W / S | 前进 / 后退 |
| A / D | 向左 / 向右平移 |
| Q / E | 向左 / 向右转向 |
| F8 | teleop / 原生快捷键模式切换，并清空速度命令 |
| F9 | 显示 / 隐藏当前雷达点云，默认显示，关闭驾驶键盘时仍可使用 |
| F11 | 跟随 base_link / 自由视角切换；键盘模式默认跟随 |
| Ctrl + Up / Down | 档位增减 10%，范围 10%–100% |
| Space | 暂停/继续物理运行，并清空速度命令 |
| Right | 暂停时推进一个物理步；启动等待门关闭时不推进 |

Backspace 和历史回退已拦截，原生重置、关键帧以及关节/控制滑块不会修改真实仿真世界。SDK 软件置零仅在启动姿态初始化后执行一次；键盘不触发额外置零，ROS 命令目标始终按绝对 URDF 坐标解释。关闭窗口或在启动终端按 `Ctrl+C` 退出。

`keyboard:=true` 时直接使用当前 MuJoCo 窗口，不需要额外终端或键盘节点。上限为 vx/vy 各 1.2 m/s、wz 2 rad/s，默认 50% 档；命令变化率为 vx/vy 各 1.5 m/s²、wz 3 rad/s²，按仿真时间推进。普通松键沿同一斜坡减速。失焦、编辑 UI、暂停、F8 切换和 GUI 心跳过期则立即清空当前与目标速度，必须松开再按才能重新移动。Linux/X11 下查询服务器物理按键状态，失焦时 GLFW 合成的 RELEASE 不会解除仍按住按键的禁入状态。鼠标、Camera 和修饰键快捷键继续交给原生界面；teleop 模式只接管六个无修饰键，F8 可恢复其原生用途。

后端以 50 Hz 墙钟发布 `/cmd_vel`，只包含机身速度请求，不直接调用 SDK；上层动作/策略节点负责消费。`keyboard:=false` 或 `headless:=true` 时本包不发布 `/cmd_vel`，避免与外部输入源竞争。输入快照携带 GUI 轮询心跳，窗口停止处理事件时也不会无限重发旧速度。

键盘模式默认跟随 `base_link`，初始观察距离 3.5 m；鼠标仍可旋转和缩放。F11 切换跟随/自由相机，原生 Esc 也可退出跟随；界面不会逐帧强制改回跟随。不启用键盘时保留原有默认视角。

## 感知话题

| 话题 | 类型 / 采样率 | 内容 |
| --- | --- | --- |
| `/imu/data` | `sensor_msgs/Imu`，100 Hz 仿真时间 | `base_link` 坐标的 gyro、orientation、accelerometer |
| `/lidar/range_image` | `sensor_msgs/Image`，15 Hz 仿真时间 | `32FC1`、25×60、米，`frame_id=odin1` |

IMU 使用 MJCF 中与机身轴对齐的 `imu` site：四元数由 MuJoCo 的 wxyz 转为 ROS 的 xyzw，角速度取 site gyro，避免把惯性主轴方向误当作 `base_link` 方向。雷达使用 `odin1` site 的实时世界位置及旋转；每格四条子射线取最近欧氏距离，仰角 -45° 到 +45°，方位角 -60° 到 +60°，行/列均由负角到正角。有效最小距离 0.2 m、投射上限 6 m，无命中为正无穷。输出保持米制距离，不在后端归一化为策略输入。

原生窗口默认显示最近一次扫描的原始命中点，按距离从近红到远蓝着色，用 F9 开关。点的世界坐标在 15 Hz 扫描时保存，界面复用已有射线结果，至多抽样显示约 2200 点，不累计历史扫描。暂停时点云保持在原采样位置；隐藏点云仍正常扫描和推理。

这些点通过 MuJoCo 的 `user_scn` 作为纯显示几何叠加，不加入物理模型或参与碰撞，也不会成为雷达的扫描目标。显示使用原始命中点，策略继续读取原有的聚合、噪声和历史处理后的距离图；两者用途不同。

默认只射向地图 group 0/3，不包含机器人自身 group 1/4。组别、角度、格数和子射线数量可在 `sensors.yaml` 配置。射线 broad-phase 使用无限 cutoff，再按实际距离应用 6 m 上限，避免因大地面原点太远而错误漏检。

默认增强与训练的空间方案保持一致：距离高斯噪声 std=0.005 m，description 的 `odin1_spatial_profile.json` 作为经验空像素先验，missing_strength=0.25、cap=0.05、2×2 相关块；持续性按 15 Hz capture 周期换算。该先验混合了场景可见性和预处理影响，不是硬件 dropout 标定。时间丢帧和延迟默认关闭，可通过参数做压力实验；它们不是实测端到端延迟。

采样、增强和丢帧判断只在新物理扫描发生时执行。消息 header 保留 capture 时间，延迟交付不改写它。暂停和启动 time=0 待命时不制造新帧；为让晚加入订阅者获得初始观测，每 100 ms 墙钟重复交付已有快照，stamp 和像素内容不变。上层依训练规则在 10 Hz 取最新交付帧，允许重复同一 capture stamp，不应按 50 Hz policy 读取重新采噪声。

```bash
# 只启动后端，禁用键盘；参数仍可通过 ROS 参数覆盖。
ros2 launch sim_controller sim.launch.py keyboard:=false
# 无界面运行固定仿真时长；本入口不自动 spawn 控制器或动作。
ros2 launch sim_controller sim.launch.py headless:=true duration:=2.0
```

## SDK 接口

```cpp
#include "sim_controller/mujoco_runtime.hpp"
#include "sim_controller/sim_sdk.hpp"

sim_controller::RuntimeOptions options;
options.fixed_base = true;
sim_controller::MujocoRuntime runtime(scene_path, options);
auto & sdk = runtime.sdk();

sdk.reset();
sdk.write_command(30.0, 1.0, 0.08, 0.0, 0);
runtime.step();
const sim_controller::MotorState state = sdk.read_command(0);
// state.position: rad；state.velocity: rad/s；state.torque: Nm，均为模组输出端读数。
```

`write_command(p, d, position, torque_ff, joint_id)` 缓存该关节的整条命令，下一物理步生效。目标速度固定为零，`p` 的单位为 Nm/rad，`d` 为 Nm·s/rad。初始命令各字段均为零；写入后持续生效，直到被下一条命令覆盖。

`reset()` 将当前实际关节角记为软件零位，并把各关节的位置目标改为零；保留 P、D 和前馈力矩。它不改变物理位置、速度，也不重置整个仿真世界。

`read_command(joint_id)` 返回当前位置、速度和驱动力矩。位置相对最近一次软件置零，速度使用同一安装方向和减速比换算；力矩来自执行器实际输出，包含模型限幅的结果，不含重力或接触力。`joint_id` 超出 0–11 时读写接口抛出 `std::out_of_range`。

## 编号与坐标

| ID | 关节 | 安装方向 s | 外置减速比 r |
| --- | --- | --- | --- |
| 0 | FL hip | -1 | 1 |
| 1 | FL thigh | -1 | 1 |
| 2 | FL calf | -1 | 2 |
| 3 | FR hip | -1 | 1 |
| 4 | FR thigh | +1 | 1 |
| 5 | FR calf | +1 | 2 |
| 6 | RL hip | +1 | 1 |
| 7 | RL thigh | -1 | 1 |
| 8 | RL calf | -1 | 2 |
| 9 | RR hip | +1 | 1 |
| 10 | RR thigh | +1 | 1 |
| 11 | RR calf | +1 | 2 |

安装方向对应参考实机配置。`r` 仅表示模组之后的外置减速；小腿模组转动 2 rad，对应 URDF 关节转动 1 rad。设 MuJoCo 关节位置为 `q`、软件零位为 `q_zero`：

```text
position_motor = s * r * (q - q_zero)
velocity_motor = s * r * dq
torque_motor   = p * (position_target - position_motor)
                 - d * velocity_motor + torque_ff
torque_joint   = s * r * torque_motor
```

若希望沿用关节侧 P/D，应将增益除以 `r²` 后传给 SDK。例如关节侧 P=30、D=1，对小腿模组应写入 P=7.5、D=0.25。模型现有的关节侧力矩上限为髋/大腿 19.94 Nm、小腿 61 Nm；对应模组侧反馈上限为 19.94 Nm 和 30.5 Nm。

## 文件职责

- `keyboard_teleop.hpp/.cpp`：ROS 无关的六键状态、档位、速度斜坡和 GUI 心跳。
- `mujoco_sensors.hpp/.cpp`：同一物理世界的 IMU/雷达采样、单帧增强及延迟交付队列。
- `mujoco_runtime.hpp/.cpp`：唯一物理循环、原生显示副本、输入事件和步后采样钩子。
- `mujoco_node.cpp`：内嵌 ControllerManager、参数解析、时钟以及传感/速度 ROS 发布。
- `config/controllers.yaml`：后端 ControllerManager 配置。
- `config/keyboard.yaml`、`config/sensors.yaml`：键盘和传感参数，根节点名均为 `sim_controller`。

`sim_runtime`、键盘 helper、传感采样和 SDK 均不依赖 ROS。头文件中的采样钩子与 ControllerManager 管理钩子独立；注册采样钩子会先采集一次初始姿态，之后在每步 `mj_forward()` 后、同一物理锁内检查采样节拍。ROS 消息转换和发布在物理锁外完成。退出时记录最终 `base_link` 位姿与接触摘要，可用于 `headless`/`duration` 集成检查。
