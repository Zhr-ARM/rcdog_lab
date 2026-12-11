# RCDog Lab — Zero-Copy 1000 Hz ROS 2 Control Stack

基于 **ROS 2 Humble** 与 **ros2_control** 的四足机器人仿真/实机统一控制栈（V2 零拷贝高频架构，兼容 **DreamWaQ** 与 **HIMLoco** 通用 JSON 推理）。

## 包结构（6 Packages，0 自定义消息）

| 包名 | 职责 |
| :--- | :--- |
| `description` | 参数化 `urdf/robot.urdf.xacro`（`backend:=sim\|real` 自动挂载插件）、MJCF 赛场及公共无锁 `TripleBuffer` 头库 `hardware_common.hpp` |
| `dog_sim_control` | 1000 Hz MuJoCo 3.13.0 物理后端 + 内嵌 `ControllerManager` + `MujocoSystem`（12 关节 + 11 维 IMU 接口）+ 60 FPS `WASDQE` 键盘可视化 |
| `dog_real_control` | 实机双插件：`J60System`（4 路 SocketCAN 独立 500 Hz 无锁收发、失联保护、退出 3s 缓降）+ `WitImuSensor`（串口低延迟定长状态机 + 30 Hz 巴特沃斯滤波） |
| `dog_motion` | 1000 Hz 进程内 `dog_motion/MotionController` 插件（平滑起立/卧倒、1000 Hz 解析逆运动学位控、通用 ONNX Runtime 1.23.2 后台异步推理与 60° 倾角安全哨兵） |
| `dog_teleop` | 手柄遥控节点（`/cmd_vel`、`/dog_motion/posture`、`/dog_motion/estop`） |
| `bring_up` | 模块化总启动入口 `sim.launch.py` 与 `real.launch.py` |

## 构建

环境依赖：Ubuntu 22.04、ROS 2 Humble（`ros2_control`、`ros2_controllers`、`xacro`）、GLFW3、`pip install mujoco==3.13.0 onnxruntime==1.23.2`。

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --parallel-workers 2 --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

> 实机工控机无需安装 MuJoCo，构建时跳过仿真包即可：
> `colcon build --symlink-install --packages-skip dog_sim_control --cmake-args -DCMAKE_BUILD_TYPE=Release`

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
