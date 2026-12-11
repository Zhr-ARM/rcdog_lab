# RCDog Lab (`dreamwaq/himloco`)

面向 Robocon2027 的四足机器人盲走强化学习训练（**DreamWaQ / HIMLoco**）、通用 **ONNX + JSON** 契约导出与 **ROS 2 零拷贝 1000 Hz** 仿真/实机统一部署仓库。

> 本仓库自有代码采用 **GPL-3.0** 许可，第三方组件保留各自原始许可，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 整体流程

```mermaid
flowchart LR
    A["Isaac Gym 训练 (DreamWaQ / HIMLoco)"] --> B["通用导出 (policy.onnx + JSON 契约)"]
    B --> C["Viser 网页 3D Sim2Sim 验证"]
    B --> D["rc_dog2027 ROS 2 1000Hz 零拷贝仿真与实机"]
```

## 目录结构

```text
rcdog_lab/
├── dreamwaq/                         # Isaac Gym 训练与通用导出/Sim2Sim 框架
│   ├── legged_gym/
│   │   ├── legged_gym/envs/cdut_dog/ # RCDog 机器人环境、课程、域随机化与奖励配置
│   │   ├── legged_gym/scripts/       # train.py / play.py 训练与回放入口
│   │   ├── legged_gym/sim2sim/       # export_dreamwaq.py 导出器与 Viser 远程 Sim2Sim
│   │   └── resources/robots/cdut_dog/# 训练端 URDF 与网格资源
│   └── rsl_rl/                       # DreamWaQ (CENet 上下文估计 + Actor-Critic PPO)
├── rc_dog2027/                       # ROS 2 Humble 零拷贝 1000 Hz 仿真与实机控制栈
│   └── src/
│       ├── description/              # 参数化 URDF/Xacro、MJCF 赛场与无锁 TripleBuffer 头库
│       ├── dog_sim_control/          # 1000 Hz MuJoCo 后端 + 内嵌 ControllerManager + WASDQE 界面
│       ├── dog_real_control/         # 实机双插件：4 路 500 Hz SocketCAN J60System + WitImuSensor
│       ├── dog_motion/               # 1000 Hz 进程内控制器（起立/卧倒、位控 IK、通用 DreamWaQ/HIMLoco 推理）
│       ├── dog_teleop/               # 手柄遥控节点
│       └── bring_up/                 # 模块化 sim.launch.py 与 real.launch.py
└── docs/                             # 环境与发布参考文档
```

> 训练日志（`logs/`）、模型权重（`*.pt` / `*.onnx`）及 `colcon` 编译产物不纳入 Git 跟踪。

---

## 1. 训练与模型导出（`dreamwaq/`）

在配置好 Isaac Gym Preview 4 的训练环境中依次安装 `rsl_rl` 与 `legged_gym`：

```bash
pip install -e dreamwaq/rsl_rl
pip install -e dreamwaq/legged_gym

# 启动 cdut_dog DreamWaQ 训练
cd dreamwaq/legged_gym
python legged_gym/scripts/train.py --task=cdut_dog --headless

# 将最新或指定 checkpoint 导出为通用 policy.onnx + policy_config.json
cd legged_gym/sim2sim
python exporters/export_dreamwaq.py --log_dir ../../logs/cdut_dog/<run_dir>

# 可选：启动 Viser 远程 3D Sim2Sim（浏览器访问 http://127.0.0.1:8080）
python sim2sim_viser.py --port 8080
```

---

## 2. ROS 2 零拷贝仿真与实机部署（`rc_dog2027/`）

环境要求：Ubuntu 22.04、ROS 2 Humble（`ros2_control`、`ros2_controllers`、`xacro`）、GLFW3、`pip install mujoco==3.13.0 onnxruntime==1.23.2`。

```bash
cd rc_dog2027
source /opt/ros/humble/setup.bash
colcon build --symlink-install --parallel-workers 2 --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash

# 仿真默认启动（mode:=rl，自动加载模型契约，支持 WASDQE 键盘驱动）
ros2 launch bring_up sim.launch.py

# 切换运动模式（rl | kinematic | stand）或任意 DreamWaQ / HIMLoco 模型目录
ros2 launch bring_up sim.launch.py mode:=kinematic
ros2 launch bring_up sim.launch.py model_dir:=/path/to/exported_model

# 实机启动（实机编译可加 --packages-skip dog_sim_control）
ros2 launch bring_up real.launch.py mode:=rl
```
