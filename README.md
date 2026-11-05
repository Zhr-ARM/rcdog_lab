# RCDog Lab

面向 Robocon2027 的四足机器人训练与部署框架。训练部分基于 Isaac Lab 和 JEPLO，提供四个独立 Python 任务；策略导出后，可在原生 MuJoCo 或 ROS 2 控制链中测试。

本仓库提供任务、地形、感知、训练、推理与部署链仿真代码。复杂地形策略仍在优化，示例模型与软件启动检查分别记录，见 [运行结果与能力边界](docs/RESULTS.md)。

> 本项目自有代码采用 **GPL-3.0**，第三方组件保留各自许可。随附 LeJEPA 的实际 LICENSE 为 **CC-BY-NC-4.0**，包含非商业条款，不能将整个仓库视为 MIT 或无条件商用。详见 [第三方说明](THIRD_PARTY_NOTICES.md)。

## 项目流程

```mermaid
flowchart LR
    A[四阶段 Python 任务] --> B[Isaac Lab / CTS + JEPA]
    B --> C[学生策略 + 感知 ONNX]
    C --> D[原生 MuJoCo 策略测试]
    C --> E[ROS 2 部署链仿真]
```

- 四个任务各自配置速度、奖励、地形比例、难度课程和训练预算。
- 阶段之间可选择任意已保存 checkpoint 接训，不要求使用上一阶段最后一个模型。
- 换阶段初始化该阶段的地形课程；恢复同一次运行则继续阶段进度和课程前沿。
- 原生 MuJoCo 用于快速测试策略；ROS 2 仿真用于检查站立交接、消息和关节控制链。

## 目录

```text
rcdog_lab/
├── JEPLO/
│   ├── training/
│   │   ├── rcdog_parkour/    # RCDog、四阶段任务和传感器
│   │   ├── go2_parkour/      # RCDog复用的公共执行代码
│   │   ├── rsl_rl/           # 本项目使用的CTS训练器
│   │   ├── lejepa/           # JEPA统计损失依赖，保留原许可
│   │   ├── resources/rcdog/  # 训练USD、URDF及网格
│   │   └── scripts/          # train / play / sim2sim
│   └── deployment/
│       ├── rcdog_sim2sim/    # 原生MuJoCo与构建入口
│       └── odin1_depth_pub/  # 点云到25×60距离图
├── rc_dog2027/src/           # ROS 2部署链仿真
└── docs/                    # 安装、模型、结果、来源和发布说明
```

完整 Isaac Sim、Isaac Lab、训练日志、权重和构建目录不随源码分发。RCDog 当前依赖的公共 Go2 Python 代码保留；本精简版不附带 Go2 机器人资源，也不宣称支持 Go2 任务。

## 安装与第一次训练

先按 [安装说明](docs/INSTALL.md) 准备训练或仿真环境。在仓库根目录记录路径：

```bash
export RCDOG_ROOT="$PWD"
cd "$RCDOG_ROOT/JEPLO/training"

# 默认第一阶段，无需下载模型
python scripts/rcdog/train.py --iterations 6000 --run_name stage1_flat
```

默认无窗口、4096 个环境。可用 `--num_envs 32 --iterations 1` 做短时启动检查；这只检查软件运行，不代表训练收敛。

## 四阶段训练

配置入口位于 `JEPLO/training/rcdog_parkour/rcdog_parkour/tasks/`。四个阶段独立继承公共配置，不逐阶段继承。

| 阶段 | 任务 ID | 配置文件 | 默认预算 | 历史参数依据 |
|---|---|---|---:|---|
| 平地 | `RCDog-Stage1-Flat` | `stage1_flat.py` | 6000 | v0.1.1 |
| 基础地形 | `RCDog-Stage2-BasicTerrain` | `stage2_basic_terrain.py` | 6999 | v0.2 |
| 沟壑、高墙、独木桥 | `RCDog-Stage3-Obstacles` | `stage3_obstacles.py` | 8000 | v0.3 |
| 梅花桩、轮胎阵 | `RCDog-Stage4-Precision` | `stage4_precision.py` | 1000 | v0.11短训方案 |

例如从第一阶段的 `model_3000.pt` 开始第二阶段，再训练5000次更新：

```bash
python scripts/rcdog/train.py \
  --task RCDog-Stage2-BasicTerrain \
  --resume --load_run '^stage1_flat$' --checkpoint '^model_3000[.]pt$' \
  --iterations 5000 --run_name stage2_basic_terrain
```

`stage_iterations` 与 `--iterations` 是阶段更新预算；显式 `--max_iterations` 保留全局目标语义。checkpoint 文件索引从0开始，`model_3000.pt` 已完成3001次更新。完整流程、恢复方式、地形比例及调参位置见 [训练指南](JEPLO/training/rcdog_parkour/rcdog_parkour/tasks/ReadMe.md)。

## play、sim2sim 与 TensorBoard

```bash
# 查看第二阶段最新学生模型；新运行自动读取保存的阶段配置
python scripts/rcdog/play.py \
  --student --num_envs 10 --load_run '^stage2_basic_terrain$'

# 指定单个地形、等级和模型
python scripts/rcdog/play.py \
  --task RCDog-Stage4-Precision --student \
  --terrain stepping_stones --terrain-level 4 --num_envs 2 \
  --load_run '^stage4_precision$' --checkpoint '^model_17500[.]pt$'

# 原生MuJoCo：先下载并解压配对ONNX包
python scripts/rcdog/sim2sim.py \
  --model-dir "$RCDOG_ROOT/JEPLO/models/rcdog/v0.3_16500" \
  --speed-preset obstacle

python -m tensorboard.main --logdir logs/rsl_rl/rcdog_loco --port 6006
```

图形窗口需要可用的显示会话，按运行机器设置 `DISPLAY`。独立 MuJoCo 可以在没有 Isaac Sim 的环境中运行，详见 [原生仿真指南](JEPLO/deployment/rcdog_sim2sim/README.md)。

## ROS 2 部署链仿真

```bash
cd "$RCDOG_ROOT/rc_dog2027"
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to bring_up
source install/setup.bash

# 默认只起立，无需ONNX
ros2 launch bring_up sim.launch.py

# 下载ROS2模型包后，起立并交接到感知策略
ros2 launch bring_up sim.launch.py mode:=rl
```

模型包布局和解压后安装步骤见 [模型说明](docs/MODELS.md)，控制链和运行参数见 [ROS 2 指南](rc_dog2027/ReadMe.md)。当前示例固定为 `v0.3/model_16500.pt` 的配对学生模型。实机硬件接入需要另行完成校准和测试，当前发布检查使用仿真后端。

## 模型、结果与来源

- [模型下载与续训包](docs/MODELS.md)（[首版附件](https://github.com/Zhr-ARM/rcdog_lab/releases/tag/v0.1.0)）
- [实际运行检查与地形能力](docs/RESULTS.md)
- [源码来源与发布改动](docs/SOURCES.md)
- [上传范围和提交说明](docs/RELEASE.md)
- [第三方说明](THIRD_PARTY_NOTICES.md)与[GPL-3.0许可证](LICENSE)

框架版本 `v0.1.0` 与训练实验版本 `v0.11` 分别编号。模型文件、配置、完成更新数和框架版本共同确定一个可复现的运行。
