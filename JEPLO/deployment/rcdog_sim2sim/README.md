# RCDog 原生 MuJoCo 策略测试

本入口在 MuJoCo 官方 C++ Simulate 窗口中运行学生 ONNX 策略，显示点云和网络实际接收的两帧深度图。默认加载本目录 `assets/robocon2027.xml` 中的 Robocon 场地；机器人来自 `JEPLO/training/resources/rcdog/` 的 URDF 与网格。

这是独立于 Isaac Sim 和 ROS2 的快速策略测试入口。经过 ROS2 消息、控制器和站立交接的部署仿真请使用 [`rc_dog2027`](../../../rc_dog2027/ReadMe.md)。启动成功不表示策略已通过全部障碍，也不代表实机验收。

## 环境与模型

需要 Linux、Python 3.10–3.12、CMake、C++17 编译器。图形模式需要可用的 OpenGL 桌面。首次运行创建独立 Python 环境、安装 `requirements.txt` 中的固定版本，并获取构建所需的 MuJoCo Simulate 源码与头文件；已有缓存后可离线重建。

源码仓库不包含权重。先按照[模型说明](../../../docs/MODELS.md)下载并解压 native 模型包，保留以下结构：

```text
模型运行目录/
├── exported/
│   ├── policy.onnx
│   ├── sensor_estimator.onnx
│   └── play_export.json
└── params/
    ├── env.yaml
    ├── agent.yaml
    └── profiles/             # 模型使用的传感器先验
```

完整 `.pt` 用于续训；本入口使用配对 ONNX 与对应参数，不需要 `.pt`。来源记录支持相对于 `exported/` 的路径。

## 启动

将 native 模型包解压到项目根目录后执行；其他存放位置请修改 `MODEL_DIR`：

```bash
MODEL_DIR="JEPLO/models/rcdog/v0.3_16500"
python3 JEPLO/deployment/rcdog_sim2sim/sim2sim.py --model-dir "$MODEL_DIR"
```

默认构建缓存位于 `JEPLO/deployment/rcdog_sim2sim/build/`。可用环境变量 `RCDOG_SIM2SIM_CACHE` 指定其他位置。未指定模型时，程序搜索训练日志中的完整学生导出；新克隆的源码需要先下载模型或完成训练导出。

```bash
# 检查模型与场景，不打开窗口
python3 JEPLO/deployment/rcdog_sim2sim/sim2sim.py \
  --model-dir "$MODEL_DIR" --prepare-only

# 平地短运行；command 是机身坐标下的 vx、vy、wz
python3 JEPLO/deployment/rcdog_sim2sim/sim2sim.py \
  --model-dir "$MODEL_DIR" --terrain flat --headless \
  --duration 5 --command 0.3 0 0

# 手动障碍档：小幅横移和转向
python3 JEPLO/deployment/rcdog_sim2sim/sim2sim.py \
  --model-dir "$MODEL_DIR" --speed-preset obstacle
```

`--terrain robocon` 是默认完整场地；`course` 是独立生成的并排测试道。其他可选项为 `flat boxes obstacles grid stairs inverted_stairs slope inverted_slope wave gap`，使用 `--difficulty` 和 `--seed` 指定其难度与随机布局。

## 键盘与速度

| 按键 | 功能 |
|---|---|
| W / S | 前进 / 后退 |
| A / D | 左 / 右横移 |
| Q / E | 左 / 右转向 |
| F8 | 遥控 / 原生按键模式 |
| F9 / F10 | 点云 / 网络深度图显示 |
| F11 | 跟随 / 自由相机 |
| Ctrl+↑ / Ctrl+↓ | 调整速度档位 |
| Space | 暂停 / 继续 |
| Backspace | 回入口并清空策略状态 |
| Ctrl+Q | 退出 |

`SIM2SIM_SPEED` 在 `sim2sim.py` 顶部定义默认速度。命令行 `--max-vx`、`--max-vy`、`--max-wz`、`--speed-scale` 优先；`--command VX VY WZ` 使用固定指令并关闭键盘速度选择。`--speed-preset obstacle` 使用 vx=0.35 m/s、vy=0.12 m/s、wz=0.4 rad/s。失去焦点、暂停、编辑文本或退出遥控模式时清空指令。

## 控制契约与输出

关节顺序、默认角度、动作缩放、PD、限幅和观测配置来自该模型的参数。感知输入为 `float32[1,2,25,60]`，本体历史为最新在前的 10×45；使用相同的 ODIN 球面距离定义，缺测和超出网络量程都编码为 1。保留源实现的机身坐标变换、策略节拍及感知隐状态更新。仿真不重放训练的全部质量、摩擦和外力随机化。

运行记录默认写入 `JEPLO/training/logs/rcdog_sim2sim/`；也可用 `--output-dir` 改到仓库外。记录包括场景、模型来源、`runtime.json`、`telemetry.csv` 和正常结束时的 `summary.json`。`--validate-onnx` 仅在模型包额外提供对应输入输出样本时使用。
