# 模型与续训 checkpoint

权重通过[本仓库 Releases](https://github.com/Zhr-ARM/rcdog_lab/releases/tag/v0.1.0)附件单独分发，不进入Git。框架首版对应 `v0.1.0`，模型示例使用历史 `v0.3/model_16500.pt`；它不是第四阶段最新或最优模型。

## 附件

| 文件 | 内容 | 用途 |
|---|---|---|
| `rcdog-v0.3_16500-native.tar.gz` | 配对ONNX、env/agent参数、导出记录、来源说明 | 原生MuJoCo |
| `rcdog-v0.3_16500-ros2.tar.gz` | 同一对ONNX、ROS2 manifest与来源说明 | ROS2部署链仿真 |
| `rcdog-stage-checkpoints.tar.gz` | 平地3000、基础地形9999、第三阶段16500的完整CTS checkpoint | 接续训练 |
| `SHA256SUMS` | 附件摘要 | 核对下载文件 |

两个ONNX包的策略与感知文件逐字节相同。续训必须使用完整 `.pt`，ONNX不包含教师、优化器或训练课程状态。

## 解压

在仓库根目录操作，下面以下载文件位于 `~/Downloads` 为例：

```bash
export RCDOG_ROOT="$PWD"
tar -xzf "$HOME/Downloads/rcdog-v0.3_16500-native.tar.gz" -C "$RCDOG_ROOT"
tar -xzf "$HOME/Downloads/rcdog-v0.3_16500-ros2.tar.gz" -C "$RCDOG_ROOT"
tar -xzf "$HOME/Downloads/rcdog-stage-checkpoints.tar.gz" -C "$RCDOG_ROOT"
```

按用途下载需要的包即可。解压后这些权重仍被 `.gitignore` 忽略。

```text
JEPLO/models/rcdog/v0.3_16500/
├── exported/
│   ├── policy.onnx
│   ├── sensor_estimator.onnx
│   └── play_export.json
├── params/{env,agent}.yaml
└── provenance.json

rc_dog2027/src/dog_motion/models/v0.3_16500/
├── policy.onnx
├── sensor_estimator.onnx
├── manifest.yaml
└── provenance.json
```

ROS工作区若已构建，需要让新下载的文件进入安装目录：

```bash
cd "$RCDOG_ROOT/rc_dog2027"
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select dog_motion
source install/setup.bash
ros2 launch bring_up sim.launch.py mode:=rl
```

也可使用ROS入口提供的 `model_dir` 参数直接指向源码中的模型目录。

## 续训包的公开运行名

| 来源历史运行 | 解压后的运行目录 | checkpoint | 已完成更新数 |
|---|---|---|---:|
| v0.1.1 | `stage1_flat` | `model_3000.pt` | 3001 |
| v0.2 | `stage2_basic_terrain` | `model_9999.pt` | 10000 |
| v0.3 | `stage3_obstacles` | `model_16500.pt` | 16501 |

运行目录位于 `JEPLO/training/logs/rsl_rl/rcdog_loco/`。checkpoint保持原始字节，公开目录名只是阶段映射。来源和摘要另存于包内 `checkpoint_manifest.json`。

有了续训包，可以直接启动第二至第四阶段。例如：

```bash
cd "$RCDOG_ROOT/JEPLO/training"
python scripts/rcdog/train.py --task RCDog-Stage4-Precision \
  --resume --load_run '^stage3_obstacles$' --checkpoint '^model_16500[.]pt$' \
  --iterations 1000 --run_name stage4_precision
```

如相同输出目录已存在，选择新运行名，或明确恢复该目录自身的checkpoint。

## 模型接口

- 本体观测每帧45维、历史10帧，共450维。
- 距离图为两帧 `25×60`，感知隐藏状态512维。
- 策略输出12个关节动作；髋关节缩放0.125，其余0.25。
- 策略50Hz、感知估计器10Hz；完整PD和关节映射以模型包的manifest/参数为准。

重新导出或替换策略时，同时替换配套感知模型、参数与来源记录。模型包仅提供仿真演示和训练接续，不构成实机验收。
