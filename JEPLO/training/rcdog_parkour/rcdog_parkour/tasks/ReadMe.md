# RCDog 四阶段训练与查看效果

先按项目根目录说明准备 Isaac Lab 环境。以下命令均在仓库的 `JEPLO/training` 目录执行，使用已经激活的 Isaac Lab Python。任务参数直接编辑 Python 文件；运行中自动生成的 YAML／JSON 用于记录和复现。

## 1. 训练

四个任务各自继承公共环境与训练配置，不逐阶段继承。每个文件同时包含环境配置和 PPO 配置：

| 阶段与任务 ID | 任务文件 | 参数历史依据 | 默认预算与接续点 |
|---|---|---|---|
| 平地 `RCDog-Stage1-Flat` | [stage1_flat.py](stage1_flat.py) | 修复髋关节后的 v0.1.1 | 从零训练 6000 次更新 |
| 基础地形 `RCDog-Stage2-BasicTerrain` | [stage2_basic_terrain.py](stage2_basic_terrain.py) | v0.2 | 从 stage1_flat/model_3000.pt 接续 6999 次更新 |
| 沟壑、高墙、独木桥 `RCDog-Stage3-Obstacles` | [stage3_obstacles.py](stage3_obstacles.py) | v0.3 | 从 stage2_basic_terrain/model_9999.pt 接续 8000 次更新 |
| 梅花桩、轮胎阵 `RCDog-Stage4-Precision` | [stage4_precision.py](stage4_precision.py) | v0.11 | 从 stage3_obstacles/model_16500.pt 接续 1000 次更新 |

历史运行名只记录参数来源，不要求下载或保留作者的运行目录。第四阶段的 1000 次是当前短训试验预算，可以自行增加；这些默认预算不保证训练后达到比赛通过率。

```mermaid
flowchart LR
    S1["阶段 1：平地<br/>6000 次更新"] -->|"选 model_3000.pt"| S2["阶段 2：基础地形<br/>追加 6999 次"]
    S2 -->|"选 model_9999.pt"| S3["阶段 3：沟壑、墙、桥<br/>追加 8000 次"]
    S3 -->|"选 model_16500.pt"| S4["阶段 4：梅花桩、轮胎<br/>追加 1000 次"]
```

需要优化哪个阶段，就编辑该阶段文件：`commands` 调指令采样；`rewards` 调奖励；`terrain_settings` 调地形比例、尺寸、通过速度及升降级；末尾 PPO 类的 `stage_iterations` 调预算，`load_run`／`load_checkpoint` 调来源。机器人、PD、观测和网络公共定义继续复用。

| 阶段 | 地形采样比例 |
|---|---|
| 1 | 平地 100% |
| 2 | 平地 20%、碎石 20%、上坡 10%、下坡 10%、台阶 20%、矮木块 20% |
| 3 | 平地、沟壑、高墙、独木桥各 20%；碎石、矮木块、上坡、下坡各 5% |
| 4 | 平地 20%、梅花桩 35%、轮胎阵 15%、沟壑 10%；高墙、独木桥、碎石、矮木块各 5% |

四阶段使用同一接口：髋关节动作缩放 0.125，其他关节 0.25；名义 PD 为 30/1，每回合事件随机为 Kp 27～33、Kd 0.9～1.1。平地 vx 幅值 0.4～1.0 m/s、vy 幅值 0～0.6 m/s，分别随机正负，wz 为 -1～1 rad/s。教师／学生并行训练中学生占 25%，观测为 845 维并配合两帧 25×60 深度输入。

每条命令独立启动一个阶段，不会自动切换阶段。默认来源已写进各任务，因此完整流程可以直接运行：

```bash
# 第一阶段；不指定 --task 时也是这一阶段
python scripts/rcdog/train.py --task RCDog-Stage1-Flat

# 第二阶段默认选择第一阶段的 model_3000.pt
python scripts/rcdog/train.py --task RCDog-Stage2-BasicTerrain

# 第三阶段默认选择第二阶段的 model_9999.pt
python scripts/rcdog/train.py --task RCDog-Stage3-Obstacles

# 第四阶段默认选择第三阶段的 model_16500.pt
python scripts/rcdog/train.py --task RCDog-Stage4-Precision
```

可以自由选取来源轮数、运行名和本阶段预算，例如第一阶段训练 8000 次，第二阶段从其中的 5000 轮模型接着训练 6000 次：

```bash
python scripts/rcdog/train.py \
  --task RCDog-Stage1-Flat --run_name flat_a --iterations 8000

python scripts/rcdog/train.py \
  --task RCDog-Stage2-BasicTerrain \
  --resume --load_run '^flat_a$' --checkpoint '^model_5000[.]pt$' \
  --run_name basic_a --iterations 6000
```

`--iterations` 表示本阶段总更新预算。新运行从选定 checkpoint 开始计数；恢复同一次运行时扣除已经完成的部分，不会再次追加整份预算。`--max_iterations` 保留全局目标语义，显式提供时优先。

程序读取 checkpoint 内实际完成的更新数。`model_3000.pt` 已完成 3001 次更新，再更新 6999 次后完成 10000 次，最后保存为 `model_9999.pt`；文件序号和已完成数量相差 1 属于现有保存约定。

恢复同一次运行：

```bash
python scripts/rcdog/train.py \
  --task RCDog-Stage2-BasicTerrain \
  --resume --load_run '^stage2_basic_terrain$' \
  --checkpoint 'model_[0-9]+[.]pt' --run_name stage2_basic_terrain
```

不提供 `--iterations` 时继续 checkpoint 中保存的阶段预算。切换任务或另开新运行分支会继承模型和优化器，重新初始化地形课程；同一任务、同一运行断点恢复时保留课程前沿与阶段进度。修改参数做新试验请使用新的 `--run_name`，保留原结果。

默认 4096 个环境、无窗口，可用 `--num_envs` 调整；`--gui` 打开训练窗口。日志位于 `logs/rsl_rl/rcdog_loco/<run_name>/`，`--experiment_name` 可更换实验目录，训练和评测应使用相同实验名。`params/stage.json` 保存生效配置、来源和阶段预算，checkpoint 保存阶段进度。`RCDog-Locomotion` 保留为第四阶段兼容别名。发布版只支持 RCDog，不附带 Go2 机器人资源。

L0～L5 是阶段内部地形等级。每个环境独立统计同一级有效挑战，最近 5 次成功 4～5 次升级、3 次保持、0～2 次降级；L4 为目标尺寸，L5 增加余量。阶段三完整沟壑路线在本阶段 1000 次更新后由 30% 增至 80%；阶段四开始即为 80%。原有 PPO／CTS 和奖励日程继续沿全局计数推进。

阶段四保留当前训练方案：桩顶 L0～L5 为 28、26、24、22、20、20 cm，桩中心间距不变；轮胎为刚性有孔碰撞体。每次单脚新触地扣一次分，持续接触不重复；至少两足同时非法触地失败。梅花桩需覆盖六桩和出口平台；W 回合当前四足越过实体出口并直立保持 0.5 秒完成，退回会清零计时。桩区升级要求零踩地通过，教师和学生分别统计。

第四阶段首次、每 500 轮和结束时自动分别评测学生和教师，基准所有等级均为 20 cm 桩顶。`best_stones.json` 只按学生结果选优。前三阶段不启用梅花桩自动评测。

## 2. play

查看平地最新学生模型：

```bash
python scripts/rcdog/play.py --student --load_run '^stage1_flat$'
```

新运行会恢复保存的阶段和参数，再应用命令行选择。查看第二阶段混合地形、固定 L4：

```bash
python scripts/rcdog/play.py \
  --student --num_envs 20 --terrain-level 4 \
  --load_run '^stage2_basic_terrain$'
```

查看第四阶段指定 checkpoint 的梅花桩：

```bash
python scripts/rcdog/play.py \
  --student --num_envs 2 --terrain stepping_stones --terrain-level 4 \
  --load_run '^stage4_precision$' --checkpoint '^model_17500[.]pt$'
```

`--terrain tires` 查看轮胎阵；不指定 checkpoint 选该运行最新模型；不指定单个地形则展示该阶段的地形组合。在 Viewer Settings → Environment Index 切换机器人。移除 `--student` 查看教师。图形窗口使用当前图形会话的 `DISPLAY`，远程使用时请配置自己的桌面或转发环境。

`--terrain` 支持 `flat`、`gravel`、`ramp_up`、`ramp_down`、`stairs`、`blocks`、`gap_combo`、`wall`、`bridge`、`stepping_stones`、`tires`。`--terrain-level` 为 0～5。第四阶段普通 play 的 L0～L3 使用训练加宽桩，L4／L5 为原尺寸。入场容错可加 `--entry-yaw 5 --entry-offset 0.03`。

没有阶段记录的外部 checkpoint 可显式指定对应 `--task`；显式选择与来源不同的任务会采用所选任务配置，适合跨阶段对照。

固定梅花桩评测始终使用原 20 cm 桩面，结果写入运行目录的 `evaluation/`：

```bash
python scripts/rcdog/play.py \
  --task RCDog-Stage4-Precision \
  --evaluate-stones --eval-control body_forward \
  --eval-episodes 32 --eval-speed 0.35 \
  --load_run '^stage4_precision$' --checkpoint '^model_17500[.]pt$'
```

增加 `--eval-branch teacher` 评测教师。JSON 包含普通通过、零踩地通过、实体清障和失败原因。训练与额外 Isaac play 建议分开运行以控制显存占用。

## 3. sim2sim

模型保存时同步导出学生 ONNX。MuJoCo 可直接读取运行目录的 `exported/`，无需启动 Isaac Sim：

```bash
python scripts/rcdog/sim2sim.py \
  --model-dir logs/rsl_rl/rcdog_loco/stage4_precision \
  --speed-preset obstacle
```

默认完整 Robocon2027 地图，增加 `--terrain flat` 查看平地。此命令使用目录中当前导出的 ONNX；要选指定 checkpoint，先用学生 play 加载该 checkpoint 并完成导出。发布模型包的路径和依赖见项目根目录说明。

`W/S` 前后、`A/D` 横移、`Q/E` 转向，`Ctrl+↑/↓` 调档。`obstacle` 档前后 0.35 m/s、横移 0.12 m/s、转向 0.4 rad/s；`normal` 使用原配置。`--max-vx`、`--max-vy`、`--max-wz` 和 `--speed-scale` 可覆盖，`--command 0.6 0 0` 使用固定速度。详细选项运行 `python scripts/rcdog/sim2sim.py --help`。

## 4. TensorBoard

```bash
python -m tensorboard.main \
  --logdir logs/rsl_rl/rcdog_loco --host 127.0.0.1 --port 6006
```

本机打开 [TensorBoard](http://127.0.0.1:6006)。远程服务器运行时，在本机建立转发，替换 `user@training-host` 为自己的服务器：

```bash
ssh -N -L 16006:127.0.0.1:6006 user@training-host
```

然后打开 `http://127.0.0.1:16006`。`Stage/completed_iterations` 和 `Stage/progress` 显示阶段进度，横轴保留全局轮数。结合 `Terrain/robocon_*/success_rate` 与 `Episode/avg_terrain_level_*` 查看升级；阶段四固定学生评测为 `Evaluation/stones/`，教师为 `Evaluation/stones/teacher/`。复习回合的实际等级与前沿等级分开统计，不能单靠平均奖励或平均等级判断通过能力。
