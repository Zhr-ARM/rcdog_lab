# RCDog Lab

面向 ROBOCON 2027 足式机器人障碍赛的四足机器人训练与跨仿真验证框架。`v0.2.0` 将 `JEPLO/` 整体升级为基于 **Livox MID-360** 的 `cdutdog_parkour` 训练与 **MuJoCo + Viser** 交互式验证体系，并在 `JEPLO/models/` 中随库附带 **倒装 14°（主力）** 与 **原装正装 30°（免改支架）** 两套已校验的学生 ONNX 模型，克隆仓库即可直接启动 Viser 验证。

详细跨仿真评测与能力边界见 [运行结果与能力边界](docs/RESULTS.md)。

> 本项目自有代码采用 **GPL-3.0**，第三方组件保留各自许可。随附 LeJEPA 的实际 LICENSE 为 **CC-BY-NC-4.0**，包含非商业条款，不能将整个仓库视为 MIT 或无条件商用。详见 [第三方说明](THIRD_PARTY_NOTICES.md)。

## 项目流程

```mermaid
flowchart LR
    A[纯平地预训 2000 轮] --> B[六障碍混合 + 平地保底 CTS + JEPA]
    B --> C[学生策略 + 感知 ONNX]
    C --> D[MuJoCo + Viser 单项障碍与 ROBOCON 全场]
    C --> E[实机 / ROS 2 MID-360 部署]
```

- **两阶段接力训练**：先纯平地预训 2,000 轮（建立稳定对称步态与冻结平地参考 `FlatReference`），再通过 `flat_to_obstacles.py` 自动接力至六大比赛障碍混合训练（梅花桩、沟壑组合、独木桥、高墙、轮胎阵、砖木坑，另固定保留 20% 平地）。
- **核心算法与工程改进（`v0.2.0`）**：
  - 修复 JEPA 采样时间错位与全环境学生蒸馏；新增训练期专用 300 点地形高度重建头（部署端零额外开销）；
  - `SmallViT` 细粒度 `patch_size=(2, 4)` + 7 扫滑窗聚合 + `20–60 ms` 真实步级延迟队列 + `±8 mm` 标定偏移扰动 + `0–20%` Perlin 丢点；
  - 修复地形刚体摩擦上限截断（恢复 `[0.4, 1.2]` 全域随机化），新增梅花桩踩桩居中奖励与独木桥边距约束；
  - `torch.compile` + BF16 Autocast + 环形缓冲加速（L40 单轮约 `4.5–5.5 s`）。
- **双构型共存与全自动 Sim2Sim**：同时支持 **额鼻斜肩倒装 14°（主力推荐）** 与 **原装额头正装 30° 方案 A（免改支架）**，`cdutdog_sim2sim` 自动读取所选模型的 `params/env.yaml`，一键同步 MuJoCo 头部支架物理碰撞体、浏览器 3D 外观及雷达视场/量程。

## 目录

```text
rcdog_lab/
├── JEPLO/
│   ├── training/
│   │   ├── cdutdog_parkour/         # CDUTDog 障碍赛任务、奖励、课程、严格终止与 MID-360 感知
│   │   ├── go2_parkour/             # 复用的底层地形与扫描公共代码（仅保留 mid360.npy）
│   │   ├── rsl_rl/                  # 修复版 CTS + JEPA 训练器与自动 ONNX 导出
│   │   ├── lejepa/                  # JEPA 统计损失依赖，保留原 CC-BY-NC-4.0 许可
│   │   ├── resources/cdut_dog/      # 双构型 URDF/XML（inverted14 & upright30）及全部网格
│   │   └── scripts/                 # train.py / play.py / flat_to_obstacles.py
│   ├── deployment/
│   │   ├── cdutdog_sim2sim/         # MuJoCo + Viser 交互仿真 + ROBOCON 2027 全场 14m×6m 地图
│   │   └── lidar_depth_pub/         # Livox MID-360 ROS 2 点云转 25×60 深度图节点
│   └── models/                      # 随库附带的 3 套已校验 ONNX 学生模型（开箱即跑）
│       ├── inverted14_optb_v4_iter16500/   # 倒装 14° 主力综合最优
│       ├── inverted14_optb_v4_iter18000/   # 倒装 14° 手操/低速梅花桩最强
│       └── upright30_orig30_iter22000/     # 原装正装 30° 方案 A 最佳档
├── rc_dog2027/src/                  # ROS 2 部署链仿真（沿用 v0.1.0 ODIN1 接口，待同步至 MID-360）
└── docs/                            # 安装、模型、结果、来源和发布说明
```

## 快速体验 Sim2Sim（无需 Isaac Sim / GPU）

本仓库已随库附带 3 套校验通过的 ONNX 学生模型，克隆后即可直接启动 Viser 在浏览器体验 6 项单项障碍及 ROBOCON 2027 障碍赛全场地图：

```bash
cd JEPLO/deployment/cdutdog_sim2sim
python -Bu main.py --port 18088
```

打开浏览器访问 [http://127.0.0.1:18088](http://127.0.0.1:18088)：
- 下拉栏可在 `inverted14_optb_v4_iter16500`、`inverted14_optb_v4_iter18000`、`upright30_orig30_iter22000` 间自由切换，物理支架与雷达外参自动匹配；
- 键盘 `W/S/A/D` 平移、`Q/E` 转向（默认上限 `0.75 m/s`）；在 **ROBOCON 障碍赛全场** 可勾选「自动跑全场」观看演示，按任意方向键随时接管。

详情见 [Sim2Sim 指南](JEPLO/deployment/cdutdog_sim2sim/README.md)。

## 训练与构型切换

先按 [安装说明](docs/INSTALL.md) 准备 Isaac Lab 训练环境。默认配置对应主力 **倒装 14°（`inverted14`）**：

```bash
cd JEPLO/training

# 阶段 1：纯平地预训 2,000 轮
python -u scripts/train.py --task cdutdog --max_iterations 2000 --run_name my_flat

# 阶段 2：从平地第 2000 轮接力六大障碍混合训练（默认 20,000 轮，可用 flat_to_obstacles.py 自动接力）
python -u scripts/train.py --task cdutdog --obstacles \
  --resume --load_run '^my_flat$' --checkpoint '^model_1999\.pt$' \
  --max_iterations 20000 --student_env_ratio 0.25 --warmup_iters 0 1000 \
  --run_name my_obstacles
```

如需切换为 **原装额头正装 30°（方案 A）** 重新训练：
1. 将 `JEPLO/training/resources/cdut_dog/urdf/cdut_dog_mid360_upright30.urdf` 覆盖为 `cdut_dog_mid360.urdf`；
2. 在 `JEPLO/training/cdutdog_parkour/tasks/env_cfg.py` 中将 `mid360 = Mid360Cfg()` 改为 `Mid360Upright30Cfg()`（均定义于 `cdutdog_parkour/sensor/mid360_cfg.py`）。

## ROS 2 部署链说明

`rc_dog2027/` 保持 `v0.1.0` 状态（当前传感器配置为 ODIN1，详见 [ROS 2 指南](rc_dog2027/ReadMe.md)）。接入 `v0.2.0` 的 MID-360 模型时，请以 [模型与外参说明](docs/MODELS.md) 中的外参、FOV 与 `25×60` 双帧协议对齐 `lidar_depth_pub` 与 `dog_motion`。

## 文档索引

- [随库模型与雷达外参](docs/MODELS.md)
- [跨仿真评测结果与能力边界](docs/RESULTS.md)
- [安装指南](docs/INSTALL.md)
- [源码来源与发布改动](docs/SOURCES.md)
- [发布范围与提交说明](docs/RELEASE.md)
- [第三方说明](THIRD_PARTY_NOTICES.md) 与 [GPL-3.0 许可证](LICENSE)
