# 随库模型与 MID-360 外参规范（v0.2.0）

`v0.2.0` 直接在 `JEPLO/models/` 下随库分发 **3 套已通过 `onnxruntime` 校验与 MuJoCo 实测的学生 ONNX 模型包**（每套约 14 MB，含 `policy.onnx`、`sensor_estimator.onnx`、10×2 组参考校验样本与完整 `params/{env,agent}.yaml`），克隆仓库即可直接用于 `cdutdog_sim2sim`。训练期大体积 `.pt` 断点与日志不进入 Git。

## 随库模型清单

| 目录名（`JEPLO/models/` 下） | 雷达构型 | 来源轮次 | 定位与特点 |
|---|---|---:|---|
| `inverted14_optb_v4_iter16500` | **额鼻斜肩倒装 14°**（主力推荐） | `16500` | 6 地形 MuJoCo 综合冠军（`36/42 = 85.7%`）；ROBOCON 自动跑 62.0 s 6 大核心障碍全通（1050 分） |
| `inverted14_optb_v4_iter18000` | **额鼻斜肩倒装 14°**（主力推荐） | `18000` | 综合第二（`35/42 = 83.3%`）；人工停走/低速/偏心梅花桩最强（`11/12`、`0.50 m/s` `3/3`、桩心边距 **`7.57 cm`**） |
| `upright30_orig30_iter22000` | **原装额头正装 30°**（免改支架） | `22000` | 原装对称 30° 支架 + 方案 A 最佳档；梅花桩 `11/12`（边距 `6.71 cm`）+ 独木桥 `4/4` + 高墙 `4/4` |

目录布局（三套完全一致）：

```text
JEPLO/models/<model_name>/
├── exported/
│   ├── policy.onnx                    # 学生策略网络（5.5 MB）
│   ├── sensor_estimator.onnx          # SmallViT + GRU 感知编码器（8.7 MB）
│   └── test_cases/
│       ├── metadata.json              # 含 checkpoint_step / source_run / 维度信息
│       ├── policy/sample_000..009.npz
│       └── sensor_estimator/sample_000..009.npz
└── params/
    ├── env.yaml                       # 完整传感器外参、FOV、量程与物理配置
    └── agent.yaml                     # PPO/CTS 算法与网络配置
```

## 两套硬件构型与 MID-360 外参对比

所有外参均定义在 **`base_link` 机身坐标系** 下，四元数顺序为 `(w, x, y, z)`（从雷达光心系旋转到机身系）：

| 参数 | 倒装 14°（`inverted14`，主力） | 原装正装 30°（`upright30` 方案 A） |
|---|---|---|
| 对应 URDF | `cdut_dog_mid360_inverted14.urdf` | `cdut_dog_mid360_upright30.urdf` |
| 支架质量 / 整机标称质量 | `0.095 kg` / `13.442 kg` | `0.153 kg` / `13.500 kg` |
| 光心位置 `offset.pos` (m) | `(0.275, 0.0, 0.055)` | `(0.22504, 0.0, 0.11098)` |
| 光心姿态 `offset.rot` (`wxyz`) | `(0.0, 0.99254615, 0.0, -0.12186934)` (`Ry(+14°) @ Rx(180°)`) | `(0.96592583, 0.0, 0.25881905, 0.0)` (`Ry(+30°)`) |
| 水平视场 `horizontal_fov_deg` | `(-60.0, 60.0)`（60 列，2.00°/列） | `(-60.0, 60.0)`（60 列，2.00°/列） |
| 垂直视场 `vertical_fov_deg` | `(-7.0, 52.0)`（25 行，2.36°/行） | `(-7.0, 32.0)`（25 行，1.56°/行，去天空裁剪） |
| 测距归一化上限 `max_distance` | `2.0 m` | `2.5 m` |
| 地面最近盲区（`z_base=0.34/0.37 m`） | **`0.45 / 0.46 m`**（10 cm 桩面 `0.41 m`） | `0.82 / 0.86 m`（10 cm 桩面 `0.69 m`） |
| 有效地面视窗纵深 | `1.55 m`（23/25 行命中地面） | `1.67 m`（17/25 行命中地面） |
| 前腿动态自遮挡 | 0% | 0% |

## ONNX 推理接口（三套模型统一）

- **`sensor_estimator.onnx`**（10 Hz，每 5 个控制步调用一次）：
  - 输入：`prop_hist (1, 450)`（10 帧 × 45 维，最新帧在前）、`depth_stack (1, 2, 25, 60)`（2 帧归一化深度 `[0, 1]`，最新帧在后，7 扫滑窗最小深度聚合，无回波为 `1.0`）、`hidden_in (1, 512)`
  - 输出：`feature (1, 512)`、`hidden_out (1, 512)`、`depth_latent (1, 128)`、`prop_hist_latent (1, 32)`
  - 注：训练期 300 点地形高度重建头仅用于反向传播，**不包含**在部署 ONNX 中。
- **`policy.onnx`**（50 Hz，每 20 ms 调用一次）：
  - 输入：`proprio_hist (1, 450)`、`high_feat (1, 512)`（复用最近一次 10 Hz `feature`）
  - 输出：`actions (1, 12)`（12 个关节位置增量，具体关节顺序、PD 与限幅见 `params/env.yaml` 和 `cdutdog_parkour/assets/cdut_dog.py`）
- **真机延迟匹配**：策略训练覆盖了 `20–60 ms`（1–3 步）端到端深度流水线延迟及 `±8 mm` 标定偏移；实机部署需确保 7 扫累积 + 投影 + 推理延迟落在 `20–60 ms` 区间内，且严格按对应模型的 `vertical_fov_deg`、`max_distance` 与等宽 `floor` 分桶方式生成 `25×60` 深度图。
