# 发布范围与提交说明（v0.2.0）

框架版本已从 `v0.1.0` 升级至 **`v0.2.0`**（原 ODIN1 版本完整历史保留在标签 `v0.1.0`）。

## v0.2.0 核心变更

1. **替换 `JEPLO/training/` 为 MID-360 `cdutdog_parkour` 体系**：
   - 新增完整的两阶段平地→六障碍自动接力训练、严格逐足禁区/必踩/离场稳定判定、梅花桩居中与独木桥边距奖励；
   - 修复 JEPA 采样 `.detach()` 时间错位 Bug，加入训练期 300 点地形高度重建头、全环境学生蒸馏、`SmallViT (2, 4)` patch、7 扫滑窗与 `20–60 ms` 步级延迟、摩擦随机化上限修复、`torch.compile` + BF16 加速；
   - 保留 `JEPLO/LICENSE` 与 `JEPLO/training/lejepa/`（CC-BY-NC-4.0），同时提供倒装 14° 与原装正装 30° 两套 URDF/外参配置。
2. **替换 `JEPLO/deployment/` 为 `cdutdog_sim2sim` + `lidar_depth_pub`**：
   - 新增基于 MuJoCo + Viser 的单进程交互仿真、ROBOCON 2027 全场 14 m × 6 m 障碍赛地图与离散键盘自动飞手；
   - 支持按模型 `params/env.yaml` 自动同步倒装 14° / 正装 30° 的物理支架碰撞体、3D 模型外观及雷达视场与量程。
3. **随库提供 3 套已校验 ONNX 学生模型（`JEPLO/models/`）**：
   - `inverted14_optb_v4_iter16500`、`inverted14_optb_v4_iter18000`、`upright30_orig30_iter22000`（合计约 42 MB，通过 `.gitignore` 白名单纳入 Git，克隆即可开箱运行 Sim2Sim）。
4. **保持既有模块与分支完好**：
   - `rc_dog2027/`（ROS 2 工作区）与 `dreamwaq/himloco` 分支未改动。

## 主仓库排除

旧 `.git`、Isaac Sim/Isaac Lab 完整副本、Conda/venv、编译目录、`training/logs/`、`.pt` 训练断点、W&B 记录、录制视频（`.mp4`）、Go2/Unitree 冗余资产、未使用雷达扫描文件（`HAP`/`avia`/`horizon`/`mid40`/`mid70`/`tele.npy`）及服务器私有路径。

## 许可声明

- 目标仓库：https://github.com/Zhr-ARM/rcdog_lab
- 版本标签：`v0.2.0`
- 自有代码及 `rc_dog2027` 模块采用 **GPL-3.0**；第三方组件保留各自原许可（特别是 `JEPLO/training/lejepa/LICENSE` 为 **CC-BY-NC-4.0**），详见 [第三方说明](../THIRD_PARTY_NOTICES.md)。
