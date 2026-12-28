# 源码来源与发布整理

本发布汇总了 `v0.2.0` 的 CDUTDog MID-360 训练与 Sim2Sim 成果，以及 `v0.1.0` 保留的 ROS 2 开发工作区，不携带旧 Git 数据库、训练日志、`.pt` 断点或服务器私有路径。

| 组件 | 来源与基线 |
|---|---|
| JEPLO 基座与 `lidar_depth_pub` | 上游 https://github.com/ASIG-X/JEPLO（提交 `460e227`），在此基础上集成 `cdutdog_parkour`、`rsl_rl` CTS/JEPA 修复与 `cdutdog_sim2sim` |
| ROS 2 控制工作区 (`rc_dog2027`) | 沿用 `v0.1.0` 工作区实现（基线 `6e12080`） |
| Isaac Lab 外部运行时 | https://github.com/isaac-sim/IsaacLab（`3c6e67bb`） |
| RSL-RL 上游 | https://github.com/leggedrobotics/rsl_rl |
| LeJEPA 统计损失 | 保留原仓库 `JEPLO/training/lejepa/`（CC-BY-NC-4.0 许可） |

## 为公开运行所做的整理

- **精简无关资产**：移除上游 Go2/B2/G1/H1 机器人模型、`unitree_mujoco`、`go2_deploy` 以及除 `mid360.npy` 外的其他雷达扫描文件，仅保留 `cdutdog_parkour` 与 `cdutdog_sim2sim` 实际依赖的 `go2_parkour` 公共模块。
- **双构型共存**：显式保存 `cdut_dog_mid360_inverted14.urdf`（默认主力）与 `cdut_dog_mid360_upright30.urdf`（原装对称 30° 支架，已还原 651 KB 原始 `mid360_head_struct.STL`），并在 `mid360_cfg.py` 中提供 `Mid360Cfg` / `Mid360Upright30Cfg` 两套配置。
- **开箱即跑 Sim2Sim**：将 3 套校验通过的 ONNX 学生模型与参考测试样本收敛到 `JEPLO/models/`，并清理了 `params/{agent,env}.yaml` 中的服务器私有路径；`cdutdog_sim2sim` 默认读取 `JEPLO/models/` 并自动匹配物理支架与雷达外参。
