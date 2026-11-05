# 第三方组件与出处

本项目自有代码采用[GPL-3.0](LICENSE)，包括 `rc_dog2027` 中的自有ROS2模块。第三方目录保留原LICENSE、作者和源文件头，根目录许可证不替代其授权。

| 组件 | 用途 | 随附声明 |
|---|---|---|
| JEPLO | LiDAR感知运动、CTS／JEPA训练基座 | `JEPLO/LICENSE`，GPLv3；保留源文件头 |
| Isaac Lab | 环境、传感器、事件与配置接口 | BSD-3-Clause源文件头；`LICENSES/IsaacLab-BSD-3-Clause.txt` |
| RSL-RL | PPO及本项目定制CTS执行 | `JEPLO/training/rsl_rl/LICENSE` |
| LeJEPA | 训练统计损失 | `JEPLO/training/lejepa/LICENSE`，CC-BY-NC-4.0 |
| MuJoCo / ONNX Runtime / GLFW | 外部安装的仿真与推理依赖 | 依其安装包许可；不随本仓库复制二进制 |

LeJEPA的许可证正文含非商业条款。原打包元数据的MIT标记与正文不一致，本发布仅更正元数据，保留原LICENSE与作者。需要超出其授权范围的使用时，应向对应权利人确认。

Isaac Sim与Isaac Lab完整安装不包含在本仓库，按其各自安装和许可要求获取。

## JEPLO引用

```bibtex
@article{yuan2026jeplo,
  title={JEPLO: Joint-Embedding Predictive Learning for LiDAR-Based Legged Locomotion},
  author={Yuan, Qihao and Qiu, Yixuan and Cao, Ming and Li, Kailai},
  journal={arXiv preprint arXiv:2609.15770},
  year={2026}
}
```

本发布增加RCDog四阶段任务、Robocon地形课程、模型接续与复现入口，以及RCDog仿真／ROS2控制链适配。保留论文基座与工程扩展的区别，地形能力以实际评测为准。
