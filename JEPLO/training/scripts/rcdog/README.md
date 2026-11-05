# RCDog 操作入口

先按照项目根目录的安装说明准备 Isaac Lab 环境，然后在 `JEPLO/training` 中运行：

```bash
python scripts/rcdog/train.py --task RCDog-Stage1-Flat
python scripts/rcdog/play.py --student --load_run '^stage1_flat$'
python scripts/rcdog/sim2sim.py --model-dir logs/rsl_rl/rcdog_loco/stage1_flat --terrain flat
```

训练和 play 默认第一阶段；play 指定运行后会恢复该运行保存的阶段配置。
四阶段任务、轮数、接续 checkpoint、地形选择和 TensorBoard 使用方法见
[四阶段训练指南](../../rcdog_parkour/rcdog_parkour/tasks/ReadMe.md)。

`runtime_bootstrap.py` 只添加本项目 Python 包路径，不安装软件、不选择外部私有目录。
`sim2sim.py` 转交给 [MuJoCo 部署入口](../../../deployment/rcdog_sim2sim/README.md)，无需启动 Isaac Sim。
