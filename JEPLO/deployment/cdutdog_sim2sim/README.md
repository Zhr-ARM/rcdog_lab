# CDUT Dog Sim2Sim（MuJoCo + Viser）

单 CPU 进程运行 MuJoCo、ONNX Runtime 和 Viser，内置 **ROBOCON 2027 障碍赛 14 m × 6 m 全场地图** 与 6 项独立单项障碍测试场地。程序自动读取所选模型的 `params/env.yaml`，同步切换对应的 **倒装 14° / 原装正装 30° 物理支架、3D 外观及雷达视场与量程**。

## 快速启动（开箱即跑随库预置模型）

依赖：Python 3.11、CPU 版 PyTorch、MuJoCo、ONNX Runtime、Viser 1.1.1、trimesh、embreex、PyYAML、Pillow。

```bash
cd JEPLO/deployment/cdutdog_sim2sim
python -Bu main.py --port 18088
```

浏览器访问 [http://127.0.0.1:18088](http://127.0.0.1:18088)（远端服务器运行时可用 `ssh -N -L 127.0.0.1:18088:127.0.0.1:18088 <host>` 转发端口）。

- 默认读取 `JEPLO/models/` 下的 3 套已校验 ONNX 模型：
  - `inverted14_optb_v4_iter16500`（倒装 14° 主力综合最优）
  - `inverted14_optb_v4_iter18000`（倒装 14° 手操/低速梅花桩最强）
  - `upright30_orig30_iter22000`（原装正装 30° 方案 A 最佳档）
- 如需对接训练中的实时导出目录，可通过 `--logs` 指定：

```bash
python -Bu main.py --port 18088 --logs ../../training/logs/rsl_rl/cdutdog_parkour
```

## 遥控与自动演示

- `W / S` 前进后退、`A / D` 横移、`Q / E` 转向，可组合按键；左下角实时高亮按键状态。
- 默认平移上限 `0.75 m/s`（越障推荐 `0.70–0.85 m/s`）、转向上限 `0.60 rad/s`，可在滑块中实时调整。
- 场地选择 **ROBOCON 障碍赛全场** 时，可勾选「自动跑全场 (不走限高框架)」由内置离散键盘飞手演示自动通关；按下任意 `WASD/QE` 键随时人工接管。
- 单项障碍支持 L0–L9 难度（L8 为比赛标称尺寸，L9 为随机扰动尺寸），保留严格落脚禁区、必踩点、路线偏离与离场稳定判定。

## 感知仿真与模型校验

- 切换模型并点击「刷新并加载最新模型」时，先用 10×2 组参考样本逐项校验 `sensor_estimator.onnx` 与 `policy.onnx`，校验通过后才切换，并自动清空 GRU 与观测缓存。
- 若新旧模型安装方式不同（倒装 14° ↔ 正装 30°），自动重建 MuJoCo 头部支架物理碰撞体、更新浏览器 3D 支架模型并切换 `LivoxScanGenerator` 视场与测距上限。
- 默认仿真步长 5 ms、控制与扫描 50 Hz、7 扫滑窗聚合、10 Hz 推送双帧 `25 × 60` 深度图，并模拟 20–60 ms 步级延迟、5 mm 测距噪声与前腿动态自遮挡。
- 侧栏「随机遮挡」叠加随机几何孔洞与 `0–20%` Perlin 丢点；「随机安装偏移」每回合采样 `±8 mm` 标定偏移。
