# Universal ONNX + JSON Sim2Sim (MuJoCo + Viser)

通用四足推理器与远程 Viser 3D Sim2Sim 框架：同一套 `runtime/policy_runner.py` + `sim2sim_viser.py` 通过 `policy.onnx + policy_config.json` 驱动任意算法（DreamWaQ、HIMLoco、PPO、CTS 等）。

## 1. 导出 DreamWaQ 模型（在 `dog_train` 环境，纯 CPU，不占训练显存）
```bash
conda activate dog_train
cd /root/gpufree-data/dreamwaq/legged_gym/legged_gym/sim2sim

# 自动导出指定训练目录最新的 checkpoint
python exporters/export_dreamwaq.py \
  --log_dir /root/gpufree-data/dreamwaq/legged_gym/logs/cdut_dog/<run_dir>

# 或指定某个 checkpoint
python exporters/export_dreamwaq.py \
  --checkpoint /root/gpufree-data/dreamwaq/legged_gym/logs/cdut_dog/<run_dir>/model_5000.pt
```

## 2. 启动 Viser 远程 Sim2Sim（在 `sim2sim` 环境，纯 ONNX Runtime + MuJoCo）
```bash
conda activate sim2sim
cd /root/gpufree-data/dreamwaq/legged_gym/legged_gym/sim2sim
python sim2sim_viser.py --port 8080
```
在本机用 VS Code Remote-SSH 转发 `8080` 端口（或终端执行 `ssh -N -L 8080:127.0.0.1:8080 l40`），浏览器打开 `http://127.0.0.1:8080`。
右侧面板支持实时切换 **6 种地形**（`flat` / `stairs_up_down` / `slopes` / `discrete_obstacles` / `mixed_parkour` / `robocon2027`）和 **已导出的任意策略模型**。

## 3. 接入 HIMLoco 或其他算法
将新算法（含其 Encoder/Normalizer + Actor）导出为单个 `policy.onnx`（输入 `[1, history_len * obs_dim]`，输出 `[1, 12]`），在 `exported_models/<model_name>/` 下配一份同格式 `policy_config.json`（按实际修改 `observation.terms` 顺序、`scale`、`history_len`、`history_order: "newest_first"` 与 `joints` 列表），点击 Viser 里的「刷新导出模型列表」即可直接推理。
