# ONNX 策略模型目录

当前默认模型位于 `models/obsdelay_kp35_5500/`（原 `models/rcdog_4000/` 保留备份）：

```text
models/
├── README.md
├── obsdelay_kp35_5500/
│   ├── model_5500.onnx
│   └── model_5500.onnx.control.json
└── rcdog_4000/
    ├── model_4000.onnx
    └── model_4000.onnx.control.json
```

`PolicyRuntime` 启动时会定位 `model_dir` 下唯一的 `*.onnx.control.json` 及同名 `.onnx` 文件，自动校验：
- ONNX 文件的 SHA-256（与 `policy_sha256` 比对）
- 张量名称与维度（输入 `observation_history [1, 270] float32`，输出 `action [1, 12] float32`）
- 6 帧 × 45 维 `newest_first` 观测布局、缩放与裁剪
- 12 关节按腿顺序（FL/FR/RL/RR × hip/thigh/calf）、默认关节角、PD 增益、动作缩放与目标限位/限速

替换新模型时，将成对的 `*.onnx` 与 `*.onnx.control.json` 放入目录并重新执行：

```bash
colcon build --symlink-install --packages-select dog_motion
source install/setup.bash
```

也可通过启动参数 `model_dir:=/path/to/model_dir` 显式指定模型目录。
