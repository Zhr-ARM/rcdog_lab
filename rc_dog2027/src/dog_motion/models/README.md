# Example ONNX model

源码保留 `v0.3_16500/manifest.yaml`，示例对应 `v0.3/model_16500.pt` 的学生策略与感知估计器，不代表最新模型。两个 ONNX 文件独立发布，不进入 Git。

从 [模型下载说明](../../../../docs/MODELS.md) 获取 `rcdog-v0.3_16500-ros2.tar.gz`。在仓库根目录执行：

```bash
tar -xzf /path/to/rcdog-v0.3_16500-ros2.tar.gz
```

解压后应为：

```text
models/
├── README.md
└── v0.3_16500/
    ├── manifest.yaml
    ├── policy.onnx
    └── sensor_estimator.onnx
```

如果在构建后才解压权重，需要在 `rc_dog2027` 工作区重新执行以下命令，让新文件进入安装目录（`--symlink-install` 也需要这一步）：

```bash
colcon build --symlink-install --packages-select dog_motion
source install/setup.bash
```

也可以通过 `model_dir:=/path/to/v0.3_16500` 显式指定完整模型目录。

程序沿用 manifest 中的 SHA-256、张量接口、关节顺序和控制契约检查。不要混用不同 checkpoint 的两个模型或单独修改 manifest 以跳过匹配。

默认 `mode:=stand` 不加载 ONNX。选择 `mode:=rl` 后若权重缺失，程序提示下载并退出。
