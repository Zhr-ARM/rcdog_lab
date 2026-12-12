# 实机策略

实机总入口和独立运动入口从 `dog_motion/config/default_model.txt` 读取相对于本目录的模型配置路径。当前默认使用 `dreamwaq/Dec11_16-24-54_iter9200/policy_config.json` 和同目录 `policy.onnx`。旧模型可用显式 `model_dir` 选择。ROS 仿真总入口仍有自己独立的默认值。

9200 是 50 Hz 的五帧 DreamWaQ，输入 5 × 45，按从旧到新排列，以首帧填充历史。观察量缩放、关节顺序、动作缩放、默认姿态和 PD 增益均使用配套 JSON。权重由 Git 忽略，在安装包中需单独保留。实机总入口会在默认 RL 配置启动硬件前核对权重 SHA-256，缺失时停止，不自动切换其他模型。

模型的 `torque_limits` 和 `dof_vel_limits` 是训练及仿真参数。当前实机运动控制器限制关节目标位置和目标变化率，不会据此自动配置驱动器的限流或限速。
