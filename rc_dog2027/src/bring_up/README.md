# bring_up

总入口只组合各功能包的 launch。`sim_controller` 管世界、键盘和传感器，`dog_control` 管关节接口，`dog_motion` 管站立与推理。

```bash
cd rc_dog2027
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to bring_up
source install/setup.bash
# 默认：四个仿真秒起立，之后保持站立
ros2 launch bring_up sim.launch.py
# 起立后切入 RL：点击 MuJoCo 窗口，用 WASDQE 驾驶
ros2 launch bring_up sim.launch.py mode:=rl
# 无图形界面的零速度 RL 验证，20 个仿真秒后退出
ros2 launch bring_up sim.launch.py mode:=rl headless:=true duration:=20
```

| 参数 | 默认值 | 功能 |
|---|---|---|
| mode | stand | stand 只站立；rl 起立后推理；none 只启动后端和控制器 |
| keyboard | true | RL 模式启用窗口内 WASDQE；headless 自动关闭 |
| model_dir | dog_motion 包内 models/v0.3_16500 | 双 ONNX 及 manifest 所在目录 |
| headless | false | 关闭原生窗口 |
| paused | false | 启动时暂停仿真 |
| fixed_base | false | 仅关节台架调试；正常行走保持 false |
| duration | 0 | 正数表示达到相应仿真秒数后退出 |
| scene | description 内组合场景 | 可指定其他 MuJoCo XML |
| initial_keyframe | zero | 起始模型姿态 |
| initial_base_height | 0.0472294933 | 零姿态趴伏出生高度；负数使用模型原高度 |
| wait_for_command | 按运动模式决定 | 等控制器写入非零 PD 后开始物理时间 |

旧 `stand:=false` 保留为默认 stand 模式的兼容调试开关，推荐使用 `mode:=none`。各功能包依然可以单独启动自己的 launch；RL 总入口不同时启动独立站立节点。

W/S 前后，A/D 横移，Q/E 转向；Ctrl+上下调整档位，F8 切换遥控/原生按键，F9 显示/隐藏当前雷达点云，F11 切换跟随/自由视角，Space 暂停。键盘模式默认跟随机器人，鼠标旋转缩放保留。按住持续控制、松开斜坡减速；失焦、编辑 UI 或暂停后需重新按键。进入 RL 前请松开移动键，RL 就绪后重新按下。当前不包含手柄驱动。

点云默认显示，关闭驾驶键盘或只站立时仍可通过 F9 切换；显示开关不影响扫描或策略输入。

每次启动设置一次 SDK 软件零位；起立、遥控切换和 RL 交接不重新归零。关闭窗口或后端退出会结束整套会话。ONNX 权重独立下载，解压方法见 [模型说明](../dog_motion/models/README.md)。默认 stand 不加载权重；RL 示例使用固定 v0.3_16500。
