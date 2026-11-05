# RCDog ROS 2 / MuJoCo

ROS 2 Humble 工作区，包含五个包：`description`（模型和赛场）、`sim_controller`（MuJoCo 后端）、`dog_control`（关节控制器）、`dog_motion`（站立与策略推理）、`bring_up`（组合入口）。

以下从仓库根目录执行。首次构建需要网络下载固定版本的 MuJoCo Simulate 源码和 ONNX Runtime 头文件；本机需安装 ROS 2 Humble、ros2_control、ros2_controllers、GLFW/X11、MuJoCo 3.13.0 和 ONNX Runtime 1.23.2。依赖细节见各包 README。

```bash
cd rc_dog2027
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to bring_up
source install/setup.bash
# 默认不加载权重，四秒起立后保持站立。
ros2 launch bring_up sim.launch.py
# 无窗口起立，达到 8 个仿真秒后自动退出。
ros2 launch bring_up sim.launch.py headless:=true duration:=8
```

下载并解压 [模型包](src/dog_motion/models/README.md) 后：

```bash
ros2 launch bring_up sim.launch.py mode:=rl
# 无窗口、零速度策略短仿真。
ros2 launch bring_up sim.launch.py mode:=rl headless:=true duration:=12
```

示例固定使用 `v0.3_16500`，不表示最新或完整赛场通关策略。W/S 前后、A/D 横移、Q/E 转向；键盘、传感器和参数见 [bring_up](src/bring_up/README.md)。

URDF、MJCF、STL 和必要配置随源码提供。ONNX 权重、colcon 构建目录和运行日志不纳入 Git。这里的运行入口面向仿真，没有连接实机硬件。
