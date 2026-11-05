# description

保存带 ODIN1 雷达的 RCDog URDF、79 个外观 STL、部署 MJCF 和 Robocon2027 地图。机器人资源在包内使用相对路径，ROS 2 通过包索引定位。

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to bring_up
source install/setup.bash
# 纯模型预览，不加载电机控制器
ros2 launch description robocon2027.launch.py
# 只查看地图
ros2 launch description robocon2027.launch.py spawn_robot:=false
```

预览直接调用安装环境中的 `mujoco.viewer`，需要 MuJoCo 3.13.0、图形桌面及 OpenGL。预览从模型零姿态开始，关节没有 PD；启动后会受重力和接触影响。鼠标、空格暂停、Tab 面板等使用原生查看器行为。带控制的起立和行走请用 `bring_up`。

部署模型直接保存在 `mjcf/robots/rcdog.xml`，组合场景在 `mjcf/scenes/robocon2027_with_robot.xml`，地图在 `mjcf/worlds/robocon2027.xml`。构建仅安装这些资源，不再引用已经删除的转换、查看器或测试脚本，也不依赖旧 build/install 缓存。

MJCF 由原带雷达 URDF 转换并验证，保留质量、完整惯量、关节限位和原始颜色。修改 URDF 后必须同步 MJCF 并重新核对，当前不会自动转换。外观使用 group 1，机器人碰撞使用 group 4；默认界面隐藏碰撞体，物理碰撞仍有效。

模型含自由基座、十二个关节侧力矩接口、IMU 及 `odin1` 测量 site。雷达外参沿用 `lidar_link`，相对基座 `(0.1993, 0.0055, 0.1135)` m。IMU 和射线扫描的 ROS 发布由 `sim_controller` 负责。

RL 的运行契约以 `dog_motion/models/v0.3_16500/manifest.yaml` 和对应运行配置为准。
