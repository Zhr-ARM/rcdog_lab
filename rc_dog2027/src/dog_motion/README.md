# dog_motion

上层动作包：四秒起立、感知模型与策略推理、站立到 RL 的平滑交接。全部命令使用 URDF 关节侧的 rad、rad/s、Nm；不直接访问电机 SDK，不处理方向与减速比，不修改 MuJoCo 的 qpos。

## 启动

完整仿真从 `bring_up` 启动：

```bash
cd rc_dog2027
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to bring_up
source install/setup.bash
ros2 launch bring_up sim.launch.py
```

只测试站立：

```bash
ros2 launch bring_up sim.launch.py mode:=stand
```

本包独立入口默认只站立，需要已有仿真后端和公共控制器；加载权重后可显式选择 RL：

```bash
ros2 launch dog_motion motion.launch.py mode:=rl
ros2 launch dog_motion stand.launch.py
```

`model_dir` 可指定成对模型的发布目录，默认 `models/v0.3_16500`；该目录必须包含 `manifest.yaml`、`policy.onnx`、`sensor_estimator.onnx`。ONNX 被 Git 忽略，换机时需另行复制这两个权重文件，并保留与之对应的 manifest。程序先校验 SHA-256、张量接口和训练契约，再加载模型，不运行时选择 latest。`mode:=stand` 不加载模型。示例固定为 v0.3/model_16500.pt，不代表最新模型。权重下载与解压方法见 [models/README.md](models/README.md)。

## 数据和频率

| 方向 | 话题 | 类型/含义 |
|---|---|---|
| 输入 | `/joint_command_controller/states` | `sensor_msgs/JointState`，完整十二关节位置、速度、力矩，名称可重排 |
| 输入 | `/imu/data` | `sensor_msgs/Imu`，`base_link` 下角速度；姿态为机身到世界的 xyzw 四元数 |
| 输入 | `/lidar/range_image` | `sensor_msgs/Image`，`odin1` 下 `25×60 / 32FC1` 欧氏距离，单位米，无回波为正无穷 |
| 输入 | `/cmd_vel` | `geometry_msgs/Twist`，机身 vx/vy/wz；由窗口键盘模块完成速度斜坡 |
| 输出 | `/joint_command_controller/commands` | `dog_control/JointCommandArray`，按 FL/FR/RL/RR 各髋、大腿、小腿顺序 |

单个 `motion_node` 是唯一关节命令发布者：

- 命令发送与目标变化速率限制：200 Hz；关节反馈由下层提供，目前 100 Hz。
- 策略和本体观测更新：50 Hz，20 ms 加入一帧，十帧最新在前，共 450 维。
- 感知估计器：10 Hz，每五次策略调用一次，其余时刻复用特征。
- 原始雷达扫描：后端 15 Hz；输入缓存 10 Hz 更新三槽，取最老两槽，允许同一实际扫描被重复读取。
- ONNX 在独立回调组中执行，计算时不持有共享反馈锁，不阻塞命令发送线程。

轨迹和推理调度使用仿真时间。暂停时不推进轨迹、观测历史、隐藏状态或目标限速；遥控失联超时使用 steady clock。执行落后时不伪造过去的观测帧。

## 起立与策略交接

启动 SDK 的一次软件零位设置由后端负责，本包不调用 reset。收到完整关节反馈且命令控制器订阅就绪后，捕获一次实际起始关节位置：保持 0.5 s，五次 smoothstep 起立 2.5 s，站立承重前馈接入 1 s，总计四个仿真秒。

全程关节侧 P30/D1。起立助力和最终站立前馈沿用 `config/stand.yaml`。`mode:=stand` 完成后保持终点。

`mode:=rl` 在四秒结束且必要传感数据就绪后，初始化策略历史和隐藏状态，以 0.4 s 平滑交接目标位置，并把站立额外前馈退到零。进入 RL 后只有模型输出的关节目标，额外前馈为零。切换不重新归零。

起立期间的非零遥控输入不会直接带入 RL：切入后先见零输入，再接受新按键；无输入源也正常按零速度进入 RL；之后首次注入非零速度前需先发送零速度。

## 观测与动作契约

每帧 45 维依次为：角速度 3×0.25、重力投影 3、vx/vy 2×2、wz×0.25、关节位置减默认位置 12、关节速度 12×0.05、上一原始 action 12×0.1。ROS 按腿排列的反馈通过明确映射转换成策略按关节类型排列的顺序，输出再转回。

目标位置为 `q_default + action_scale * action`，缩放由对应 manifest 决定：此示例 v0.3 的髋关节为 0.125，大腿和小腿为 0.25。先限制绝对位置范围，再按 URDF 上下限中点缩小至 90% 的区间。髋/大腿目标变化速率 12 rad/s，小腿 6 rad/s；按每次实际仿真 dt 执行。限速器支持以实际反馈位置投影初始化。站立到 RL 属于连续命令源交接，使用最后已发送目标初始化输出限速器，避免跟踪误差引起命令跳变；观测仍使用实际反馈。

距离图按最小量程 0.2 m、最大归一化距离 2 m 处理；无回波和超过范围编码为 1。三槽历史初始化为 1，隐藏状态/特征/本体历史/上一动作初始化为 0。图像输入支持行尾 padding 和字节序转换。

## 必要检查与异常处理

启动检查配置长度和时序、关节名称/顺序、模型文件/hash、张量名称/类型/形状以及训练观测契约。运行中检查消息结构、坐标系、反馈时间和 ORT 执行异常；数值有限性与 P/D 正负不作为拒收条件。

首次传感数据不足时保持站立等待。RL 中必要数据持续超时、仿真时间回退或推理失败，会冻结最后**已发送**的位置目标并取消尚未执行的旧目标变化，保持当时 P/D/前馈并报错，不自动起立或重新归零。该保持行为不能保证机器人在异常后继续站稳。遥控超时将期望速度归零并重新锁定运动输入，恢复后先发送零速度再接受非零速度，策略继续运行。

## ONNX Runtime 依赖

C++ 推理使用 ONNX Runtime CPU。可指定已安装的独立 SDK：

```bash
colcon build --symlink-install --packages-up-to bring_up \
  --cmake-args -DONNXRUNTIME_ROOT=/absolute/path/to/onnxruntime-sdk
```

SDK 目录应包含 `include/onnxruntime_cxx_api.h` 和 `lib/libonnxruntime.so`。未指定时使用 Python `onnxruntime==1.23.2` wheel 的动态库，首次构建下载同版本五个官方头文件并校验固定 SHA-256，缓存位于 build，不依赖任何训练工程路径。离线首次构建应指定完整 SDK。

## 源码职责

- `motion_node.cpp`：ROS 输入输出、状态机、仿真时间调度、故障冻结。
- `stand_controller.*`：无 ROS publisher 的四秒站立轨迹。
- `policy_runtime.*`：manifest/hash/模型契约、ORT 会话、隐藏状态和特征。
- `observation_builder.*`：坐标投影、关节映射、450 维历史。
- `depth_preprocessor.*`：量程归一化与三槽延迟缓存。
- `rl_controller.*`：推理调用顺序、上一原始动作、目标位置映射和限速器。
- `motion_types.hpp`：共享数据结构、常量、唯一关节排列映射。
