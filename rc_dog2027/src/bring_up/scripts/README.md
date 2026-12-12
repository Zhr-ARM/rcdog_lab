# cdutdog 实机启动记录

记录器只接收本机已有的 ROS 消息和四条腿的 CAN 流量。它不会启动控制程序、读取 IMU 串口、查询电机、清故障或使能。实机控制器与记录器在两个终端独立运行，停止记录无法让机器人停下。

## 录制

在 cdutdog 的单独终端运行以下命令。请与控制终端使用相同的 ROS_DOMAIN_ID，默认值为 0。

```bash
cd ~/rcdog_lab/rc_dog2027
./src/bring_up/scripts/record.py
```

等到“记录器已就绪”再开始要记录的会话。控制程序完全退出后，在记录终端按一次 Ctrl+C。程序会显示各话题条数和保存目录。可用 `--seconds 120` 限定就绪后的录制秒数，默认持续录制到手动停止或磁盘可用空间低于 2 GiB。每次会话单独保存，不覆盖旧数据。脚本使用实机已有的 Python 3、can-utils、iproute2、ROS 2 Humble 和 rosbag2，无需 colcon build。

每次的目录是 `log/recordings/台北时间戳/`。保留整个目录即可。请勿在连接机器人的 ROS 域回放录包，其中包含真实的速度、姿态切换和急停话题。

| 文件 | 数据 |
|---|---|
| `session.json` | 开始、就绪、停止时间，ROS 域和各话题条数，退出状态 |
| `can.log` | candump 原始记录，含本机可见的指令回显、电机反馈和错误帧 |
| `can-before.txt`、`can-after.txt` | 接口错误、丢包和总收发计数快照 |
| `bag/` | 7 个 ROS 话题，SQLite 按 60 秒分段 |
| `launch/` | 本次有更新的 ROS 启动、控制器、手柄日志，在记录结束时收集 |
| `defaults/` | 已安装的默认配置和模型路径。实际运行可能带有命令行覆盖，以启动记录为准 |
| `can.err`、`rosbag.err` | 记录进程输出，含队列和订阅提示 |

## 离线导出

如需 CSV，在会话结束后，将下方路径换成记录器打印的目录。导出只读原始数据，重复执行会更新该次记录的 csv 子目录。

```bash
source /opt/ros/humble/setup.bash
python3 src/bring_up/scripts/export_run.py log/recordings/本次目录名
```

先看 `coverage.csv` 的 12 个关节两端帧数、最大间隔和 `can_events.csv` 的异常或未解析记录。全程最大间隔可能包含上下电和退出动作。用 `events.csv` 的 RL active、lie 与控制器时间戳划定分析区间，对照 `joy.csv`、`cmd_vel.csv`、`imu.csv`、`command.csv`、`feedback.csv` 和 `joint_states.csv`。

- `time_ns` 为主机 Unix 纳秒，CAN 日志精度为微秒，ROS 使用记录器收包时间。`t_s` 相对本次记录开始。传感器有额外的 header_ns，ROS 日志另有 source_ns，均保留原值。跨来源不能假设硬件同步。
- 按录制时保存的实机 Xacro 映射将电机数据换算到关节侧，腿序 fl / fr / rl / rr。小腿外减速比 2，零位偏置 0。更改接线、传动或方向配置后需复核解码映射。
- 指令含目标角、目标角速度、Kp、Kd 与前馈力矩。反馈含角度、角速度、反馈力矩与原始末字节。角度用 rad，速度用 rad/s，力矩用 N·m。指令回显仅表明主机可见该帧，协议没有逐帧配对序号。缺帧时要同时检查记录器丢包。详见 [SocketCAN 本机回显](https://docs.kernel.org/networking/can.html#local-loopback-of-sent-frames)。
- `/cmd_vel` 在手柄模式下记录运动控制器由摇杆换算出的物理速度请求，在外部输入模式下记录原始 Twist。两种模式都保留 m/s、rad/s，记录值尚未经过 RL 联合限速和加减速处理。ROS 广播器可能重复同一 IMU 样本。记录不覆盖策略内部观测、单帧电流、母线电压和足端接触。不能仅凭回显或反馈缺口判定电机故障。

## 实体腿位与录包版本

以 MID360 所在端为前方，按机器人自身区分左右。系统接口名沿用适配器标签，不能通过标签猜实体腿位。实机的收发与方向配置位于 `description/urdf/robot.urdf.xacro` 的 real 分支。每腿本地 ID 0、1、2 对应髋、大腿、小腿，外减速比分别为 1、1、2。

| 实体／策略 | 适配器 | 接口 | 髋、大腿、小腿方向 |
|---|---|---|---|
| 左前 FL | 3 | can_rh | −1, −1, +1 |
| 右前 FR | 2 | can_lh | −1, +1, −1 |
| 左后 RL | 1 | can_rf | +1, −1, +1 |
| 右后 RR | 0 | can_lf | +1, +1, −1 |

`export_run.py` 使用该次录包中 `defaults/robot.urdf.xacro` 的 CAN 映射。修正前的录包没有 can_interface 属性，按当时的软件标签和符号解析，以便与当时的 /joint_states 对齐。旧包中的软件左前、右前、左后、右后依次对应实体右后、左后、右前、左前。重建实体关节角还需要反转旧髋角符号。保留原始配置快照。不要在修正后的软件映射上再对调线束或重复重排策略动作。
