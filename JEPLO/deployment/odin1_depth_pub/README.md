# ODIN1 点云深度适配器

本适配器复用训练端 `odin_preprocess.py` 的投影规则。离线模式只需要 Python 与 NumPy，不导入 Isaac Sim、ROS2 或 ZMQ；可选 ROS2 输入与回环 ZMQ 输出按需导入依赖。它处理感知输入，不控制机器人。

输入点云必须已经位于 LiDAR 坐标系：米制，+X 前、+Y 左、+Z 上。适配器不执行坐标变换。默认输出为 25×60，水平角 `[-60°,60°)`、竖直角 `[-45°,45°)`，每格使用最近有效返回的欧氏距离；最小量程0.2米，网络归一化量程2米。缺测和超出2米范围都编码为1。

## 离线转换

从项目根目录执行，`data/frame.npz` 为用户提供的点云文件，数组名为 `data`、形状为 `[N,3]`。可选的 `timestamp[N]` 为整数纳秒；不要求 intensity 或 confidence。

```bash
python3 JEPLO/deployment/odin1_depth_pub/adapter.py \
  --input-npz data/frame.npz \
  --output-dir outputs/odin_depth \
  --diagnostics-jsonl outputs/odin_depth/diagnostics.jsonl
```

也可传入含NPZ的目录，并使用 `--max-frames 10`。仓库不包含采集数据。输出包含 `range_m`、`has_return`、`within_range`、`counts`、`normalized` 和 `metadata_json`，保留缺测与远距的分析信息。

## 可选回环发布

显式加入 `--publish` 才需要安装 `pyzmq`。输出仅绑定 `127.0.0.1`，默认端口5560：

```bash
python3 JEPLO/deployment/odin1_depth_pub/adapter.py \
  --input-npz data/frames --max-frames 10 --publish \
  --source-hz 10 --publish-hz 10 --max-age-ms 250 \
  --diagnostics-jsonl outputs/odin_publish.jsonl
```

协议为一个ZMQ消息：小端 `uint32 width=60`、`uint32 height=25`，随后是行优先 `float32[25,60]`，总计6008字节。源暂时没有新帧时保留最新图像；超过配置的接收后时限则发送全1缺测图，并记录 `stale=true`。接收年龄使用本机单调时钟，不等同设备到策略的端到端延迟。

## 可选 ROS2 输入

使用已安装 ROS2、`sensor_msgs`、`sensor_msgs_py`、NumPy的Python环境。先确认实际话题、PointCloud2字段和 `header.frame_id`，再替换示例值：

```bash
python3 JEPLO/deployment/odin1_depth_pub/adapter.py --ros2 \
  --topic /lidar/points --expected-frame-id lidar \
  --publish --publish-hz 10 \
  --diagnostics-jsonl outputs/odin_ros.jsonl
```

读取字段 `x/y/z`，不依赖排列顺序。指定frame后不匹配的输入会被拒绝；它不会自动转换世界坐标、相机坐标或累计地图点云。ZMQ消息布局相同只表示接收端能够解析，策略仍需与ODIN观测契约匹配。

本入口是可选感知适配工具；ROS2仿真部署的启动和话题连接请查看 [`rc_dog2027`](../../../rc_dog2027/ReadMe.md)。
