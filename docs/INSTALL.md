# 安装指南

依赖安装在仓库之外。本仓库不包含 Isaac Sim 安装目录、完整 Isaac Lab 副本、Conda 环境或训练日志。

## 1. Sim2Sim 交互仿真环境（无需 GPU / Isaac Sim）

可直接运行 `JEPLO/deployment/cdutdog_sim2sim/main.py` 体验随库附带的 3 套 ONNX 模型（含 ROBOCON 2027 全场地图与 6 项障碍）：

```bash
conda create -n cdutdog_sim2sim python=3.11 -y
conda activate cdutdog_sim2sim
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install mujoco onnxruntime==1.23.2 viser==1.1.1 trimesh embreex pyyaml pillow numpy

cd JEPLO/deployment/cdutdog_sim2sim
python -Bu main.py --port 18088
```

浏览器打开 [http://127.0.0.1:18088](http://127.0.0.1:18088) 即可控制机器狗并切换倒装 14° / 正装 30° 模型。

## 2. GPU 训练环境（Isaac Sim + Isaac Lab）

参考测试环境：NVIDIA L40（46 GB 显存，单轮训练占用约 28–31 GB 显存）、Python 3.11、Isaac Sim 5.1.0.0、Isaac Lab 2.3.0（提交 `3c6e67bb5c7ada942a6d1884ab69338f57596f77`）、PyTorch 2.7.0+cu128。

```bash
export RCDOG_ROOT="$PWD"
export RCDOG_DEPS="$HOME/rcdog_deps"

conda create -n cdutdog_parkour python=3.11 -y
conda activate cdutdog_parkour
python -m pip install --upgrade pip
python -m pip install 'isaacsim[all,extscache]==5.1.0.0' \
  --extra-index-url https://pypi.nvidia.com

mkdir -p "$RCDOG_DEPS"
git clone https://github.com/isaac-sim/IsaacLab.git "$RCDOG_DEPS/IsaacLab"
git -C "$RCDOG_DEPS/IsaacLab" checkout 3c6e67bb5c7ada942a6d1884ab69338f57596f77
"$RCDOG_DEPS/IsaacLab/isaaclab.sh" --install

python -m pip install torch==2.7.0 torchvision==0.22.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==1.26.0 onnx==1.20.1 tensordict==0.11.0 wandb==0.25.1 trimesh pyyaml
python -m pip install \
  -e "$RCDOG_ROOT/JEPLO/training/go2_parkour" \
  -e "$RCDOG_ROOT/JEPLO/training/rsl_rl" \
  -e "$RCDOG_ROOT/JEPLO/training/lejepa"
```

训练入口直接通过 `JEPLO/training/scripts/train.py --task cdutdog` 启动（自动将 `JEPLO/training` 加入模块路径加载 `cdutdog_parkour`）。

## 3. ROS 2 仿真工作区（`rc_dog2027`）

`rc_dog2027/` 沿用 `v0.1.0` 的 ROS 2 Humble 构建方式：

```bash
sudo apt update
sudo apt install -y \
  build-essential cmake pkg-config git \
  python3-pip python3-colcon-common-extensions python3-rosdep \
  ros-humble-ros2-control ros-humble-ros2-controllers \
  ros-humble-xacro ros-humble-robot-state-publisher \
  libglfw3-dev libx11-dev libxrandr-dev libxinerama-dev \
  libxcursor-dev libxi-dev libgl1-mesa-dev libeigen3-dev libyaml-cpp-dev

source /opt/ros/humble/setup.bash
python3 -m pip install mujoco==3.13.0 onnxruntime==1.23.2 glfw==2.10.0 pyyaml

cd "$RCDOG_ROOT/rc_dog2027"
rosdep update
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --packages-up-to bring_up
source install/setup.bash
ros2 launch bring_up sim.launch.py
```

注：`rc_dog2027/` 目前仍为 `v0.1.0` 的 ODIN1 传感器配置，接入 `v0.2.0` 的 MID-360 随库模型时需先同步对齐雷达外参、FOV 与 10 Hz 双帧协议。
