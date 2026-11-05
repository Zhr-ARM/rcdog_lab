# 安装

依赖安装在仓库之外。本仓库不包含 Isaac Sim 安装目录、完整 Isaac Lab 副本、Conda 环境或预编译二进制。

## 已使用的环境

| 用途 | 环境 |
|---|---|
| GPU训练 | Python 3.11、Isaac Sim 5.1.0.0、Isaac Lab源码版本2.3.0、PyTorch 2.7.0+cu128 |
| 训练配套 | torchvision 0.22.0+cu128、NumPy 1.26.0、ONNX 1.20.1、TensorDict 0.11.0、W&B 0.25.1 |
| 独立原生MuJoCo | 构建入口固定 MuJoCo 3.3.7、ONNX Runtime 1.23.2、GLFW 2.10.0 |
| ROS 2仿真 | ROS 2 Humble；本次短运行使用 MuJoCo 3.13.0、ONNX Runtime 1.23.2 |

训练环境中的 Isaac Lab源码提交为 `3c6e67bb5c7ada942a6d1884ab69338f57596f77`。其Python分发包版本为 `isaaclab 0.47.2 / isaaclab_tasks 0.11.6 / isaaclab_rl 0.4.4`，与源码仓库的2.3.0版本号不同。

GPU启动检查使用现有24GB显存训练环境；没有完成所有系统上的全新环境安装验证。原生MuJoCo已用独立新建venv从依赖安装开始构建运行。

## 训练环境

先安装 NVIDIA 驱动、Conda 和 Git，在仓库根目录执行：

```bash
export RCDOG_ROOT="$PWD"
export RCDOG_DEPS="$HOME/rcdog_deps"

conda create -n rcdog python=3.11 -y
conda activate rcdog
python -m pip install --upgrade pip
python -m pip install 'isaacsim[all,extscache]==5.1.0.0' \
  --extra-index-url https://pypi.nvidia.com

mkdir -p "$RCDOG_DEPS"
git clone https://github.com/isaac-sim/IsaacLab.git "$RCDOG_DEPS/IsaacLab"
git -C "$RCDOG_DEPS/IsaacLab" checkout 3c6e67bb5c7ada942a6d1884ab69338f57596f77
"$RCDOG_DEPS/IsaacLab/isaaclab.sh" --install

python -m pip install torch==2.7.0 torchvision==0.22.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==1.26.0 onnx==1.20.1 tensordict==0.11.0 wandb==0.25.1
python -m pip install \
  -e "$RCDOG_ROOT/JEPLO/training/go2_parkour" \
  -e "$RCDOG_ROOT/JEPLO/training/rcdog_parkour" \
  -e "$RCDOG_ROOT/JEPLO/training/rsl_rl" \
  -e "$RCDOG_ROOT/JEPLO/training/lejepa"
```

Isaac Sim首次运行需要接受其EULA并建立图形／驱动运行环境。训练入口默认无窗口；需要窗口时加 `--gui`。

使用CPU线程受限的容器时可设置 `OMP_NUM_THREADS=2`。若运行时找不到PyTorch随附的动态库，应将当前环境的PyTorch库目录加入动态库搜索路径，路径取自自己的环境，不使用作者机器的路径。

## 独立MuJoCo

安装系统编译工具 `build-essential`、`cmake`、`pkg-config` 及可用的OpenGL运行库。在仓库根目录执行：

```bash
export RCDOG_ROOT="$PWD"
export RCDOG_SIM2SIM_CACHE="$HOME/.cache/rcdog_sim2sim"
python3 -m venv "$HOME/.venvs/rcdog-sim2sim"
source "$HOME/.venvs/rcdog-sim2sim/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r "$RCDOG_ROOT/JEPLO/deployment/rcdog_sim2sim/requirements.txt"
```

现有构建入口会获取固定版本的必要SDK头文件和MuJoCo原生界面源码，编译C++程序；无需安装完整Isaac Sim，也不依赖Unitree SDK。模型解压和运行命令见[模型说明](MODELS.md)与[原生指南](../JEPLO/deployment/rcdog_sim2sim/README.md)。

## ROS 2

先在受支持的系统安装ROS 2 Humble，再安装控制器、编译工具和图形开发库：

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

# 首次使用rosdep的机器需要先运行一次：sudo rosdep init
rosdep update
cd "$RCDOG_ROOT/rc_dog2027"
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --packages-up-to bring_up
source install/setup.bash
ros2 launch bring_up sim.launch.py
```

MuJoCo与ONNX Runtime需要安装到构建使用的同一个Python环境，CMake会通过该解释器寻找头文件和动态库；切换Python环境后重新配置构建。ROS仿真使用其自身环境，不要求与原生sim2sim共用venv。控制链、RL模式及其它选项见[ROS 2指南](../rc_dog2027/ReadMe.md)。

默认站立模式无需模型。RL模式需要完整的配对ONNX包；若在构建后才下载新文件，需要重新安装 `dog_motion` 包。
