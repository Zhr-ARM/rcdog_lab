"""本包模型预览入口：调用查看器，不加载控制器或站立动作。"""

import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration


def launch_viewer(context):
    # 通过 ROS 2 包索引定位安装后的地图，从任意目录启动都能找到资源。
    package_share = get_package_share_directory("description")
    spawn_robot = LaunchConfiguration("spawn_robot").perform(context) == "true"
    scene = LaunchConfiguration("scene").perform(context)
    # 显式指定 scene 时优先使用该文件，否则按 spawn_robot 选择组合场景或纯地图。
    if not scene:
        relative = ("scenes", "robocon2027_with_robot.xml") if spawn_robot else ("worlds", "robocon2027.xml")
        scene = os.path.join(package_share, "mjcf", *relative)

    # 查看器是普通进程，使用 ExecuteProcess 启动，无需包装成 ROS 2 节点。
    # sys.executable 保持与 ROS 2 launch 相同的 Python 环境；其中应已安装 mujoco。
    # 预览入口只设置初始姿态，窗口交互和物理推进仍使用官方 Simulate。
    viewer = ExecuteProcess(
        cmd=[
            sys.executable,
            "-m", "mujoco.viewer", "--mjcf=" + scene,
        ],
        output="screen",
        log_cmd=True,
    )

    return [viewer]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("spawn_robot", default_value="true", choices=["true", "false"],
                              description="是否加入带 ODIN1 雷达的机器人。"),
        DeclareLaunchArgument("scene", default_value="", description="可选：覆盖默认场景的 XML 路径。"),
        OpaqueFunction(function=launch_viewer),
    ])
