"""纯模型与赛场预览（调用 mujoco.viewer，不加载控制器）。"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration


def _launch_viewer(context):
    share = get_package_share_directory('description')
    spawn = LaunchConfiguration('spawn_robot').perform(context).lower() == 'true'
    rel = 'mjcf/scenes/robocon2027_with_robot.xml' if spawn else 'mjcf/worlds/robocon2027.xml'
    mjcf = os.path.join(share, rel)
    return [ExecuteProcess(cmd=['python3', '-m', 'mujoco.viewer', f'--mjcf={mjcf}'], output='screen')]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('spawn_robot', default_value='true', choices=['true', 'false']),
        OpaqueFunction(function=_launch_viewer),
    ])
