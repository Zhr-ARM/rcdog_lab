"""启动 Linux 手柄驱动与 dog_teleop_node 映射节点。"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('dog_teleop'), 'config', 'teleop.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('joy_device', default_value='/dev/input/dog_remote'),
        Node(
            package='joy_linux',
            executable='joy_linux_node',
            name='joy_linux_node',
            output='screen',
            parameters=[cfg, {'dev': LaunchConfiguration('joy_device')}],
        ),
        Node(
            package='dog_teleop',
            executable='dog_teleop_node',
            name='dog_teleop_node',
            output='screen',
            parameters=[cfg],
        ),
    ])
