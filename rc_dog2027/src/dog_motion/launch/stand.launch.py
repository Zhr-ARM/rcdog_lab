"""保留独立站立入口，与 RL 入口使用同一个 motion_node，避免两个发布者抢关节。"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    share = get_package_share_directory('dog_motion')
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'motion.launch.py')),
            launch_arguments={'mode': 'stand', 'use_sim_time': LaunchConfiguration('use_sim_time')}.items(),
        ),
    ])
