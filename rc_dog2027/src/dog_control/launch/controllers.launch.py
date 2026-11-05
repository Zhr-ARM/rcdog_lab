"""向已有 ControllerManager 加载公共控制器，供仿真和未来实机总入口复用。"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('controller_manager', default_value='/controller_manager'),
        # 本入口只加载控制器，不创建硬件、仿真世界或动作节点。
        Node(package='controller_manager', executable='spawner', output='screen',
             arguments=['joint_state_broadcaster', 'joint_command_controller',
                        '--controller-manager', LaunchConfiguration('controller_manager')]),
    ])
