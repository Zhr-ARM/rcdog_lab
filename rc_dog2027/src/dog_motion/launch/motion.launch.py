"""本包统一动作入口：只站立，或起立后进入 RL；不负责启动仿真后端。"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = get_package_share_directory('dog_motion')
    node = Node(
        package='dog_motion', executable='motion_node', name='motion_node', output='screen',
        parameters=[
            os.path.join(share, 'config', 'stand.yaml'),
            os.path.join(share, 'config', 'rl.yaml'),
            {'mode': LaunchConfiguration('mode'),
             'model_dir': LaunchConfiguration('model_dir'),
             'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)},
        ],
    )
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='stand', choices=['stand', 'rl']),
        DeclareLaunchArgument('model_dir', default_value=os.path.join(
            share, 'models', 'v0.3_16500')),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        RegisterEventHandler(OnProcessExit(target_action=node, on_exit=[
            EmitEvent(event=Shutdown(reason='dog_motion 退出，结束本次部署'))])),
        node,
    ])
