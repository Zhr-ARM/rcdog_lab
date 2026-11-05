"""仅启动 MuJoCo 后端及内嵌 ControllerManager，供独立调试或总 launch 组合。"""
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
    description = get_package_share_directory('description')
    package = get_package_share_directory('sim_controller')
    # 本包只负责世界、硬件和内嵌管理器；控制器加载与动作节点由各自 launch 启动。
    simulator = Node(
        package='sim_controller', executable='mujoco_node', output='screen',
        parameters=[os.path.join(package, 'config/controllers.yaml'),
                    os.path.join(package, 'config/keyboard.yaml'),
                    os.path.join(package, 'config/sensors.yaml'), {
            'keyboard.enabled': ParameterValue(LaunchConfiguration('keyboard'), value_type=bool),
            'sensors.lidar.noise.spatial_profile': ParameterValue(
                LaunchConfiguration('spatial_profile'), value_type=str),
            'scene': LaunchConfiguration('scene'),
            'robot_description_file': os.path.join(description, 'urdf/robot.urdf'),
            'headless': ParameterValue(LaunchConfiguration('headless'), value_type=bool),
            'paused': ParameterValue(LaunchConfiguration('paused'), value_type=bool),
            'fixed_base': ParameterValue(LaunchConfiguration('fixed_base'), value_type=bool),
            'wait_for_command': ParameterValue(
                LaunchConfiguration('wait_for_command'), value_type=bool),
            'initial_keyframe': ParameterValue(
                LaunchConfiguration('initial_keyframe'), value_type=str),
            'initial_base_height': ParameterValue(
                LaunchConfiguration('initial_base_height'), value_type=float),
            'duration': ParameterValue(LaunchConfiguration('duration'), value_type=float),
        }])
    return LaunchDescription([
        DeclareLaunchArgument('scene', default_value=os.path.join(
            description, 'mjcf/scenes/robocon2027_with_robot.xml')),
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('keyboard', default_value='true'),
        DeclareLaunchArgument('spatial_profile', default_value=os.path.join(
            description, 'config/odin1_spatial_profile.json')),
        DeclareLaunchArgument('paused', default_value='false'),
        DeclareLaunchArgument('fixed_base', default_value='false'),
        # 独立后端默认不等动作命令；总入口可在启动起立动作时显式打开待命门。
        DeclareLaunchArgument('wait_for_command', default_value='false'),
        DeclareLaunchArgument('initial_keyframe', default_value='zero'),
        DeclareLaunchArgument('initial_base_height', default_value='0.0472294933',
                              description='Initial floating-base z; negative keeps keyframe height'),
        DeclareLaunchArgument('duration', default_value='0.0'),
        # 原生窗口关闭或后端退出后，结束包含本 launch 的完整启动会话。
        RegisterEventHandler(OnProcessExit(
            target_action=simulator,
            on_exit=[EmitEvent(event=Shutdown(reason='MuJoCo simulator exited'))])),
        simulator,
    ])
