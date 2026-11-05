"""总仿真入口：组合各包 launch，选择独立站立或站立后切入 RL。"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression


def generate_launch_description():
    description = get_package_share_directory('description')
    motion = get_package_share_directory('dog_motion')
    mode = LaunchConfiguration('mode')
    stand = LaunchConfiguration('stand')
    # 保留旧 stand:=false 调试入口；RL 模式始终先执行起立过程。
    has_motion = PythonExpression([
        "'", mode, "' == 'rl' or ('", mode,
        "' == 'stand' and '", stand, "'.lower() == 'true')"])
    keyboard = PythonExpression([
        "'", mode, "' == 'rl' and '", LaunchConfiguration('keyboard'),
        "'.lower() == 'true' and '", LaunchConfiguration('headless'),
        "'.lower() != 'true'"])

    def package_launch(package, filename):
        return PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory(package), 'launch', filename))

    backend_arguments = {
        name: LaunchConfiguration(name) for name in (
            'scene', 'headless', 'paused', 'fixed_base', 'wait_for_command',
            'initial_keyframe', 'initial_base_height', 'duration')
    }
    backend_arguments['keyboard'] = keyboard

    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='stand', choices=['stand', 'rl', 'none']),
        DeclareLaunchArgument('keyboard', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('model_dir', default_value=os.path.join(
            motion, 'models', 'v0.3_16500')),
        DeclareLaunchArgument('scene', default_value=os.path.join(
            description, 'mjcf/scenes/robocon2027_with_robot.xml')),
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('paused', default_value='false'),
        DeclareLaunchArgument('fixed_base', default_value='false'),
        DeclareLaunchArgument('stand', default_value='true',
                              description='Legacy switch for mode=stand; use mode=none for backend only'),
        DeclareLaunchArgument('wait_for_command', default_value=has_motion),
        DeclareLaunchArgument('initial_keyframe', default_value='zero'),
        DeclareLaunchArgument('initial_base_height', default_value='0.0472294933'),
        DeclareLaunchArgument('duration', default_value='0.0'),
        IncludeLaunchDescription(
            package_launch('sim_controller', 'sim.launch.py'),
            launch_arguments=backend_arguments.items()),
        IncludeLaunchDescription(package_launch('dog_control', 'controllers.launch.py')),
        # 只启动一个动作节点：RL 模式内部调用同一份站立算法完成交接。
        IncludeLaunchDescription(
            package_launch('dog_motion', 'motion.launch.py'),
            condition=IfCondition(has_motion),
            launch_arguments={'mode': mode, 'model_dir': LaunchConfiguration('model_dir'),
                              'use_sim_time': 'true'}.items()),
    ])
