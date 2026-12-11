"""总实机入口：组装 dog_real_control (500Hz CAN + WitImu) + dog_motion + dog_teleop。"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def _default_model(motion_share: str) -> str:
    cand = os.path.join(motion_share, 'models', 'dreamwaq', 'Dec10_12-30-01_iter7700')
    if os.path.isdir(cand):
        return cand
    return os.path.join(motion_share, 'models', 'dreamwaq', 'teammate_Dec09_12-33-54_iter5200')


def generate_launch_description():
    motion_share = get_package_share_directory('dog_motion')

    def pkg_launch(pkg: str, fname: str):
        return PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory(pkg), 'launch', fname))

    return LaunchDescription([
        SetEnvironmentVariable('ROS_LOCALHOST_ONLY', '1'),
        DeclareLaunchArgument('mode', default_value='rl', choices=['rl', 'kinematic', 'stand']),
        DeclareLaunchArgument('model_dir', default_value=_default_model(motion_share)),
        DeclareLaunchArgument('max_tilt_deg', default_value='60.0'),
        DeclareLaunchArgument('publish_states', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('stand_kp', default_value='0.0'),
        DeclareLaunchArgument('stand_kd', default_value='0.0'),
        DeclareLaunchArgument('arm', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('set_zero_on_start', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('can_rate_hz', default_value='500'),
        DeclareLaunchArgument('shutdown_damping_s', default_value='3.0'),
        DeclareLaunchArgument('shutdown_damping_kd', default_value='1.8'),
        DeclareLaunchArgument('use_imu', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('imu_port', default_value='/dev/ttyimu_ch340'),
        DeclareLaunchArgument('imu_baud', default_value='230400'),
        DeclareLaunchArgument('use_teleop', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('joy_device', default_value='/dev/input/dog_remote'),

        IncludeLaunchDescription(
            pkg_launch('dog_real_control', 'real_control.launch.py'),
            launch_arguments={
                'arm': LaunchConfiguration('arm'),
                'set_zero_on_start': LaunchConfiguration('set_zero_on_start'),
                'can_rate_hz': LaunchConfiguration('can_rate_hz'),
                'shutdown_damping_s': LaunchConfiguration('shutdown_damping_s'),
                'shutdown_damping_kd': LaunchConfiguration('shutdown_damping_kd'),
                'use_imu': LaunchConfiguration('use_imu'),
                'imu_port': LaunchConfiguration('imu_port'),
                'imu_baud': LaunchConfiguration('imu_baud'),
            }.items(),
        ),
        IncludeLaunchDescription(
            pkg_launch('dog_motion', 'motion.launch.py'),
            launch_arguments={
                'mode': LaunchConfiguration('mode'),
                'model_dir': LaunchConfiguration('model_dir'),
                'max_tilt_deg': LaunchConfiguration('max_tilt_deg'),
                'stand_kp': LaunchConfiguration('stand_kp'),
                'stand_kd': LaunchConfiguration('stand_kd'),
                'publish_states': LaunchConfiguration('publish_states'),
            }.items(),
        ),
        IncludeLaunchDescription(
            pkg_launch('dog_teleop', 'teleop.launch.py'),
            condition=IfCondition(LaunchConfiguration('use_teleop')),
            launch_arguments={'joy_device': LaunchConfiguration('joy_device')}.items(),
        ),
    ])
