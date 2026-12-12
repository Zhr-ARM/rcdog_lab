"""配置并激活 1000Hz dog_motion_controller 插件（及可选官方状态广播器）。"""
import os
from pathlib import Path
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml


def _default_model_dir(share_dir: str) -> str:
    share = Path(share_dir)
    entry = (share / 'config' / 'default_model.txt').read_text(encoding='utf-8').strip()
    return str(share / 'models' / entry)


def _spawn_setup(context):
    share = get_package_share_directory('dog_motion')
    base_yaml = os.path.join(share, 'config', 'motion.yaml')
    mode = LaunchConfiguration('mode').perform(context)
    model_dir = LaunchConfiguration('model_dir').perform(context)
    max_tilt = float(LaunchConfiguration('max_tilt_deg').perform(context))
    pub_states = LaunchConfiguration('publish_states').perform(context).lower() == 'true'
    cm = LaunchConfiguration('controller_manager').perform(context)

    override = {
        'dog_motion_controller': {
            'ros__parameters': {
                'mode': mode,
                'gamepad_input': LaunchConfiguration('gamepad_input').perform(context).lower() == 'true',
                'model_dir': model_dir,
                'max_tilt_deg': max_tilt,
            }
        }
    }
    stand_kp = float(LaunchConfiguration('stand_kp').perform(context))
    stand_kd = float(LaunchConfiguration('stand_kd').perform(context))
    if stand_kp > 0.0 and stand_kd > 0.0:
        override['dog_motion_controller']['ros__parameters']['p'] = [stand_kp] * 12
        override['dog_motion_controller']['ros__parameters']['d'] = [stand_kd] * 12

    tmp = tempfile.NamedTemporaryFile(mode='w', suffix='_motion_override.yaml', delete=False)
    yaml.safe_dump(override, tmp)
    tmp.close()

    nodes = [
        Node(
            package='controller_manager',
            executable='spawner',
            name='spawner_dog_motion',
            output='screen',
            arguments=[
                'dog_motion_controller',
                '--controller-manager', cm,
                '--param-file', base_yaml,
                '--param-file', tmp.name,
                '--controller-manager-timeout', '20',
                '--switch-timeout', '20',
            ],
        )
    ]
    if pub_states:
        nodes.append(
            Node(
                package='controller_manager',
                executable='spawner',
                name='spawner_broadcasters',
                output='screen',
                arguments=[
                    'joint_state_broadcaster',
                    'imu_sensor_broadcaster',
                    '--controller-manager', cm,
                    '--controller-manager-timeout', '20',
                    '--switch-timeout', '20',
                ],
            )
        )
    return nodes


def generate_launch_description():
    share = get_package_share_directory('dog_motion')
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='rl', choices=['rl', 'kinematic', 'stand']),
        DeclareLaunchArgument('gamepad_input', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('model_dir', default_value=_default_model_dir(share)),
        DeclareLaunchArgument('max_tilt_deg', default_value='60.0'),
        DeclareLaunchArgument('stand_kp', default_value='0.0'),
        DeclareLaunchArgument('stand_kd', default_value='0.0'),
        DeclareLaunchArgument('publish_states', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('controller_manager', default_value='/controller_manager'),
        OpaqueFunction(function=_spawn_setup),
    ])
