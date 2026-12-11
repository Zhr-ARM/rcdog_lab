"""启动 MuJoCo 1000Hz 物理后端与内嵌 ControllerManager。"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler, SetEnvironmentVariable
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import Command, FindExecutable, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    desc_share = get_package_share_directory('description')
    sim_share = get_package_share_directory('dog_sim_control')
    xacro_file = os.path.join(desc_share, 'urdf', 'robot.urdf.xacro')

    robot_xml = Command([FindExecutable(name='xacro'), ' ', xacro_file, ' backend:=sim'])

    simulator = Node(
        package='dog_sim_control',
        executable='mujoco_node',
        output='screen',
        arguments=['--ros-args', '--log-level', 'joint_state_broadcaster:=error'],
        remappings=[('/imu_sensor_broadcaster/imu', '/imu/data')],
        parameters=[
            os.path.join(sim_share, 'config', 'controllers.yaml'),
            os.path.join(sim_share, 'config', 'keyboard.yaml'),
            {
                'robot_description': ParameterValue(robot_xml, value_type=str),
                'scene': LaunchConfiguration('scene'),
                'gui': ParameterValue(LaunchConfiguration('gui'), value_type=bool),
                'keyboard.enabled': ParameterValue(LaunchConfiguration('keyboard'), value_type=bool),
                'paused': ParameterValue(LaunchConfiguration('paused'), value_type=bool),
                'fixed_base': ParameterValue(LaunchConfiguration('fixed_base'), value_type=bool),
                'wait_for_command': ParameterValue(LaunchConfiguration('wait_for_command'), value_type=bool),
                'initial_keyframe': ParameterValue(LaunchConfiguration('initial_keyframe'), value_type=str),
                'initial_base_height': ParameterValue(LaunchConfiguration('initial_base_height'), value_type=float),
                'duration': ParameterValue(LaunchConfiguration('duration'), value_type=float),
            },
        ],
    )

    fast_scene = os.path.join(desc_share, 'mjcf', 'scenes', 'robocon2027_with_robot_fastvis.xml')
    default_scene = fast_scene if os.path.isfile(fast_scene) else os.path.join(
        desc_share, 'mjcf', 'scenes', 'robocon2027_with_robot.xml')

    actions = []
    if 'WSL_DISTRO_NAME' in os.environ:
        actions.append(SetEnvironmentVariable('MESA_D3D12_DEFAULT_ADAPTER_NAME', 'NVIDIA'))

    return LaunchDescription(actions + [
        DeclareLaunchArgument('scene', default_value=default_scene),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('keyboard', default_value='true'),
        DeclareLaunchArgument('paused', default_value='false'),
        DeclareLaunchArgument('fixed_base', default_value='false'),
        DeclareLaunchArgument('wait_for_command', default_value='true'),
        DeclareLaunchArgument('initial_keyframe', default_value='zero'),
        DeclareLaunchArgument('initial_base_height', default_value='0.0472294933'),
        DeclareLaunchArgument('duration', default_value='0.0'),
        RegisterEventHandler(OnProcessExit(
            target_action=simulator,
            on_exit=[EmitEvent(event=Shutdown(reason='MuJoCo simulator exited'))])),
        simulator,
    ])
