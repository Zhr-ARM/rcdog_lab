"""启动实机 1000Hz ros2_control_node（500Hz 无锁 CAN J60System + WitImuSensor）。"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import Command, FindExecutable, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile, ParameterValue


def generate_launch_description():
    desc_share = get_package_share_directory('description')
    real_share = get_package_share_directory('dog_real_control')
    xacro_file = os.path.join(desc_share, 'urdf', 'robot.urdf.xacro')

    robot_xml = Command([
        FindExecutable(name='xacro'), ' ', xacro_file,
        ' backend:=real',
        ' arm:=', LaunchConfiguration('arm'),
        ' set_zero_on_start:=', LaunchConfiguration('set_zero_on_start'),
        ' can_rate_hz:=', LaunchConfiguration('can_rate_hz'),
        ' shutdown_damping_s:=', LaunchConfiguration('shutdown_damping_s'),
        ' shutdown_damping_kd:=', LaunchConfiguration('shutdown_damping_kd'),
        ' use_imu:=', LaunchConfiguration('use_imu'),
        ' imu_port:=', LaunchConfiguration('imu_port'),
        ' imu_baud:=', LaunchConfiguration('imu_baud'),
    ])
    robot_desc = {'robot_description': ParameterValue(robot_xml, value_type=str)}

    control_node = Node(
        package='controller_manager',
        executable='ros2_control_node',
        output='both',
        emulate_tty=True,
        sigterm_timeout='15',
        sigkill_timeout='10',
        arguments=['--ros-args', '--log-level', 'joint_state_broadcaster:=error'],
        remappings=[('/imu_sensor_broadcaster/imu', '/imu/data')],
        parameters=[
            robot_desc,
            ParameterFile(os.path.join(real_share, 'config', 'controllers.yaml')),
            {'use_sim_time': False},
        ],
    )

    state_pub = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='both',
        parameters=[robot_desc, {'use_sim_time': False}],
    )

    return LaunchDescription([
        DeclareLaunchArgument('arm', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('set_zero_on_start', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('can_rate_hz', default_value='500'),
        DeclareLaunchArgument('shutdown_damping_s', default_value='3.0'),
        DeclareLaunchArgument('shutdown_damping_kd', default_value='1.8'),
        DeclareLaunchArgument('use_imu', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('imu_port', default_value='/dev/ttyimu_ch340'),
        DeclareLaunchArgument('imu_baud', default_value='230400'),
        RegisterEventHandler(OnProcessExit(
            target_action=control_node,
            on_exit=[EmitEvent(event=Shutdown(reason='ros2_control_node exited'))])),
        state_pub,
        control_node,
    ])
