"""总仿真入口：组装 dog_sim_control + dog_motion（默认 mode:=rl）+ 可选 dog_teleop。"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression


def _default_scene(desc_share: str) -> str:
    fast = os.path.join(desc_share, 'mjcf', 'scenes', 'robocon2027_with_robot_fastvis.xml')
    if os.path.isfile(fast):
        return fast
    return os.path.join(desc_share, 'mjcf', 'scenes', 'robocon2027_with_robot.xml')


def _default_model(motion_share: str) -> str:
    cand = os.path.join(motion_share, 'models', 'dreamwaq', 'Dec10_12-30-01_iter7700')
    if os.path.isdir(cand):
        return cand
    return os.path.join(motion_share, 'models', 'dreamwaq', 'teammate_Dec09_12-33-54_iter5200')


def generate_launch_description():
    desc_share = get_package_share_directory('description')
    motion_share = get_package_share_directory('dog_motion')

    mode = LaunchConfiguration('mode')
    has_motion = PythonExpression(["'", mode, "' != 'none'"])
    show_gui = PythonExpression([
        "'", LaunchConfiguration('gui'), "'.lower() == 'true' and '",
        LaunchConfiguration('headless'), "'.lower() != 'true'"
    ])
    kb_active = PythonExpression([
        "'", mode, "' in ('rl', 'kinematic') and '",
        LaunchConfiguration('use_gamepad'), "'.lower() != 'true' and '",
        LaunchConfiguration('keyboard'), "'.lower() == 'true' and (", show_gui, ")"
    ])

    def pkg_launch(pkg: str, fname: str):
        return PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory(pkg), 'launch', fname))

    return LaunchDescription([
        SetEnvironmentVariable('ROS_LOCALHOST_ONLY', '1'),
        DeclareLaunchArgument('mode', default_value='rl', choices=['rl', 'kinematic', 'stand', 'none']),
        DeclareLaunchArgument('model_dir', default_value=_default_model(motion_share)),
        DeclareLaunchArgument('max_tilt_deg', default_value='60.0'),
        DeclareLaunchArgument('publish_states', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('scene', default_value=_default_scene(desc_share)),
        DeclareLaunchArgument('gui', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('headless', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('keyboard', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('use_gamepad', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('joy_device', default_value='/dev/input/js0'),
        DeclareLaunchArgument('paused', default_value='false'),
        DeclareLaunchArgument('fixed_base', default_value='false'),
        DeclareLaunchArgument('initial_keyframe', default_value='zero'),
        DeclareLaunchArgument('initial_base_height', default_value='0.0472294933'),
        DeclareLaunchArgument('duration', default_value='0.0'),

        IncludeLaunchDescription(
            pkg_launch('dog_sim_control', 'sim_control.launch.py'),
            launch_arguments={
                'scene': LaunchConfiguration('scene'),
                'gui': show_gui,
                'keyboard': kb_active,
                'paused': LaunchConfiguration('paused'),
                'fixed_base': LaunchConfiguration('fixed_base'),
                'wait_for_command': has_motion,
                'initial_keyframe': LaunchConfiguration('initial_keyframe'),
                'initial_base_height': LaunchConfiguration('initial_base_height'),
                'duration': LaunchConfiguration('duration'),
            }.items(),
        ),
        IncludeLaunchDescription(
            pkg_launch('dog_motion', 'motion.launch.py'),
            condition=IfCondition(has_motion),
            launch_arguments={
                'mode': mode,
                'gamepad_input': LaunchConfiguration('use_gamepad'),
                'model_dir': LaunchConfiguration('model_dir'),
                'max_tilt_deg': LaunchConfiguration('max_tilt_deg'),
                'publish_states': LaunchConfiguration('publish_states'),
            }.items(),
        ),
        IncludeLaunchDescription(
            pkg_launch('dog_teleop', 'teleop.launch.py'),
            condition=IfCondition(LaunchConfiguration('use_gamepad')),
            launch_arguments={'joy_device': LaunchConfiguration('joy_device')}.items(),
        ),
    ])
