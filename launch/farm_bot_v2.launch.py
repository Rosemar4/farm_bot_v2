"""Start the original farm world and the camera-first rover."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import xacro


def generate_launch_description():
    share = get_package_share_directory('farm_bot_v2')
    description = xacro.process_file(
        os.path.join(share, 'urdf', 'farm_bot_v2.xacro')
    ).toxml()
    world = os.path.join(share, 'worlds', 'farm_world.sdf')
    config = os.path.join(share, 'config', 'navigation.yaml')
    # Separate sim and perception/control processes so slow inference cannot
    # prevent the steady-clock safety timer from issuing a stop.
    return LaunchDescription([
        DeclareLaunchArgument('run_vision', default_value='true'),
        DeclareLaunchArgument('run_controller', default_value='true'),
        DeclareLaunchArgument('enable_motion', default_value='false'),
        DeclareLaunchArgument('model_path', default_value=os.path.expanduser(
            '~/.cache/farm_bot_v2/model_quantized.onnx')),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('x', default_value='3.75'),
        DeclareLaunchArgument('y', default_value='-12.0'),
        DeclareLaunchArgument('yaw', default_value='1.57079632679'),
        ExecuteProcess(cmd=['ign', 'gazebo', '-r', world], output='screen',
                       condition=IfCondition(LaunchConfiguration('gui'))),
        ExecuteProcess(cmd=['ign', 'gazebo', '-s', '-r', world], output='screen',
                       condition=UnlessCondition(LaunchConfiguration('gui'))),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': description, 'use_sim_time': True}],
             output='screen'),
        Node(package='ros_gz_sim', executable='create', output='screen',
             arguments=['-world', 'proper_farm_world', '-name', 'farm_bot_v2',
                        '-topic', 'robot_description',
                        '-x', LaunchConfiguration('x'),
                        '-y', LaunchConfiguration('y'), '-z', '0.18',
                        '-Y', LaunchConfiguration('yaw')]),
        Node(package='ros_gz_bridge', executable='parameter_bridge', output='screen',
             arguments=[
                 '/cmd_vel@geometry_msgs/msg/Twist]ignition.msgs.Twist',
                 '/scan@sensor_msgs/msg/LaserScan[ignition.msgs.LaserScan',
                 '/camera/image_raw@sensor_msgs/msg/Image[ignition.msgs.Image',
                 '/odom@nav_msgs/msg/Odometry[ignition.msgs.Odometry',
                 '/world/proper_farm_world/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock',
             ], remappings=[('/world/proper_farm_world/clock', '/clock')]),
        Node(package='farm_bot_v2', executable='vision', name='vision',
             condition=IfCondition(LaunchConfiguration('run_vision')),
             parameters=[config, {'use_sim_time': True, 'model_path':
                                  LaunchConfiguration('model_path')}],
             output='screen'),
        Node(package='farm_bot_v2', executable='reactive_drive', name='reactive_drive',
             condition=IfCondition(LaunchConfiguration('run_controller')),
             parameters=[config, {'use_sim_time': True, 'enable_motion':
                 ParameterValue(LaunchConfiguration('enable_motion'), value_type=bool)}],
             output='screen'),
    ])
