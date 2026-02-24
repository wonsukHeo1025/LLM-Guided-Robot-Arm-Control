#!/usr/bin/env python3

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare('open_manipulator_yolo_capture')

    yolo_rules_default = PathJoinSubstitution([pkg, 'config', 'rules', 'yolo_rules.yaml'])
    capture_rules_default = PathJoinSubstitution([pkg, 'config', 'rules', 'capture_rules.yaml'])

    return LaunchDescription([
        DeclareLaunchArgument('image_topic', default_value='/camera1/image_raw'),
        DeclareLaunchArgument('yolo_rules_path', default_value=yolo_rules_default),
        DeclareLaunchArgument('capture_rules_path', default_value=capture_rules_default),
        Node(
            package='open_manipulator_yolo_capture',
            executable='capture_worker',
            output='screen',
            parameters=[{
                'image_topic': LaunchConfiguration('image_topic'),
                'yolo_rules_path': LaunchConfiguration('yolo_rules_path'),
                'capture_rules_path': LaunchConfiguration('capture_rules_path'),
            }],
        ),
    ])
