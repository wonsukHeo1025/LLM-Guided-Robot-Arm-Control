#!/usr/bin/env python3

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare('open_manipulator_voice_json')

    stt_rules_default = PathJoinSubstitution([pkg, 'config', 'rules', 'stt_rules.yaml'])
    intent_rules_default = PathJoinSubstitution([pkg, 'config', 'rules', 'intent_rules_en.yaml'])
    pose_rules_default = PathJoinSubstitution([pkg, 'config', 'rules', 'pose_rules.yaml'])
    safety_rules_default = PathJoinSubstitution([pkg, 'config', 'rules', 'safety_rules.yaml'])
    schema_default = PathJoinSubstitution([pkg, 'config', 'schemas', 'command_request.schema.json'])

    return LaunchDescription([
        DeclareLaunchArgument('stt_rules_path', default_value=stt_rules_default),
        DeclareLaunchArgument('intent_rules_path', default_value=intent_rules_default),
        DeclareLaunchArgument('pose_rules_path', default_value=pose_rules_default),
        DeclareLaunchArgument('safety_rules_path', default_value=safety_rules_default),
        DeclareLaunchArgument('command_request_schema_path', default_value=schema_default),
        DeclareLaunchArgument('command_request_topic', default_value='/mvp/command_request'),
        DeclareLaunchArgument('transcript_topic', default_value='/mvp/transcript'),
        Node(
            package='open_manipulator_voice_json',
            executable='voice_daemon',
            output='screen',
            parameters=[{
                'stt_rules_path': LaunchConfiguration('stt_rules_path'),
                'intent_rules_path': LaunchConfiguration('intent_rules_path'),
                'pose_rules_path': LaunchConfiguration('pose_rules_path'),
                'safety_rules_path': LaunchConfiguration('safety_rules_path'),
                'command_request_schema_path': LaunchConfiguration('command_request_schema_path'),
                'command_request_topic': LaunchConfiguration('command_request_topic'),
                'transcript_topic': LaunchConfiguration('transcript_topic'),
            }],
        ),
    ])
