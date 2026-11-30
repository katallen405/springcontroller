"""Spring balance camera reader.

    ros2 launch springcontroller spring_balance.launch.py
    ros2 launch springcontroller spring_balance.launch.py device:=/dev/video0
    ros2 launch springcontroller spring_balance.launch.py image_topic:=/image_raw

Calibrate first: ros2 run springcontroller spring_balance_calibrate
Publishes /spring_balance/force (Float64), /spring_balance/wrench
(WrenchStamped, force.z) and /spring_balance/debug_image.
"""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    args = [
        DeclareLaunchArgument("device", default_value="0"),
        DeclareLaunchArgument("image_topic", default_value=""),
        DeclareLaunchArgument(
            "calibration_file",
            default_value=os.path.expanduser("~/.ros/spring_balance.yaml")),
        DeclareLaunchArgument("median_window", default_value="5"),
        DeclareLaunchArgument("min_contrast", default_value="25.0"),
    ]
    node = Node(
        package="springcontroller",
        executable="spring_balance_reader",
        name="spring_balance",
        output="screen",
        parameters=[{
            "device": ParameterValue(LaunchConfiguration("device"),
                                     value_type=str),
            "image_topic": ParameterValue(LaunchConfiguration("image_topic"),
                                          value_type=str),
            "calibration_file": LaunchConfiguration("calibration_file"),
            "median_window": ParameterValue(
                LaunchConfiguration("median_window"), value_type=int),
            "min_contrast": ParameterValue(
                LaunchConfiguration("min_contrast"), value_type=float),
        }],
    )
    return LaunchDescription(args + [node])
