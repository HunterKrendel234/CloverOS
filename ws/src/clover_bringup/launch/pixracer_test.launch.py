"""Select the Pixracer/EKF2/VL53L1X test profile of the standard Clover launch."""
from pathlib import Path

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import AnyLaunchDescriptionSource


def generate_launch_description():
    launch = Path(__file__).with_name("clover.launch.py")
    return LaunchDescription([
        IncludeLaunchDescription(
            AnyLaunchDescriptionSource(str(launch)),
            # clover-led.service already owns the LED controller in CloverOS.
            launch_arguments={"profile": "pixracer_ekf2_vl53l1x", "led_mode": "external"}.items(),
        ),
    ])
