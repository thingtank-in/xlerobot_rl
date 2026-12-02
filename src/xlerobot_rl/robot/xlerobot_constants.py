"""XLeRobot facts the sim and the export need, kept in step with `xlerobot_rust/config/xlerobot.toml`.

No LeRobot import: the runtime owns the hardware. These constants exist so a scene, a contract or a
sysid script can name the same ports, ids and cameras the robot uses.
"""

from __future__ import annotations

from dataclasses import dataclass

ARM_MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
"""LeRobot order, motor ids 1-6 on each arm's bus."""

CAM_SIZE = (640, 480)
"""MJPG, 4:3. These Innomaker cameras have no 320x240 mode; 640x360 would distort the image."""

CAM_FPS = 30
CONTROL_HZ = 30.0
BALL_DIAMETER_M = 0.040
BALL_MASS_KG = 0.0027
STEPS_PER_REV = 4096


@dataclass(frozen=True)
class Arm:
    name: str
    port: str
    calib_prefix: str
    bus_marker_id: int
    """A motor id that exists only on this bus: head 7 on the left, wheel 9 on the right."""
    camera: str
    """V4L2 device by USB path. All three cameras report the same serial number."""


ARMS = {
    "left": Arm(
        name="left",
        port="/dev/ttyACM0",
        calib_prefix="left_arm_",
        bus_marker_id=7,
        camera="/dev/v4l/by-path/platform-3610000.usb-usb-0:2.4:1.0-video-index0",
    ),
    "right": Arm(
        name="right",
        port="/dev/ttyACM1",
        calib_prefix="right_arm_",
        bus_marker_id=9,
        camera="/dev/v4l/by-path/platform-3610000.usb-usb-0:2.2:1.0-video-index0",
    ),
}


def raw_to_deg(raw: int, range_min: int, range_max: int) -> float:
    """LeRobot DEGREES normalisation, the same formula as `xlerobot_bus::Calib::raw_to_deg`."""
    mid = (range_min + range_max) / 2.0
    return (raw - mid) * 360.0 / 4095.0
