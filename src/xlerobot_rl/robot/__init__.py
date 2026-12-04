"""Robot definitions: XLeRobot constants, the SO-101 MJCF assets and the whole-robot scene builder."""

from pathlib import Path

SO101_DIR = Path(__file__).parent / "so101"
"""The SO-101 arm with a clamped paddle (TheRobotStudio model, Apache-2.0) and the balance scene."""

SO101_PADDLE_XML = SO101_DIR / "so101_new_calib_paddle.xml"
SCENE_BALANCE_XML = SO101_DIR / "scene_balance.xml"
