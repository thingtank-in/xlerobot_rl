"""The head-camera ball detector on rendered frames and on a synthetic one."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from xlerobot_rl.perception.head_ball import DetectorConfig, assign_to_arms, detect

FIXTURES = Path(__file__).parent / "fixtures"
BLADES = {"left": (199.0, 155.0), "right": (481.0, 155.0)}
TRUTH = {"h00": {"left": (197, 125), "right": (483, 125)}, "h05": {"left": (188, 71), "right": (495, 71)}}


def load(name: str) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(FIXTURES / f"head_{name}.png")), cv2.COLOR_BGR2RGB)


@pytest.mark.parametrize("name", ["h00", "h05"])
def test_finds_both_balls_within_three_pixels(name):
    arms = assign_to_arms(detect(load(name), expected_radius_px=21.0), BLADES)
    for arm, (tx, ty) in TRUTH[name].items():
        p = arms[arm]
        assert p is not None and p.ball is not None, arm
        assert np.hypot(p.ball.px - tx, p.ball.py - ty) < 3.0, (arm, p.ball)
        assert 18 < p.ball.radius_px < 26


def test_no_ball_when_it_has_left_the_frame():
    arms = assign_to_arms(detect(load("h12"), expected_radius_px=21.0), BLADES)
    assert all(p is not None and p.ball is None for p in arms.values())


def test_paddles_are_found_left_to_right_and_assigned_by_blade_projection():
    pads = detect(load("h00"), expected_radius_px=21.0)
    assert len(pads) == 2 and pads[0].centroid[0] < pads[1].centroid[0]
    swapped = assign_to_arms(pads, {"left": BLADES["right"], "right": BLADES["left"]})
    assert swapped["left"] is pads[1] and swapped["right"] is pads[0]
    far = assign_to_arms(pads, {"left": (10.0, 10.0)}, max_dist_px=50)
    assert far["left"] is None


def test_prefers_the_blob_nearest_the_prediction():
    img = np.full((360, 640, 3), (90, 85, 80), np.uint8)  # a grey floor
    cv2.ellipse(img, (320, 250), (90, 40), 0, 0, 360, (255, 20, 20), -1)  # the rubber
    cv2.circle(img, (300, 180), 20, (255, 255, 255), -1)
    cv2.circle(img, (350, 150), 20, (255, 255, 255), -1)
    pads = detect(img, expected_radius_px=20.0, predicted={0: (348.0, 152.0)})
    assert len(pads) == 1 and pads[0].ball is not None
    assert abs(pads[0].ball.px - 350) < 2 and abs(pads[0].ball.py - 150) < 2
    pads = detect(img, expected_radius_px=20.0, predicted={0: (300.0, 180.0)})
    assert abs(pads[0].ball.px - 300) < 2


def test_rejects_blobs_of_the_wrong_size():
    img = np.zeros((360, 640, 3), np.uint8)
    cv2.ellipse(img, (320, 250), (90, 40), 0, 0, 360, (255, 20, 20), -1)
    cv2.circle(img, (320, 150), 6, (255, 255, 255), -1)  # too small for a 20 px ball
    assert detect(img, expected_radius_px=20.0)[0].ball is None
    cfg = DetectorConfig(radius_ratio=(0.2, 1.6))
    assert detect(img, expected_radius_px=20.0, cfg=cfg)[0].ball is not None
