"""Find the white ball above each red paddle in a head-camera frame.

After [asimov-pingpong-balance](https://huggingface.co/cetiennec/asimov-pingpong-balance) (MIT), whose detector masks
the red rubber first and looks for a white blob inside it. Juggling moves the ball off the rubber, so here the search
region is the paddle mask extended upward by the bounce height, and the candidate must have about the apparent size
a 40 mm ball has at the paddle's depth. One frame can hold several paddles; each gets its own region and at most one
ball. Which paddle is which arm is the caller's business (project the blade centres from forward kinematics and take
the nearest; `assign_to_arms` does it).

Colours are HSV thresholds on an RGB frame. The defaults fit the MuJoCo render (rubber rgba 1 0 0, ball white) and
are the first thing to re-tune on the robot's own frames.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class DetectorConfig:
    red_lo: tuple[tuple[int, int, int], ...] = ((0, 110, 70), (168, 110, 70))
    red_hi: tuple[tuple[int, int, int], ...] = ((12, 255, 255), (180, 255, 255))
    """Two hue bands (OpenCV hue is 0..180): the rubber at both ends of the wheel."""
    white_lo: tuple[int, int, int] = (0, 0, 160)
    white_hi: tuple[int, int, int] = (180, 60, 255)
    """Bright and unsaturated: the lit cap of the ball. Its shaded underside is darker than the floor behind it, so
    the blob is the top part of the ball; the centre is recovered from the cap's width and top (`_cap_circle`)."""
    open_px: int = 1
    """Opening of the white mask: drops the floor's thin edge marks and specular slivers."""
    min_paddle_area: int = 400
    """Red components smaller than this are not paddles, px^2."""
    region_up_px: int = 160
    """How far above the rubber the ball may be, px (the bounce height at the paddle's depth)."""
    region_side_px: int = 25
    radius_ratio: tuple[float, float] = (0.55, 1.6)
    """Accepted blob radius as a fraction of the expected one."""
    min_fill: float = 0.45
    """Blob area over its bounding box: a disc gives 0.785."""
    aspect: tuple[float, float] = (0.5, 2.0)
    close_px: int = 3
    """Morphological closing of the red mask (the ball cuts a hole in it)."""
    extra: dict = field(default_factory=dict)


@dataclass
class Detection:
    px: float
    py: float
    """Ball centre in pixels (x right, y down)."""
    radius_px: float
    fill: float
    """Blob area over its bounding box (a full disc gives 0.785, a lit cap less)."""


@dataclass
class PaddleDetection:
    centroid: tuple[float, float]
    """Centroid of the red rubber, px."""
    bbox: tuple[int, int, int, int]
    """x, y, w, h of the rubber."""
    area: int
    ball: Detection | None


def _red_mask(hsv: np.ndarray, cfg: DetectorConfig) -> np.ndarray:
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in zip(cfg.red_lo, cfg.red_hi, strict=True):
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    if cfg.close_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cfg.close_px + 1, 2 * cfg.close_px + 1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def _cap_circle(x: int, y: int, w: int, h: int) -> tuple[float, float, float]:
    """Centre and radius of a sphere whose lit cap fills this bounding box: the cap's width is the diameter when the
    equator is lit (the light comes from above), and its top is the sphere's top."""
    r = w / 2
    return x + r, y + r, r


def _blobs(white: np.ndarray, region: np.ndarray, expected_radius_px: float, cfg: DetectorConfig,
           predicted: tuple[float, float] | None) -> Detection | None:
    n, _labels, stats, _centroids = cv2.connectedComponentsWithStats(white & region, connectivity=8)
    best, best_key = None, None
    r_lo, r_hi = (expected_radius_px * k for k in cfg.radius_ratio)
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        cx, cy, r = _cap_circle(x, y, w, h)
        if not (r_lo <= r <= r_hi):
            continue
        fill = area / float(w * h)
        if fill < cfg.min_fill or not (cfg.aspect[0] <= w / h <= cfg.aspect[1]):
            continue
        if predicted is not None:
            dist = float(np.hypot(cx - predicted[0], cy - predicted[1]))
            key = dist if dist < 3 * expected_radius_px else 1e6 - area  # near the prediction, else the largest
        else:
            key = -area
        if best_key is None or key < best_key:
            best, best_key = Detection(float(cx), float(cy), float(r), float(fill)), key
    return best


def detect(img_rgb: np.ndarray, expected_radius_px: float, cfg: DetectorConfig | None = None,
           predicted: dict[int, tuple[float, float]] | None = None) -> list[PaddleDetection]:
    """Every paddle in the frame, left to right in the image, each with its ball if one is found.

    `expected_radius_px`: the apparent radius of the ball at the paddle's depth (`Pinhole.radius_px`).
    `predicted`: optional pixel prediction per paddle index, to prefer the blob nearest to it.
    """
    cfg = cfg or DetectorConfig()
    hsv = cv2.cvtColor(np.ascontiguousarray(img_rgb), cv2.COLOR_RGB2HSV)
    red = _red_mask(hsv, cfg)
    white = cv2.inRange(hsv, np.array(cfg.white_lo, np.uint8), np.array(cfg.white_hi, np.uint8))
    if cfg.open_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cfg.open_px + 1, 2 * cfg.open_px + 1))
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN, k)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(red, connectivity=8)
    paddles = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= cfg.min_paddle_area]
    paddles.sort(key=lambda i: centroids[i][0])
    # Dilate upward and a little sideways: where a bouncing ball can be. With the anchor on the kernel's top row,
    # an output pixel is set when any input pixel up to `region_up_px` below it is set.
    kernel = np.ones((cfg.region_up_px + 1, 2 * cfg.region_side_px + 1), np.uint8)
    anchor = (cfg.region_side_px, 0)
    out = []
    for k, i in enumerate(paddles):
        own = (labels == i).astype(np.uint8) * 255
        region = cv2.dilate(own, kernel, anchor=anchor)
        ball = _blobs(white, region, expected_radius_px, cfg, predicted.get(k) if predicted else None)
        x, y, w, h, area = (int(v) for v in stats[i])
        out.append(PaddleDetection((float(centroids[i][0]), float(centroids[i][1])), (x, y, w, h), area, ball))
    return out


def detect_white_ball(img_rgb: np.ndarray, expected_radius_px: float, cfg: DetectorConfig | None = None,
                      predicted: tuple[float, float] | None = None,
                      roi: tuple[int, int, int, int] | None = None) -> Detection | None:
    """The white ball anywhere in a frame (the wrist camera, where there is no rubber to anchor on): a blob of about
    the expected size, nearest to `predicted` if given, else the largest. `roi` is (x, y, w, h)."""
    cfg = cfg or DetectorConfig()
    hsv = cv2.cvtColor(np.ascontiguousarray(img_rgb), cv2.COLOR_RGB2HSV)
    white = cv2.inRange(hsv, np.array(cfg.white_lo, np.uint8), np.array(cfg.white_hi, np.uint8))
    if cfg.open_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cfg.open_px + 1, 2 * cfg.open_px + 1))
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN, k)
    region = np.full(white.shape, 255, np.uint8)
    if roi is not None:
        x, y, w, h = roi
        region[:] = 0
        region[max(y, 0) : y + h, max(x, 0) : x + w] = 255
    return _blobs(white, region, expected_radius_px, cfg, predicted)


def assign_to_arms(paddles: list[PaddleDetection], blade_px: dict[str, tuple[float, float]],
                   max_dist_px: float = 120.0) -> dict[str, PaddleDetection | None]:
    """Match detected paddles to arms by the projected blade centres (forward kinematics), nearest first."""
    out: dict[str, PaddleDetection | None] = {a: None for a in blade_px}
    taken: set[int] = set()
    pairs = sorted(
        ((np.hypot(p.centroid[0] - bx, p.centroid[1] - by), a, k) for a, (bx, by) in blade_px.items()
         for k, p in enumerate(paddles)),
        key=lambda t: t[0],
    )
    for dist, a, k in pairs:
        if out[a] is None and k not in taken and dist <= max_dist_px:
            out[a] = paddles[k]
            taken.add(k)
    return out
