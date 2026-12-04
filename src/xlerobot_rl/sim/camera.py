"""Pinhole projection for MuJoCo cameras: is a point in the image, and where.

MuJoCo cameras look along their -z with +y up. `fovy` is the vertical field of view; the horizontal one follows
from the aspect ratio of the render size.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class Pinhole:
    cam_id: int
    width: int
    height: int
    fovy_deg: float

    @classmethod
    def from_model(cls, model: mujoco.MjModel, name: str, width: int | None = None, height: int | None = None) -> Pinhole:
        cam = model.camera(name)
        w, h = model.cam_resolution[cam.id]
        return cls(cam.id, int(width or w or 640), int(height or h or 480), float(model.cam_fovy[cam.id]))

    @property
    def focal_px(self) -> float:
        return self.height / 2 / np.tan(np.deg2rad(self.fovy_deg) / 2)

    def project(self, data: mujoco.MjData, point: np.ndarray) -> tuple[float, float, float]:
        """(u, v, depth): u, v in -1..1 across the image (u right, v down), depth along the optical axis in m.

        Points behind the camera get a negative depth and meaningless u, v.
        """
        r = data.cam_xmat[self.cam_id].reshape(3, 3)
        p = r.T @ (np.asarray(point, float) - data.cam_xpos[self.cam_id])
        depth = -p[2]
        if depth <= 1e-9:
            return float("nan"), float("nan"), float(depth)
        t = np.tan(np.deg2rad(self.fovy_deg) / 2)
        aspect = self.width / self.height
        return float(p[0] / depth / (t * aspect)), float(-p[1] / depth / t), float(depth)

    def pixel(self, data: mujoco.MjData, point: np.ndarray) -> tuple[float, float, float]:
        u, v, depth = self.project(data, point)
        return (u + 1) / 2 * self.width, (v + 1) / 2 * self.height, depth

    def ray(self, data: mujoco.MjData, px: float, py: float) -> tuple[np.ndarray, np.ndarray]:
        """The world-frame ray through a pixel: (camera position, unit direction). Inverse of `pixel`."""
        t = np.tan(np.deg2rad(self.fovy_deg) / 2)
        aspect = self.width / self.height
        u = 2 * px / self.width - 1
        v = 2 * py / self.height - 1
        d_cam = np.array([u * t * aspect, -v * t, -1.0])
        r = data.cam_xmat[self.cam_id].reshape(3, 3)
        d_world = r @ d_cam
        return data.cam_xpos[self.cam_id].copy(), d_world / np.linalg.norm(d_world)

    def radius_px(self, depth: float, radius_m: float) -> float:
        """Apparent radius of a sphere at this depth, pixels."""
        return self.focal_px * radius_m / depth

    def range_along_ray(self, px: float, py: float, depth: float) -> float:
        """Distance from the camera to a point at `depth` (along the optical axis) seen at this pixel: the length
        to put on the ray from `ray()`, which is longer than the depth off-axis."""
        t = np.tan(np.deg2rad(self.fovy_deg) / 2)
        aspect = self.width / self.height
        u = 2 * px / self.width - 1
        v = 2 * py / self.height - 1
        return depth * float(np.sqrt(1 + (u * t * aspect) ** 2 + (v * t) ** 2))

    def in_view(self, data: mujoco.MjData, point: np.ndarray, margin: float = 0.0) -> bool:
        u, v, depth = self.project(data, point)
        return depth > 0 and abs(u) < 1 - margin and abs(v) < 1 - margin
