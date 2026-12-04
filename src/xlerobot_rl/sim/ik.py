"""Paddle inverse kinematics: five arm joints for a blade centre and a face normal.

Damped least squares on a scratch `MjData`, iterated on the *commanded* joint positions rather than the measured
ones, so a lagging position servo does not pull the target. The blade has three position and two orientation
degrees of freedom (the roll about its normal is free), which matches the five joints exactly.
"""

from __future__ import annotations

import mujoco
import numpy as np

from xlerobot_rl.robot.xlerobot_scene import ARM_JOINTS


class PaddleIk:
    def __init__(self, model: mujoco.MjModel, arm: str, damping: float = 0.02, limit_margin_rad: float = 0.05):
        self.m = model
        self.scratch = mujoco.MjData(model)
        self.site = model.site(f"{arm}_blade_center").id
        joints = [model.joint(f"{arm}_{j}").id for j in ARM_JOINTS]
        self.qadr = np.array([model.jnt_qposadr[j] for j in joints])
        self.vadr = np.array([model.jnt_dofadr[j] for j in joints])
        self.lo = model.jnt_range[joints, 0] + limit_margin_rad
        self.hi = model.jnt_range[joints, 1] - limit_margin_rad
        self.damping = damping
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros((3, model.nv))

    def blade(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Blade centre and face normal for the joint vector `q` (the other joints stay at the scratch values)."""
        self._set(q)
        return self.scratch.site_xpos[self.site].copy(), self.scratch.site_xmat[self.site].reshape(3, 3)[:, 2].copy()

    def solve(self, q0: np.ndarray, target_pos: np.ndarray, target_normal: np.ndarray, iters: int = 3,
              max_step_rad: float = 0.3) -> np.ndarray:
        """Joint targets that put the blade centre at `target_pos` with its normal along `target_normal`."""
        q = np.clip(np.asarray(q0, float).copy(), self.lo, self.hi)
        n_t = np.asarray(target_normal, float)
        n_t = n_t / np.linalg.norm(n_t)
        for _ in range(iters):
            self._set(q)
            d = self.scratch
            p = d.site_xpos[self.site]
            n = d.site_xmat[self.site].reshape(3, 3)[:, 2]
            mujoco.mj_jacSite(self.m, d, self._jp, self._jr, self.site)
            jp = self._jp[:, self.vadr]
            # d(n)/dt = w x n  =>  dn/dq = -[n]x Jr ; keep the two rows orthogonal to n
            jn = -_skew(n) @ self._jr[:, self.vadr]
            u, v = _tangent_basis(n)
            err_n = np.cross(n, n_t)  # small-angle rotation taking n to n_t
            jac = np.vstack([jp, u @ jn, v @ jn])
            err = np.concatenate([np.asarray(target_pos, float) - p, [u @ np.cross(err_n, n), v @ np.cross(err_n, n)]])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + self.damping**2 * np.eye(5), err)
            norm = np.linalg.norm(dq)
            if norm > max_step_rad:
                dq *= max_step_rad / norm
            q = np.clip(q + dq, self.lo, self.hi)
        return q

    def _set(self, q: np.ndarray) -> None:
        self.scratch.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.scratch)
        mujoco.mj_comPos(self.m, self.scratch)


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], float)


def _tangent_basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)
