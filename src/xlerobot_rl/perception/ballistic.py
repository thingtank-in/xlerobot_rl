"""A ballistic Kalman filter for a bouncing ball, fed by camera rays that arrive late.

The state is the ball's position and velocity in the world. Between measurements it falls under gravity with
quadratic drag and bounces off the paddle plane it is told about. Measurements are lines in space: the ray through a
detection in any camera (head, wrist), the vertical line above a blade centre as a soft prior, or a depth along a
ray from the ball's apparent size. A line fixes the two components of position across it, so one camera ray plus
the column prior gives a full 3D fix, and a second camera's ray makes the prior unnecessary.

Frames reach the filter 70-160 ms after capture (the robot's camera, decode and detection latency), so a measurement
is applied at its capture time: the filter keeps checkpoints and the recent measurements, rewinds to the checkpoint
before the new stamp, and replays everything in time order up to now. The same idea as asimov-pingpong-balance's
`BallKF`, in 3D and with the bounce in the process model. The Rust `ballistic_tracker` crate is to follow this spec.
"""

from __future__ import annotations

import bisect
import contextlib
import math
from dataclasses import dataclass, field

import numpy as np

G = np.array([0.0, 0.0, -9.81])
_I3 = np.eye(3)


@dataclass(frozen=True)
class Plane:
    point: np.ndarray
    normal: np.ndarray
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    """The surface's velocity along its normal matters for the bounce; the rest is ignored."""


@dataclass
class TrackerConfig:
    drag: float = 0.14
    """Quadratic drag, a = -drag |v| v, 1/m (a 2.7 g, 40 mm ball; asimov's value)."""
    restitution: float = 0.85
    contact_offset: float = 0.028
    """Ball centre above the plane point at contact: blade half thickness plus the ball radius, m."""
    contact_time: float = 0.01
    """How long the ball stays on the rubber during a bounce, s: the rebound is delayed by this much. The scene's
    blade spring (stiffness k per unit mass) gives pi / sqrt(k), 10 ms at k = 1e5; measure it on the real paddle."""
    accel_noise: float = 4.0
    """Process noise: unmodelled acceleration, m/s^2 (spin, drag error, the servo's blade motion)."""
    bounce_pos_noise: float = 0.005
    bounce_vel_noise: float = 0.3
    """Covariance added at a bounce, m and m/s: the paddle's speed at the instant of contact is only known to a
    tick, so the measurements after the bounce must take over quickly."""
    history: float = 0.6
    """How far back a late measurement may reach, s."""
    gate: float = 5.0
    """Reject a measurement whose innovation is more than this many sigmas (of the innovation covariance) away: a
    detector outlier. 0 disables the gate."""
    max_innovation: float = 0.15
    """Reject outright when the innovation is larger than this, m, whatever the covariance says."""
    max_rejections: int = 3
    """After this many rejections in a row the filter has lost the ball (a missed bounce, say): the covariance is
    reset to `relock_pos_sigma` / `relock_vel_sigma` and the next measurement is taken, so it re-locks instead of
    gating out the truth for ever."""
    relock_pos_sigma: float = 0.1
    relock_vel_sigma: float = 2.0
    max_step: float = 1 / 240
    """Longest integration step, s."""


@dataclass
class _Measurement:
    t: float
    kind: str
    a: np.ndarray
    b: np.ndarray
    sigma: float
    depth: float = 0.0
    gated: bool = True


class BallTracker:
    def __init__(self, cfg: TrackerConfig | None = None):
        self.cfg = cfg or TrackerConfig()
        self.t = 0.0
        self.x = np.zeros(6)
        self.P = np.eye(6)
        self.plane: Plane | None = None
        self.bounced = False
        self._dwell = 0.0
        self._pend = 0.0
        """Flight time not yet applied to P (see `_flush`), and the process noise it carries."""
        self._pend_q = (0.0, 0.0, 0.0)
        self._batch: list[_Measurement] | None = None
        self._checkpoints: list[tuple[float, np.ndarray, np.ndarray, float]] = []
        self._measurements: list[_Measurement] = []
        self._planes: list[tuple[float, Plane]] = []
        self._plane_times: list[float] = []
        """The paddle's pose over the history window, so a replay bounces off where the paddle was. Feed it as
        often as the robot knows its joints (every control tick at least; every bus sample is better): the bounce
        model uses the paddle's velocity at the instant of contact."""
        self.rejected = 0
        """Measurements the gate threw out since `reset`."""
        self.relocks = 0
        """Times the filter gave up on its state and re-locked on a measurement."""
        self._consecutive_rejections = 0

    # Initialisation and bookkeeping ----------------------------------------------------------------------------

    def reset(self, t: float, pos: np.ndarray, vel: np.ndarray | None = None, pos_sigma: float = 0.05,
              vel_sigma: float = 1.0) -> None:
        self.t = float(t)
        self.x = np.concatenate([np.asarray(pos, float), np.zeros(3) if vel is None else np.asarray(vel, float)])
        self.P = np.diag([pos_sigma**2] * 3 + [vel_sigma**2] * 3)
        self._pend, self._pend_q = 0.0, (0.0, 0.0, 0.0)
        self.bounced = False
        self.rejected = 0
        self.relocks = 0
        self._consecutive_rejections = 0
        self._dwell = 0.0
        self._checkpoints = [(self.t, self.x.copy(), self.P.copy(), 0.0)]
        self._measurements = []
        self._planes = [(self.t, self.plane)] if self.plane is not None else []
        self._plane_times = [self.t] if self.plane is not None else []

    @property
    def pos(self) -> np.ndarray:
        return self.x[:3]

    @property
    def vel(self) -> np.ndarray:
        return self.x[3:]

    @property
    def last_seen(self) -> float | None:
        """Capture time of the newest camera measurement the filter accepted (the prior does not count), or None."""
        stamps = [m.t for m in self._measurements if m.gated]
        return max(stamps) if stamps else None

    def set_plane(self, plane: Plane, t: float | None = None) -> None:
        """The paddle the ball bounces on, as the robot's forward kinematics knows it at time `t` (default: now).
        Kept for the history window, so a replay bounces off the paddle where it was at the time."""
        self.plane = plane
        t = self.t if t is None else float(t)
        if self._planes and t <= self._plane_times[-1]:
            self._planes[-1] = (t, plane)
            self._plane_times[-1] = t
        else:
            self._planes.append((t, plane))
            self._plane_times.append(t)
        cutoff = t - self.cfg.history
        drop = bisect.bisect_right(self._plane_times, cutoff) - 1
        if drop > 0:
            del self._planes[:drop]
            del self._plane_times[:drop]

    # Process model ----------------------------------------------------------------------------------------------

    def _flush(self) -> None:
        """Apply the free flight since the last covariance update to P in one go.

        The state is integrated step by step (the bounce needs it), but between bounces the covariance only needs
        F(T) and the accumulated process noise, so it is propagated once per segment instead of every step (the
        per-step 6x6 products dominated replay). The noise is the per-step model's, summed: each `max_step` adds
        (accel_noise * dt)^2 of velocity variance, and `_predict_to` carries the sum exactly (per axis: position,
        cross and velocity terms, each step's noise carried through F(dt) before the next is added)."""
        T = self._pend
        if T <= 0.0:
            return
        qpp, qpv, qvv = self._pend_q
        self._pend, self._pend_q = 0.0, (0.0, 0.0, 0.0)
        F = np.eye(6)
        F[:3, 3:] = T * _I3
        Q = np.zeros((6, 6))
        Q[:3, :3] = _I3 * qpp
        Q[:3, 3:] = Q[3:, :3] = _I3 * qpv
        Q[3:, 3:] = _I3 * qvv
        self.P = F @ self.P @ F.T + Q

    def _predict_to(self, t: float) -> None:
        """Integrate the state to `t` in steps of at most `max_step`, bouncing off the paddle where it was.

        The loop runs on Python floats: per step it is a handful of 3-vector operations, for which numpy's call
        overhead was most of the replay cost. The arithmetic is the same, term for term."""
        cfg = self.cfg
        tt = self.t
        if tt < t - 1e-12:
            px, py, pz, vx, vy, vz = self.x.tolist()
            drag, e, off = cfg.drag, cfg.restitution, cfg.contact_offset
            an2 = cfg.accel_noise**2
            gz = float(G[2])
            pend = self._pend
            qpp, qpv, qvv = self._pend_q
            times, planes = self._plane_times, self._planes
            n_planes = len(times)
            i = bisect.bisect_right(times, tt + 1e-12) - 1 if n_planes else -1
            plane = None
            pl = None  # the current plane as floats: point, normal, velocity
            while tt < t - 1e-12:
                dt = min(cfg.max_step, t - tt)
                if n_planes:
                    while i + 1 < n_planes and times[i + 1] <= tt + 1e-12:
                        i += 1
                    cur = planes[max(i, 0)][1]
                else:
                    cur = self.plane
                if cur is not plane:
                    plane = cur
                    pl = None if plane is None else (*plane.point.tolist(), *plane.normal.tolist(),
                                                     *plane.velocity.tolist())
                if self._dwell > 0:
                    # On the rubber: the ball rides with the paddle until the contact time is over, then leaves.
                    self._pend, self._pend_q = pend, (qpp, qpv, qvv)
                    self._flush()
                    pend, qpp, qpv, qvv = 0.0, 0.0, 0.0, 0.0
                    self._dwell -= dt
                    if pl is not None:
                        px, py, pz = px + pl[6] * dt, py + pl[7] * dt, pz + pl[8] * dt
                    self.P[3:, 3:] += _I3 * ((cfg.accel_noise * dt) ** 2)
                    tt += dt
                    continue
                if drag == 0.0:
                    ax, ay, az = 0.0, 0.0, gz
                else:
                    k = drag * math.sqrt(vx * vx + vy * vy + vz * vz)
                    ax, ay, az = -k * vx, -k * vy, gz - k * vz
                h2 = 0.5 * dt * dt
                px, py, pz = px + vx * dt + ax * h2, py + vy * dt + ay * h2, pz + vz * dt + az * h2
                vx, vy, vz = vx + ax * dt, vy + ay * dt, vz + az * dt
                # The pending segment's noise: carried through F(dt), then this step's added (see `_flush`).
                q = an2 * dt * dt
                qpp, qpv, qvv = qpp + 2 * dt * qpv + dt * dt * qvv + q * dt * dt / 4, qpv + dt * qvv + q * dt / 2, qvv + q
                pend += dt
                if pl is not None:
                    nx, ny, nz = pl[3], pl[4], pl[5]
                    height = (px - pl[0]) * nx + (py - pl[1]) * ny + (pz - pl[2]) * nz - off
                    vn = (vx - pl[6]) * nx + (vy - pl[7]) * ny + (vz - pl[8]) * nz
                    if height < 0 and vn < 0:
                        c = (1 + e) * vn
                        vx, vy, vz = vx - c * nx, vy - c * ny, vz - c * nz
                        px, py, pz = px - height * nx, py - height * ny, pz - height * nz
                        self._pend, self._pend_q = pend, (qpp, qpv, qvv)
                        self._flush()
                        pend, qpp, qpv, qvv = 0.0, 0.0, 0.0, 0.0
                        self.P[:3, :3] += _I3 * cfg.bounce_pos_noise**2
                        self.P[3:, 3:] += _I3 * cfg.bounce_vel_noise**2
                        self.bounced = True
                        self._dwell = cfg.contact_time
                tt += dt
            self.x = np.array([px, py, pz, vx, vy, vz])
            self._pend, self._pend_q = pend, (qpp, qpv, qvv)
        self.t = t
        self._flush()

    # Measurements -----------------------------------------------------------------------------------------------

    def _apply(self, m: _Measurement) -> bool:
        """Kalman update; False if the gate rejected the measurement.

        H only touches position, so H P H^T and P H^T are taken from slices of P, and S is inverted directly (it
        is positive definite: R is)."""
        if m.kind == "line":
            d = m.b / math.sqrt(m.b @ m.b)
            Hp = _I3 - np.outer(d, d)  # the components across the line
            z = Hp @ m.a
            R = _I3 * m.sigma**2
        elif m.kind == "depth":
            d = m.b / math.sqrt(m.b @ m.b)
            Hp = d[None, :]
            z = np.array([d @ m.a + m.depth])
            R = np.array([[m.sigma**2]])
        else:
            raise ValueError(m.kind)
        y = z - Hp @ self.x[:3]
        PHt = self.P[:, :3] @ Hp.T
        S = Hp @ PHt[:3] + R
        S_inv = np.linalg.inv(S)
        if m.gated and self.cfg.gate > 0:
            if math.sqrt(y @ y) > self.cfg.max_innovation or float(y @ S_inv @ y) > self.cfg.gate**2 * len(y):
                self.rejected += 1
                self._consecutive_rejections += 1
                if self._consecutive_rejections < self.cfg.max_rejections:
                    return False
                # Lost: forget what we thought we knew and take this one.
                self.relocks += 1
                self._consecutive_rejections = 0
                self.P = np.diag([self.cfg.relock_pos_sigma**2] * 3 + [self.cfg.relock_vel_sigma**2] * 3)
                PHt = self.P[:, :3] @ Hp.T
                S = Hp @ PHt[:3] + R
                S_inv = np.linalg.inv(S)
            else:
                self._consecutive_rejections = 0
        K = PHt @ S_inv
        self.x = self.x + K @ y
        # Joseph form, with K H = [K Hp, 0].
        I_KH = np.eye(6)
        I_KH[:, :3] -= K @ Hp
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        return True

    @contextlib.contextmanager
    def batch(self):
        """Measurements given inside are applied together on exit: one rewind and replay for all of them. Use it
        for one frame's rays (head ray, its range, the wrist ray), which share a capture time; the result is the
        same as giving them one by one, at a third of the cost."""
        self._batch = []
        try:
            yield self
        finally:
            ms, self._batch = self._batch, None
            self._ingest_all(ms)

    def _ingest(self, m: _Measurement) -> None:
        if self._batch is not None:
            self._batch.append(m)
        else:
            self._ingest_all([m])

    def _ingest_all(self, ms: list[_Measurement]) -> None:
        ms = sorted((m for m in ms if m.t >= self.t - self.cfg.history), key=lambda m: m.t)  # older: dropped
        if not ms:
            return
        if ms[0].t >= self.t:
            for m in ms:
                self._predict_to(m.t)
                if self._apply(m):
                    self._measurements.append(m)
                self._checkpoint()
            return
        # Late: rewind to the checkpoint before the earliest stamp and replay.
        idx = max(i for i, c in enumerate(self._checkpoints) if c[0] <= ms[0].t + 1e-12)
        t0, x0, P0, dwell0 = self._checkpoints[idx]
        now = self.t
        self.t, self.x, self.P, self._dwell = t0, x0.copy(), P0.copy(), dwell0
        self._pend, self._pend_q = 0.0, (0.0, 0.0, 0.0)
        later = sorted([mm for mm in self._measurements if mm.t > t0] + ms, key=lambda mm: mm.t)
        self._measurements = [mm for mm in self._measurements if mm.t <= t0]
        self._checkpoints = self._checkpoints[: idx + 1]
        for mm in later:
            self._predict_to(mm.t)
            if self._apply(mm):
                self._measurements.append(mm)
            self._checkpoint()
        self._predict_to(now)
        self._checkpoint()

    def _checkpoint(self) -> None:
        self._checkpoints.append((self.t, self.x.copy(), self.P.copy(), self._dwell))
        cutoff = self.t - self.cfg.history
        while len(self._checkpoints) > 2 and self._checkpoints[1][0] < cutoff:
            self._checkpoints.pop(0)
        self._measurements = [m for m in self._measurements if m.t >= cutoff]

    def update_ray(self, t: float, origin: np.ndarray, direction: np.ndarray, sigma: float) -> None:
        """A camera saw the ball along this world-frame ray at time `t`; `sigma` is the lateral uncertainty, m
        (pixel noise times depth over focal length)."""
        self._ingest(_Measurement(float(t), "line", np.asarray(origin, float), np.asarray(direction, float), sigma))

    def update_line(self, t: float, point: np.ndarray, direction: np.ndarray, sigma: float) -> None:
        """A soft prior: the ball is within `sigma` of this line (the column above the blade centre). Not gated."""
        self._ingest(_Measurement(float(t), "line", np.asarray(point, float), np.asarray(direction, float), sigma,
                                  gated=False))

    def update_depth(self, t: float, origin: np.ndarray, direction: np.ndarray, depth: float, sigma: float) -> None:
        """The ball's distance along a ray (from its apparent radius: depth = f r / r_px)."""
        self._ingest(_Measurement(float(t), "depth", np.asarray(origin, float), np.asarray(direction, float), sigma,
                                  float(depth)))

    # Queries ----------------------------------------------------------------------------------------------------

    def advance(self, t: float) -> None:
        """Bring the estimate to time `t` with no new measurement."""
        if t > self.t:
            self._predict_to(t)
            self._checkpoint()

    def estimate(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Position and velocity at `t` (>= now), by extrapolating a copy; the filter itself is not moved."""
        if t <= self.t:
            return self.pos.copy(), self.vel.copy()
        saved = (self.t, self.x.copy(), self.P.copy(), self._dwell)
        self._predict_to(t)
        out = (self.pos.copy(), self.vel.copy())
        self.t, self.x, self.P, self._dwell = saved
        return out

    def predict_crossing(self, plane: Plane | None = None, horizon: float = 1.0) -> tuple[float, np.ndarray] | None:
        """When and where the ball next reaches contact height over `plane` (default: the one set), by simulating
        a copy forward without a bounce. None if not within `horizon` seconds."""
        plane = plane or self.plane
        if plane is None:
            return None
        cfg = self.cfg
        drag, gz, off, dt = cfg.drag, float(G[2]), cfg.contact_offset, cfg.max_step
        ox, oy, oz = plane.point.tolist()
        nx, ny, nz = plane.normal.tolist()
        px, py, pz, vx, vy, vz = self.x.tolist()
        h2 = 0.5 * dt * dt
        t = 0.0
        h_prev = (px - ox) * nx + (py - oy) * ny + (pz - oz) * nz - off
        while t < horizon:
            k = drag * math.sqrt(vx * vx + vy * vy + vz * vz)
            ax, ay, az = -k * vx, -k * vy, gz - k * vz
            px, py, pz = px + vx * dt + ax * h2, py + vy * dt + ay * h2, pz + vz * dt + az * h2
            vx, vy, vz = vx + ax * dt, vy + ay * dt, vz + az * dt
            t += dt
            h = (px - ox) * nx + (py - oy) * ny + (pz - oz) * nz - off
            if h <= 0 and h_prev > 0 and vx * nx + vy * ny + vz * nz < 0:
                back = dt * (1 - h_prev / (h_prev - h))
                return self.t + t - back, np.array([px - vx * back, py - vy * back, pz - vz * back])
            h_prev = h
        return None
