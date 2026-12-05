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

    def _plane_at(self, t: float) -> Plane | None:
        if not self._planes:
            return self.plane
        i = bisect.bisect_right(self._plane_times, t + 1e-12) - 1
        return self._planes[max(i, 0)][1]

    # Process model ----------------------------------------------------------------------------------------------

    def _accel(self, v: np.ndarray) -> np.ndarray:
        if self.cfg.drag == 0.0:
            return G
        return G - self.cfg.drag * np.sqrt(v @ v) * v

    def _flush(self) -> None:
        """Apply the free flight since the last covariance update to P in one go.

        The state is integrated step by step (the bounce needs it), but between bounces the covariance only needs
        F(T) and the accumulated process noise, so it is propagated once per segment instead of every step (the
        per-step 6x6 products dominated replay). The noise is the per-step model's, summed: each `max_step` adds
        (accel_noise * dt)^2 of velocity variance, and the sum is carried exactly (`_accumulate`)."""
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

    def _accumulate(self, dt: float) -> None:
        """Add one step to the pending segment: the noise so far is carried through F(dt), then this step's added,
        the same sum the per-step update computes (per axis: position, cross and velocity terms)."""
        qpp, qpv, qvv = self._pend_q
        q = (self.cfg.accel_noise * dt) ** 2
        self._pend_q = (qpp + 2 * dt * qpv + dt * dt * qvv + q * dt * dt / 4, qpv + dt * qvv + q * dt / 2, qvv + q)
        self._pend += dt

    def _step(self, dt: float) -> None:
        plane = self._plane_at(self.t)
        p, v = self.x[:3], self.x[3:]
        if self._dwell > 0:
            # On the rubber: the ball rides with the paddle until the contact time is over, then leaves.
            self._flush()
            self._dwell -= dt
            self.x[:3] = p + (plane.velocity if plane is not None else 0.0) * dt
            self.P[3:, 3:] += _I3 * (self.cfg.accel_noise * dt) ** 2
            return
        a = self._accel(v)
        p_new = p + v * dt + 0.5 * a * dt * dt
        v_new = v + a * dt
        self._accumulate(dt)
        if plane is not None:
            n = plane.normal
            height = (p_new - plane.point) @ n - self.cfg.contact_offset
            approaching = (v_new - plane.velocity) @ n < 0
            if height < 0 and approaching:
                vn = (v_new - plane.velocity) @ n
                v_new = v_new - (1 + self.cfg.restitution) * vn * n
                p_new = p_new - height * n
                self._flush()
                self.P[:3, :3] += _I3 * self.cfg.bounce_pos_noise**2
                self.P[3:, 3:] += _I3 * self.cfg.bounce_vel_noise**2
                self.bounced = True
                self._dwell = self.cfg.contact_time
        self.x = np.concatenate([p_new, v_new])

    def _predict_to(self, t: float) -> None:
        while self.t < t - 1e-12:
            dt = min(self.cfg.max_step, t - self.t)
            self._step(dt)
            self.t += dt
        self.t = t
        self._flush()

    # Measurements -----------------------------------------------------------------------------------------------

    def _apply(self, m: _Measurement) -> bool:
        """Kalman update; False if the gate rejected the measurement."""
        if m.kind == "line":
            d = m.b / np.linalg.norm(m.b)
            Pp = np.eye(3) - np.outer(d, d)  # the components across the line
            H = np.zeros((3, 6))
            H[:, :3] = Pp
            z = Pp @ m.a
            R = np.eye(3) * m.sigma**2
        elif m.kind == "depth":
            d = m.b / np.linalg.norm(m.b)
            H = np.zeros((1, 6))
            H[0, :3] = d
            z = np.array([d @ m.a + m.depth])
            R = np.array([[m.sigma**2]])
        else:
            raise ValueError(m.kind)
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        S_inv = np.linalg.pinv(S)
        if m.gated and self.cfg.gate > 0:
            if np.linalg.norm(y) > self.cfg.max_innovation or float(y @ S_inv @ y) > self.cfg.gate**2 * len(y):
                self.rejected += 1
                self._consecutive_rejections += 1
                if self._consecutive_rejections < self.cfg.max_rejections:
                    return False
                # Lost: forget what we thought we knew and take this one.
                self.relocks += 1
                self._consecutive_rejections = 0
                self.P = np.diag([self.cfg.relock_pos_sigma**2] * 3 + [self.cfg.relock_vel_sigma**2] * 3)
                S = H @ self.P @ H.T + R
                S_inv = np.linalg.pinv(S)
            else:
                self._consecutive_rejections = 0
        K = self.P @ H.T @ S_inv
        self.x = self.x + K @ y
        I_KH = np.eye(6) - K @ H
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
        n = plane.normal
        t, p, v = 0.0, self.pos.copy(), self.vel.copy()
        dt = self.cfg.max_step
        h_prev = (p - plane.point) @ n - self.cfg.contact_offset
        while t < horizon:
            a = self._accel(v)
            p = p + v * dt + 0.5 * a * dt * dt
            v = v + a * dt
            t += dt
            h = (p - plane.point) @ n - self.cfg.contact_offset
            if h <= 0 and h_prev > 0 and (v @ n) < 0:
                frac = h_prev / (h_prev - h)
                return self.t + t - dt * (1 - frac), p - v * dt * (1 - frac)
            h_prev = h
        return None
