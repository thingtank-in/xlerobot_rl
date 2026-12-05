"""The ballistic tracker on a synthetic bouncing ball seen by a late, noisy camera."""

import itertools

import numpy as np
import pytest

from xlerobot_rl.perception.ballistic import BallTracker, Plane, TrackerConfig

BLADE = np.array([0.32, 0.138, 1.041])
UP = np.array([0.0, 0.0, 1.0])
E = 0.85
DT = 1 / 480
CAM = np.array([0.0, 0.0, 1.25])
F = 346.0


def truth(T: float, apex: float = 0.08, offset=(0.01, -0.005)) -> tuple[list, Plane]:
    """A ball bouncing on a level blade whose upward speed at contact holds the apex."""
    u = np.sqrt(2 * 9.81 * apex)
    kick = (1 - E) * u
    plane = Plane(BLADE, UP, np.array([0, 0, kick / (1 + E)]))
    p = BLADE + [offset[0], offset[1], 0.028 + apex]
    v = np.zeros(3)
    out, t = [], 0.0
    while t < T:
        a = np.array([0, 0, -9.81]) - 0.14 * np.linalg.norm(v) * v
        p = p + v * DT + 0.5 * a * DT * DT
        v = v + a * DT
        t += DT
        h = (p - BLADE) @ UP - 0.028
        if h < 0 and v[2] < 0:
            v[2] = -E * v[2] + kick
            p[2] -= h
        out.append((t, p.copy(), v.copy()))
    return out, plane


def camera_frame():
    fwd = BLADE - CAM
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, UP)
    right /= np.linalg.norm(right)
    return fwd, right, np.cross(right, fwd)


def ray(point, rng, sigma_px=0.7):
    fwd, right, up = camera_frame()
    d = point - CAM
    depth = d @ fwd
    px = (d @ right) / depth * F + rng.normal(0, sigma_px)
    py = (d @ up) / depth * F + rng.normal(0, sigma_px)
    direction = fwd + right * px / F + up * py / F
    return direction / np.linalg.norm(direction), depth


def run(latency, fps, prior_sigma=0.05, T=3.0, drop=0.0, seed=0):
    rng = np.random.default_rng(seed)
    traj, plane = truth(T)
    tr = BallTracker(TrackerConfig(restitution=E, contact_time=0.0))
    tr.set_plane(plane)
    tr.reset(0.0, BLADE + [0, 0, 0.078], pos_sigma=0.05)
    t, next_cap, pending, errs, vz_errs = 0.0, 0.0, [], [], []
    while t < T - 0.05:
        t = round(t + 1 / 30, 6)
        while next_cap <= t:
            i = min(int(next_cap / DT), len(traj) - 1)
            if rng.uniform() >= drop:
                d, depth = ray(traj[i][1], rng)
                pending.append((next_cap + latency + rng.uniform(-0.01, 0.01), traj[i][0], d, depth))
            next_cap += 1 / fps
        for item in sorted(pending, key=lambda x: x[0]):
            if item[0] <= t:
                tr.update_ray(item[1], CAM, item[2], 0.7 * item[3] / F)
                pending.remove(item)
        tr.advance(t)
        if prior_sigma:
            tr.update_line(t, BLADE, UP, prior_sigma)
        i = min(int(t / DT), len(traj) - 1)
        errs.append(tr.pos - traj[i][1])
        vz_errs.append(tr.vel[2] - traj[i][2][2])
    return np.array(errs[15:]), np.array(vz_errs[15:]), tr, traj


def test_free_fall_without_measurements_follows_gravity():
    tr = BallTracker(TrackerConfig(drag=0.0))
    tr.reset(0.0, [0, 0, 2.0], [0.5, 0, 0])
    tr.advance(0.5)
    assert np.allclose(tr.pos, [0.25, 0, 2.0 - 0.5 * 9.81 * 0.25], atol=1e-3)
    assert np.allclose(tr.vel, [0.5, 0, -9.81 * 0.5], atol=1e-3)


def test_bounces_off_the_plane_with_restitution():
    tr = BallTracker(TrackerConfig(drag=0.0, restitution=0.8, contact_time=0.0))
    tr.set_plane(Plane(np.zeros(3), UP))
    tr.reset(0.0, [0, 0, 0.028 + 0.2])
    c = tr.predict_crossing()
    assert c is not None and c[0] == pytest.approx(np.sqrt(2 * 0.2 / 9.81), abs=0.005)
    tr.advance(1.0)
    assert tr.bounced and tr.pos[2] > 0.028
    tr.reset(0.0, [0, 0, 0.028 + 0.2])
    tr.advance(np.sqrt(2 * 0.2 / 9.81) + 0.01)
    assert tr.vel[2] == pytest.approx(0.8 * np.sqrt(2 * 9.81 * 0.2), rel=0.05)


@pytest.mark.parametrize("latency,fps,drop,tol", [(0.0, 30.0, 0.0, 0.01), (0.1, 25.0, 0.0, 0.01), (0.16, 18.0, 0.1, 0.015)])
def test_tracks_a_bouncing_ball_from_late_rays_and_the_column_prior(latency, fps, drop, tol):
    errs, vz, _, _ = run(latency, fps, drop=drop)
    norm = np.linalg.norm(errs, axis=1)
    assert np.median(norm) < tol, f"median {np.median(norm):.4f} m"
    assert np.percentile(np.abs(errs[:, 2]), 95) < 3 * tol  # the blind window after a bounce
    assert np.median(np.abs(vz)) < 0.08


def test_monocular_depth_needs_the_prior():
    without, _, _, _ = run(0.0, 30.0, prior_sigma=0.0)
    with_prior, _, _, _ = run(0.0, 30.0, prior_sigma=0.05)
    # Along the ray the ball is only weakly observable (through gravity) from one camera alone.
    assert np.median(np.abs(without[:, 0])) > 2 * np.median(np.abs(with_prior[:, 0]))


def test_late_measurements_match_on_time_delivery():
    traj, plane = truth(1.0)
    results = []
    for latency in (0.0, 0.12):
        rng = np.random.default_rng(1)
        tr = BallTracker(TrackerConfig(restitution=E, contact_time=0.0))
        tr.set_plane(plane)
        tr.reset(0.0, BLADE + [0, 0, 0.078], pos_sigma=0.05)
        t, next_cap, pending = 0.0, 0.0, []
        while t < 0.9:
            t = round(t + 1 / 30, 6)
            while next_cap <= t:
                i = min(int(next_cap / DT), len(traj) - 1)
                d, depth = ray(traj[i][1], rng)
                pending.append((next_cap + latency, traj[i][0], d, depth))
                next_cap += 1 / 25
            for item in sorted(pending, key=lambda x: x[0]):
                if item[0] <= t:
                    tr.update_ray(item[1], CAM, item[2], 0.7 * item[3] / F)
                    pending.remove(item)
            tr.advance(t)
            tr.update_line(t, BLADE, UP, 0.05)
        for item in sorted(pending, key=lambda x: x[0]):  # flush what is still in flight
            tr.update_ray(item[1], CAM, item[2], 0.7 * item[3] / F)
        tr.advance(0.9 + 1 / 30)
        results.append(tr.pos.copy())
    assert np.linalg.norm(results[0] - results[1]) < 0.003


def test_crossing_prediction_from_the_apex_lands_within_two_centimetres():
    rng = np.random.default_rng(0)
    traj, plane = truth(3.0)
    contacts = [t for (t, _, v), (_, _, v2) in itertools.pairwise(traj) if v[2] <= 0 < v2[2]]
    tr = BallTracker(TrackerConfig(restitution=E, contact_time=0.0))
    tr.set_plane(plane)
    tr.reset(0.0, BLADE + [0, 0, 0.078], pos_sigma=0.05)
    t, next_cap, pending, xy_err, t_err = 0.0, 0.0, [], [], []
    while t < 2.9:
        t = round(t + 1 / 30, 6)
        while next_cap <= t:
            i = min(int(next_cap / DT), len(traj) - 1)
            d, depth = ray(traj[i][1], rng)
            pending.append((next_cap + 0.1, traj[i][0], d, depth))
            next_cap += 1 / 25
        for item in sorted(pending, key=lambda x: x[0]):
            if item[0] <= t:
                tr.update_ray(item[1], CAM, item[2], 0.7 * item[3] / F)
                pending.remove(item)
        tr.advance(t)
        tr.update_line(t, BLADE, UP, 0.05)
        i = min(int(t / DT), len(traj) - 1)
        if t > 0.5 and traj[i][2][2] < 0 < traj[max(i - 16, 0)][2][2]:
            c = tr.predict_crossing()
            nxt = [tc for tc in contacts if tc > t]
            if c is not None and nxt:
                ic = min(int(nxt[0] / DT), len(traj) - 1)
                xy_err.append(np.linalg.norm(c[1][:2] - traj[ic][1][:2]))
                t_err.append(abs(c[0] - nxt[0]))
    assert len(xy_err) >= 5
    assert np.median(xy_err) < 0.02 and np.median(t_err) < 0.02


def test_a_batch_gives_the_same_estimate_as_one_by_one():
    """`batch()` rewinds once for a frame's rays; the result must equal applying them one at a time."""
    rng = np.random.default_rng(4)
    trs = []
    for _ in range(2):
        tr = BallTracker(TrackerConfig(max_step=1 / 480))
        tr.set_plane(Plane(BLADE, UP))
        tr.reset(0.0, BLADE + [0, 0, 0.05], np.array([0.05, 0.0, 1.0]))
        trs.append(tr)
    for k in range(1, 40):
        t = k / 30
        stamp = max(t - 0.1, 0.0)
        rays = [rng.normal(size=3) for _ in range(3)]
        for tr in trs:
            tr.advance(t)
        for d in rays:
            trs[0].update_ray(stamp, CAM, d / np.linalg.norm(d), 0.01)
        with trs[1].batch():
            for d in rays:
                trs[1].update_ray(stamp, CAM, d / np.linalg.norm(d), 0.01)
    np.testing.assert_allclose(trs[0].x, trs[1].x, atol=1e-9)
    np.testing.assert_allclose(trs[0].P, trs[1].P, atol=1e-12)
