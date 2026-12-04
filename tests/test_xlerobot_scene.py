"""The two-arm XLeRobot scene: it builds, the balls bounce as configured, the IK and the projection work."""

import mujoco
import numpy as np
import pytest

from xlerobot_rl.robot.xlerobot_scene import (
    ARMS,
    BALL_RADIUS,
    BASE_JOINTS,
    BLADE_HALF_THICKNESS,
    SceneConfig,
    arm_actuator_ids,
    arm_joint_qpos_adr,
    base_actuator_ids,
    base_pose,
    build_scene,
    drive_base,
    reset_scene,
    restitution_to_solref,
)
from xlerobot_rl.sim.camera import Pinhole
from xlerobot_rl.sim.ik import PaddleIk


@pytest.fixture(scope="module")
def model():
    return build_scene(SceneConfig(light_model=True)).compile()


def test_scene_has_both_arms_head_cameras_and_balls(model):
    names = {model.actuator(i).name for i in range(model.nu)}
    assert {f"{a}_{j}" for a in ARMS for j in ("shoulder_pan", "elbow_flex", "gripper")} <= names
    assert {"head_pan", "head_tilt", "base_vx", "base_vy", "base_wz"} <= names and model.nu == 17
    assert {model.joint(j).name for j in range(model.njnt)} >= set(BASE_JOINTS)
    assert {model.camera(i).name for i in range(model.ncam)} == {"head", "left_wrist", "right_wrist"}
    for a in ARMS:
        model.site(f"{a}_blade_center")
        model.body(f"ball_{a}")
    assert model.opt.timestep == pytest.approx(1 / 480)


def test_full_model_compiles_with_visuals():
    m = build_scene().compile()
    assert m.nmesh > 0 and m.ntex >= 2
    for name in ("makermods_base_light", "makermods_head_pan_dark", "makermods_head_tilt_light"):
        m.mesh(name)
    # The whole robot weighs about 12 kg, not the URDF's 79.
    assert 9 < m.body_mass.sum() < 14


def test_fixed_base_has_no_base_joints():
    m = build_scene(SceneConfig(light_model=True, base="fixed")).compile()
    assert m.nu == 14 and base_actuator_ids(m).size == 0
    assert np.all(base_pose(m, mujoco.MjData(m)) == 0)
    with pytest.raises(ValueError):
        build_scene(SceneConfig(base="wheels"))


def test_base_drives_in_its_own_frame_and_holds_when_stopped():
    cfg = SceneConfig(light_model=True, balls=())
    m = build_scene(cfg).compile()
    d = mujoco.MjData(m)
    reset_scene(m, d, cfg)
    for _ in range(480):
        mujoco.mj_step(m, d)
    assert np.allclose(base_pose(m, d), 0, atol=1e-3), "the arms' reaction forces must not creep the base"
    drive_base(m, d, 0.0, 0.0, np.pi / 2)
    for _ in range(480):
        mujoco.mj_step(m, d)
    yaw = base_pose(m, d)[2]
    assert 1.2 < yaw < 1.6
    blade_before = d.site("left_blade_center").xpos.copy()
    drive_base(m, d, 0.3, 0.0, 0.0)  # forward in the base frame: world +y after the quarter turn
    for _ in range(480):
        mujoco.mj_step(m, d)
    x, y, _ = base_pose(m, d)
    assert abs(x) < 0.08 and 0.2 < y < 0.32, base_pose(m, d)
    moved = d.site("left_blade_center").xpos - blade_before
    assert moved[1] == pytest.approx(y, abs=0.02), "the arms ride on the base"
    drive_base(m, d, 0.0, 0.0, 0.0)
    for _ in range(240):
        mujoco.mj_step(m, d)
    assert np.allclose(base_pose(m, d)[:2], [x, y], atol=0.02)


def test_home_is_level_and_balls_rest_on_their_blades():
    cfg = SceneConfig(light_model=True, ball_drop_height=0.02)
    m = build_scene(cfg).compile()
    d = mujoco.MjData(m)
    reset_scene(m, d, cfg)
    for a in ARMS:
        n = d.site(f"{a}_blade_center").xmat.reshape(3, 3)[:, 2]
        assert n[2] > 0.999
    for _ in range(480):
        mujoco.mj_step(m, d)
    for a in ARMS:
        c = d.site(f"{a}_blade_center").xpos
        b = d.body(f"ball_{a}").xpos
        assert b[2] - c[2] == pytest.approx(BLADE_HALF_THICKNESS + BALL_RADIUS, abs=0.003)
        # The servos sag a few millimetres under the paddle, so a free ball rolls slowly; it must still be on.
        assert np.linalg.norm(b[:2] - c[:2]) < 0.05


@pytest.mark.parametrize("e", [0.85, 0.7])
def test_restitution_matches_config(e):
    cfg = SceneConfig(light_model=True, restitution=e, ball_drop_height=0.2)
    m = build_scene(cfg).compile()
    d = mujoco.MjData(m)
    reset_scene(m, d, cfg)
    adr = m.joint("ball_left").dofadr[0]
    apex, prev_v = [], 0.0
    for _ in range(480 * 3):
        mujoco.mj_step(m, d)
        v = d.qvel[adr + 2]
        if prev_v > 0 and v <= 0:
            apex.append(d.body("ball_left").xpos[2])
        prev_v = v
        if len(apex) == 2:
            break
    rest = d.site("left_blade_center").xpos[2] + BLADE_HALF_THICKNESS + BALL_RADIUS
    measured = np.sqrt((apex[1] - rest) / (apex[0] - rest))
    assert measured == pytest.approx(e, abs=0.08), f"solref {restitution_to_solref(e)} gave e={measured:.3f}"


def test_paddle_ik_reaches_targets(model):
    d = mujoco.MjData(model)
    reset_scene(model, d)
    for a in ARMS:
        ik = PaddleIk(model, a)
        q0 = d.qpos[arm_joint_qpos_adr(model, a)].copy()
        p0, n0 = ik.blade(q0)
        assert n0[2] > 0.999
        for dp, dn in (([0, 0, 0.02], [0, 0, 1]), ([0.01, -0.01, 0.0], [0.1, 0.05, 1]), ([0, 0.02, -0.02], [-0.1, 0, 1])):
            q = ik.solve(q0, p0 + dp, dn, iters=6)
            p, n = ik.blade(q)
            dn = np.asarray(dn, float) / np.linalg.norm(dn)
            assert np.linalg.norm(p - (p0 + dp)) < 0.001
            assert np.degrees(np.arccos(np.clip(n @ dn, -1, 1))) < 0.5
            assert np.all(q >= ik.lo) and np.all(q <= ik.hi)


def test_head_camera_sees_both_blades_when_tilted_down(model):
    d = mujoco.MjData(model)
    reset_scene(model, d)
    d.ctrl[model.actuator("head_tilt").id] = 0.45
    for _ in range(240):
        mujoco.mj_step(model, d)
    cam = Pinhole.from_model(model, "head")
    assert (cam.width, cam.height) == (640, 360)
    for a in ARMS:
        u, v, depth = cam.project(d, d.site(f"{a}_blade_center").xpos)
        assert 0.2 < depth < 0.6 and abs(u) < 0.8 and abs(v) < 0.8
        assert cam.in_view(d, d.body(f"ball_{a}").xpos)
    # The left blade is on the image's left: camera +y is world +y when looking along +x.
    assert cam.project(d, d.site("left_blade_center").xpos)[0] < cam.project(d, d.site("right_blade_center").xpos)[0]
    assert not cam.in_view(d, d.cam_xpos[cam.cam_id] - np.array([1.0, 0, 0])), "behind the camera"


def test_wrist_camera_sees_a_resting_ball_right_of_the_blade_line(model):
    d = mujoco.MjData(model)
    reset_scene(model, d)
    for a in ARMS:
        cam = Pinhole.from_model(model, f"{a}_wrist")
        site = d.site(f"{a}_blade_center")
        resting = site.xpos + site.xmat.reshape(3, 3)[:, 2] * (BLADE_HALF_THICKNESS + BALL_RADIUS)
        u, _, depth = cam.project(d, resting)
        assert 0.15 < u < 0.6 and depth > 0.1, "the balancer's camera model: ball on the image-right side"


def test_actuator_ids_follow_joint_order(model):
    for a in ARMS:
        ids = arm_actuator_ids(model, a)
        assert model.actuator(int(ids[0])).name == f"{a}_shoulder_pan"
        assert model.actuator(int(ids[-1])).name == f"{a}_wrist_roll"
