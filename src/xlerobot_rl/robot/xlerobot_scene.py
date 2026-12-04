"""The whole XLeRobot in MuJoCo: two SO-101 paddle arms, the pan/tilt head with its camera, and white balls.

Built with `MjSpec` from the single SO-101 model (`so101_new_calib_paddle.xml`) attached twice, so the arm, the paddle
and the wrist camera have one definition. The placement of the arm bases and the head chain comes from the MakerMods
XLeRobot URDF (`xlerobot.urdf`, nominal CAD values, not yet measured on the robot: Stage 0 of the plan). The cart is a
visual box only.

    from xlerobot_rl.robot.xlerobot_scene import build_scene
    model = build_scene().compile()

Names: `left_*` and `right_*` for every arm element (`left_shoulder_pan`, `left_blade_center`, `left_wrist` camera),
`head_pan`, `head_tilt`, camera `head`, balls `ball_left` and `ball_right` (one per paddle, each starting above its
blade).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from xlerobot_rl.robot import SO101_PADDLE_XML

ARMS = ("left", "right")
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
"""The five joints a paddle policy drives; the gripper stays closed on the paddle."""

HOME_Q = np.array([0.0, -0.65, 0.15, 0.5, -1.52212])
"""Blade level, centre about (0.415, 0, 0.297) m from the arm base, far from every limit (the balancer's home)."""

# Vertical blade moves are expensive on this arm whatever the pose: with the face normal held level, 3 cm of rise
# costs about 9 deg shoulder, 21 deg elbow and 12 deg wrist here, and no reachable pose does much better, because
# the upper arm is 11 cm and the paddle puts the blade 27 cm beyond the wrist. The balancing home is kept for
# juggling too: it is the pose the real robot runs in and keeps the shoulder nearest upright (heat).

GRIP_ROT_DEG = -90.0
"""Paddle rotation about the tool axis: the real grip, blade edge-on to the wrist camera."""

BALL_RADIUS = 0.020
BALL_MASS = 0.0027
BLADE_HALF_THICKNESS = 0.008

# From xlerobot.urdf (base_link frame: x forward, y left, z up, origin on the floor under the cart).
# The URDF puts each arm base at yaw +90 deg with the SO-101 URDF's forward axis at -y, which is this MJCF's +x:
# no rotation needed here.
ARM_BASE_POS = {"left": (-0.093, 0.138, 0.744), "right": (-0.093, -0.137, 0.744)}
HEAD_PAN_POS = (-0.0675, 0.0, 1.094)
HEAD_TILT_POS = (0.031, 0.0, 0.0545)
HEAD_CAMERA_POS = (0.0355, 0.0195, 0.032)
"""The RGB frame of the head camera in the tilt link, looking along +x at zero tilt."""
HEAD_PAN_RANGE = (-1.6, 1.6)
HEAD_TILT_RANGE = (-0.8, 1.2)
"""Tilt positive = looking down."""


@dataclass
class SceneConfig:
    balls: tuple[str, ...] = ARMS
    """Which paddles get a ball: `("left", "right")`, `("left",)`, or `()`."""
    ball_rgba: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    """White, like the balls on the robot. The balance scene keeps zecice's orange."""
    ball_drop_height: float = 0.15
    """Ball centre above the blade at the start, m."""
    restitution: float = 0.85
    """Target ball/paddle coefficient of restitution. To be measured on the real paddle (Stage 0); 0.85 until then."""
    contact_stiffness: float = 1.0e5
    """Blade contact spring per unit constraint mass (MuJoCo negative solref): about a 10 ms, 6 mm deep contact."""
    head_fovy_deg: float = 55.0
    """Vertical field of view of the head camera. Assumed; the Innomaker head camera is not yet measured."""
    head_resolution: tuple[int, int] = (640, 360)
    wrist_fovy_deg: float = 62.0
    """The balancer's wrist camera model (zecice's fit, not refitted to the Innomaker camera)."""
    wrist_resolution: tuple[int, int] = (640, 480)
    servo_kp: float = 150.0
    """Arm position servo stiffness, N m / rad. The SO-101 file's 998 with kv 2.7 rings at the 3 N m torque cap;
    these placeholders give a well-damped 25 ms response until Stage 0 identifies the STS3215 at P gain 64."""
    servo_kv: float = 2.0
    """Arm servo damping, N m s / rad; with the torque cap it also limits joint speed to about 1.5 rad/s."""
    servo_torque: float = 2.94
    """STS3215 stall torque at 12 V, N m."""
    light_model: bool = False
    """Drop visual-only geometry: faster to load and step, nothing to render."""
    cart: bool = True
    """A visual box for the cart and a column for the head."""
    extra: dict = field(default_factory=dict)


def restitution_to_solref(e: float, stiffness: float = 1.0e5) -> list[float]:
    """Blade `solref` for a target restitution: a direct spring-damper (negative solref, per unit constraint mass).

    e = exp(-pi z / sqrt(1 - z^2)) for damping ratio z = b / (2 sqrt(k)). The default MuJoCo contact (time constant
    4 ms, critically damped) does not rebound, and a low damping ratio at that time constant oscillates faster than the
    2 ms step and explodes. With k = 1e5 the contact lasts about 10 ms and the measured restitution lands within 0.05
    of the target for drops of 5-30 cm (`tests/test_xlerobot_scene.py`). The same trick as asimov-pingpong-balance.
    """
    e = float(np.clip(e, 1e-3, 0.999))
    a = -np.log(e) / np.pi
    zeta = a / np.sqrt(1.0 + a * a)
    return [-float(stiffness), -float(2.0 * zeta * np.sqrt(stiffness))]


def _rot_z(deg: float) -> list[float]:
    h = np.deg2rad(deg) / 2
    return [float(np.cos(h)), 0.0, 0.0, float(np.sin(h))]


def _strip_visuals(spec: mujoco.MjSpec) -> None:
    for g in [g for g in spec.geoms if g.contype == 0 and g.conaffinity == 0 and g.group != 3]:
        spec.delete(g)
    used = {g.meshname for g in spec.geoms if g.meshname}
    for mesh in [x for x in spec.meshes if x.name not in used]:
        spec.delete(mesh)
    for g in spec.geoms:
        g.material = ""
    for mat in list(spec.materials):
        spec.delete(mat)


def build_scene(cfg: SceneConfig | None = None) -> mujoco.MjSpec:
    """The XLeRobot ping-pong scene as an `MjSpec`; call `.compile()` for the model."""
    cfg = cfg or SceneConfig()
    spec = mujoco.MjSpec()
    spec.modelname = "xlerobot_pingpong"
    spec.compiler.degree = False  # a fresh MjSpec defaults to degrees; the SO-101 file and these ranges are radians
    spec.compiler.meshdir = str(SO101_PADDLE_XML.parent / "assets")
    spec.option.timestep = 1.0 / 480.0
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    blade_solref = restitution_to_solref(cfg.restitution, cfg.contact_stiffness)

    # Lights, floor, sky.
    spec.visual.headlight.diffuse[:] = [0.6, 0.6, 0.6]
    spec.visual.headlight.ambient[:] = [0.35, 0.35, 0.35]
    spec.visual.headlight.specular[:] = [0.1, 0.1, 0.1]
    spec.visual.global_.azimuth = 150
    spec.visual.global_.elevation = -20
    spec.worldbody.add_light(pos=[0.5, 0, 3], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.worldbody.add_light(pos=[1.5, 1.0, 2.0], dir=[-0.6, -0.4, -0.7], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                             diffuse=[0.3, 0.3, 0.3])
    if not cfg.light_model:
        spec.add_texture(name="skybox", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                         rgb1=[0.45, 0.55, 0.65], rgb2=[0.1, 0.1, 0.15], width=512, height=3072)
        spec.add_texture(name="groundplane", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         mark=mujoco.mjtMark.mjMARK_EDGE, rgb1=[0.35, 0.33, 0.3], rgb2=[0.25, 0.23, 0.2], markrgb=[0.5, 0.5, 0.5],
                         width=300, height=300)
        mat = spec.add_material(name="groundplane")
        mat.texrepeat[:] = [4, 4]
        mat.texuniform = True
        mat.reflectance = 0.1
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "groundplane"
        spec.add_material(name="cart", rgba=[0.2, 0.2, 0.22, 1])
    floor = spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    if not cfg.light_model:
        floor.material = "groundplane"

    # The cart: visual only, roughly a RASKOG cart with the arm plate on top and a column for the head.
    if cfg.cart and not cfg.light_model:
        z_plate = ARM_BASE_POS["left"][2]
        spec.worldbody.add_geom(name="cart_body", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-0.17, 0, z_plate / 2],
                                size=[0.19, 0.225, z_plate / 2], material="cart", contype=0, conaffinity=0, group=2)
        spec.worldbody.add_geom(name="head_column", type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=[HEAD_PAN_POS[0], 0, (z_plate + HEAD_PAN_POS[2]) / 2],
                                size=[0.02, 0.03, (HEAD_PAN_POS[2] - z_plate) / 2], material="cart", contype=0, conaffinity=0, group=2)

    # Two arms from the one SO-101 model.
    for arm in ARMS:
        child = mujoco.MjSpec.from_file(str(SO101_PADDLE_XML))
        child.body("paddle").quat = _rot_z(GRIP_ROT_DEG)
        blade = child.geom("paddle_blade")
        blade.solref[:] = blade_solref
        blade.priority = 1  # the blade's spring-damper wins over the ball's default contact
        for j in ARM_JOINTS:
            act = child.actuator(j)
            act.gainprm[0] = cfg.servo_kp
            act.biasprm[1] = -cfg.servo_kp
            act.biasprm[2] = -cfg.servo_kv
            act.forcerange[:] = [-cfg.servo_torque, cfg.servo_torque]
        cam = child.camera("wrist")
        cam.fovy = cfg.wrist_fovy_deg
        cam.resolution[:] = cfg.wrist_resolution
        if cfg.light_model:
            _strip_visuals(child)
        frame = spec.worldbody.add_frame(pos=list(ARM_BASE_POS[arm]))
        frame.attach_body(child.body("base"), prefix=f"{arm}_")

    # The head: pan about z, tilt about y (positive looks down), camera looking along +x of the tilt link.
    pan = spec.worldbody.add_body(name="head_pan", pos=list(HEAD_PAN_POS))
    pan.add_joint(name="head_pan", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], range=list(HEAD_PAN_RANGE),
                  damping=0.6, armature=0.028, frictionloss=0.052)
    pan.mass = 0.08
    pan.ipos[:] = [0, 0, 0.02]
    pan.inertia[:] = [2e-5, 2e-5, 2e-5]
    pan.explicitinertial = True
    if not cfg.light_model:
        pan.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, 0.025], pos=[0, 0, 0.025], rgba=[0.1, 0.1, 0.1, 1],
                     contype=0, conaffinity=0, group=2)
    tilt = pan.add_body(name="head_tilt", pos=list(HEAD_TILT_POS))
    tilt.add_joint(name="head_tilt", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], range=list(HEAD_TILT_RANGE),
                   damping=0.6, armature=0.028, frictionloss=0.052)
    tilt.mass = 0.08
    tilt.ipos[:] = [0.02, 0, 0.02]
    tilt.inertia[:] = [2e-5, 2e-5, 2e-5]
    tilt.explicitinertial = True
    if not cfg.light_model:
        tilt.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.045, 0.02], pos=[0.02, 0, 0.03], rgba=[0.93, 0.93, 0.93, 1],
                      contype=0, conaffinity=0, group=2)
        tilt.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.008, 0.006], pos=list(HEAD_CAMERA_POS),
                      quat=[0.707107, 0, 0.707107, 0], rgba=[0.05, 0.05, 0.05, 1], contype=0, conaffinity=0, group=2)
    # MuJoCo cameras look along their -z with +y up: x = (0,-1,0), y = (0,0,1) puts -z on +x of the link.
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float).ravel())
    head_cam = tilt.add_camera(name="head", pos=list(HEAD_CAMERA_POS), fovy=cfg.head_fovy_deg, quat=list(quat))
    head_cam.resolution[:] = cfg.head_resolution
    for j, kp in (("head_pan", 998.22), ("head_tilt", 998.22)):
        a = spec.add_actuator(name=j, target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gainprm[0] = kp
        a.biasprm[:3] = [0, -kp, -2.731]
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.ctrlrange[:] = HEAD_PAN_RANGE if j == "head_pan" else HEAD_TILT_RANGE
        a.forcerange[:] = [-3.35, 3.35]

    # One ball per paddle, parked above where its blade will be at home; `reset_scene` places it exactly.
    for arm in cfg.balls:
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        x, y, z = ARM_BASE_POS[arm]
        body = spec.worldbody.add_body(name=f"ball_{arm}", pos=[x + 0.415, y, z + 0.297 + cfg.ball_drop_height])
        body.add_freejoint(name=f"ball_{arm}")
        body.mass = BALL_MASS
        body.ipos[:] = [0, 0, 0]  # MjSpec leaves ipos unset (NaN); hollow shell I = 2/3 m r^2
        body.inertia[:] = [2.0 / 3.0 * BALL_MASS * BALL_RADIUS**2] * 3
        body.explicitinertial = True
        body.add_geom(name=f"ball_{arm}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_RADIUS, 0, 0], rgba=list(cfg.ball_rgba),
                      condim=4, friction=[0.6, 0.005, 0.0001], solref=[0.004, 1])
        body.add_site(name=f"ball_{arm}", size=[0.003, 0, 0], rgba=[0, 0, 0, 0], group=3)
    return spec


def save_xml(path: str | Path, cfg: SceneConfig | None = None) -> Path:
    """Write the scene as one MJCF next to the SO-101 meshes, for `python -m mujoco.viewer --mjcf <path>`."""
    path = Path(path)
    path.write_text(build_scene(cfg).to_xml())
    return path


def arm_actuator_ids(model: mujoco.MjModel, arm: str) -> np.ndarray:
    return np.array([model.actuator(f"{arm}_{j}").id for j in ARM_JOINTS])


def arm_joint_qpos_adr(model: mujoco.MjModel, arm: str) -> np.ndarray:
    return np.array([model.joint(f"{arm}_{j}").qposadr[0] for j in ARM_JOINTS])


def arm_joint_dof_adr(model: mujoco.MjModel, arm: str) -> np.ndarray:
    return np.array([model.joint(f"{arm}_{j}").dofadr[0] for j in ARM_JOINTS])


def home_pose() -> np.ndarray:
    """The home joint vector with the wrist roll compensating the paddle's grip rotation (blade level)."""
    q = HOME_Q.copy()
    q[4] -= np.deg2rad(GRIP_ROT_DEG)
    return q


def reset_scene(model: mujoco.MjModel, data: mujoco.MjData, cfg: SceneConfig | None = None,
                rng: np.random.Generator | None = None, q_jitter: float = 0.0) -> None:
    """Both arms at home, head level, each ball resting still above the centre of its blade."""
    cfg = cfg or SceneConfig()
    mujoco.mj_resetData(model, data)
    home = home_pose()
    for arm in ARMS:
        q = home + (rng.uniform(-q_jitter, q_jitter, 5) if rng is not None and q_jitter else 0.0)
        data.qpos[arm_joint_qpos_adr(model, arm)] = q
        data.ctrl[arm_actuator_ids(model, arm)] = q
        data.ctrl[model.actuator(f"{arm}_gripper").id] = 0.0
    mujoco.mj_forward(model, data)
    for arm in cfg.balls:
        c = data.site(f"{arm}_blade_center").xpos
        n = data.site(f"{arm}_blade_center").xmat.reshape(3, 3)[:, 2]
        j = model.joint(f"ball_{arm}")
        adr = j.qposadr[0]
        data.qpos[adr : adr + 3] = c + n * (BLADE_HALF_THICKNESS + BALL_RADIUS + cfg.ball_drop_height)
        data.qpos[adr + 3 : adr + 7] = [1, 0, 0, 0]
        data.qvel[j.dofadr[0] : j.dofadr[0] + 6] = 0
    mujoco.mj_forward(model, data)
