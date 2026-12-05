# The sim-to-real recipe

As of 2026-12-04. Recommendation: **adopt the parts, not the stack, and stay on CPU MuJoCo until the sample count
says otherwise.**

- Copy **microduck's runtime pattern** (in xlerobot_rust): one process owns the bus, a safety layer has the final say.
- Train with **plain multiprocess PPO on MuJoCo 3.17**, the recipe zecice's balancer and
  [asimov-pingpong-balance](https://huggingface.co/cetiennec/asimov-pingpong-balance) both use: Asimov's head-camera
  balancer trains in about an hour on 32 CPU cores. Take from microduck_rl the parts that matter on any simulator: an
  identified actuator model, backlash, ONNX export with the normalizer baked in. Measured here (2026-12-05,
  `xlerobot_rl.rl`): the juggle residual policy, with the tracker in the loop and everything randomised, trains in
  27 min on a 16-thread laptop (4.8 M arm-steps at about 3000 per second, 14 sim workers, the trainer on 2 threads).
  The rollout, not the update, is the cost, and in the rollout the tracker, not MuJoCo: the tracker's replay was
  made 2x cheaper (one covariance update per flight segment, one replay per frame), then its integration loop moved
  to plain floats and its update dropped `pinv`, for 1.7x more on the env step (same output to 1e-13). After that
  MuJoCo's `mj_step` is 19 % of an env step, so a GPU simulator (MuJoCo Warp, MJX) would only pay with the
  tracker, mirror law and IK ported to batched GPU code too; it is not worth it while training plateaus before
  it runs out of samples.
- Use **microduck-playground** as the worked example of taking a recipe to new tasks: task-package layout, BAM friction
  randomization, the ONNX policy contract, cloud training on Hugging Face Jobs.
- Keep the GPU frameworks (**MuJoCo Playground**, **mjlab**; MuJoCo Warp + rsl_rl + PyTorch, MuJoCo 4.x) as the option
  if juggling or passing needs far more samples than balancing did. Playground has an SO-101 with system identification;
  mjlab has the larger community. Either is a branch with its own pins.
- Use MuJoCo's built-in `mujoco.batch` for fast CPU work that stays on MuJoCo 3.17: a quick balancer retrain, batched
  planning baselines, GPU-vs-CPU physics checks.

## Prior work

| Project | What it is | Fit |
|---|---|---|
| [microduck_rl](https://github.com/pollen-robotics/microduck_rl) | mjlab + rsl_rl, 4096 envs, BAM actuator model, backlash as a passive hinge, ONNX export. Code Apache-2.0, meshes CC BY-NC-SA. | High: the recipe and tooling. |
| [microduck-playground](https://github.com/Vottivott/microduck-playground) | Continuation of microduck_rl with ten new tasks, an ONNX contract module, HF Jobs training. | Medium-high: the pattern for adding tasks; a ball-balance task to compare with. |
| [asimov-pingpong-balance](https://huggingface.co/cetiennec/asimov-pingpong-balance) | A white ping-pong ball balanced on a red-rubber paddle by a 1.2 m biped, **from the head camera only**: classical detector (red rubber mask, white blob inside it, ray to the blade plane), a Kalman filter that replays each frame at its capture time (about 105 ms late, 18-30 fps, outliers and drops randomised), CPU PPO (about 1 h on 32 cores), 40-value observation, 5 joint deltas at 50 Hz, a bounce stage with restitution 0.87 through a direct spring-damper contact, an MPC baseline. MIT. | High: proves the head-camera route for a white ball, and that CPU training is enough for balancing. Its contact and detector are copied here. |
| [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) | PyTorch on MuJoCo Warp with rsl_rl. Has an SO-101: hardware setup, teleop, `mujoco.sysid` task, `SO101PickCubeVision`, a sim/real deploy script. `mujoco[sysid]>=4.0.0`. | High: the only framework with an SO-101, a wrist camera, sysid and a real deploy path. |
| [mjlab](https://github.com/mujocolab/mjlab) | Isaac Lab-style manager API on MuJoCo Warp. `mujoco-warp~=4.0.1`, `rsl-rl-lib` pinned by mjlab itself. No arm tasks. | High: the base of microduck_rl. An SO-101 has to be added. |
| [BAM](https://bam.readthedocs.io/) | Identified actuator models; ships an STS3215. `pip install better-actuator-models`, Python <3.13. | Start from it; check against our step responses at kp 64 with the paddle. |
| `mujoco.batch` | Batched CPU simulation built into MuJoCo 3.17. | Medium: CPU speedup on the current physics; no rendering. |

## The XLeRobot scene

`xlerobot_rl.robot.xlerobot_scene.build_scene()` assembles the whole robot with `MjSpec`: the MakerMods base on a
planar joint, both paddle arms from the one SO-101 file (`left_*`, `right_*`), the pan/tilt head with its camera, a
white ball per paddle. Facts baked in, and their status:

| Fact | Value | Source |
|---|---|---|
| Base geometry | IKEA cart, omniwheel plate, neck, arm mounts, head shells (`robot/xlerobot/meshes`, decimated from 18 MB to 5.6 MB by `scripts/decimate_makermods.py`) | [MakerMods XLeRobot](https://github.com/MakerMods/XLeRobot) URDF, Apache-2.0 |
| Base motion | planar: `base_x`, `base_y` slides and `base_yaw`, velocity actuators `base_vx`, `base_vy`, `base_wz` (1 m/s, 2 rad/s, 80 N, kv 200), dry friction 5 N standing in for stalled wheels; `drive_base()` takes the runtime's (vx, vy, wz) in the base frame | wheels not modelled as joints; gains are placeholders |
| Masses | base 8 kg, head 0.27 kg, arms from the SO-101 file: about 10 kg in all | the URDF's 79 kg is a CAD artefact; the real robot is about 12 kg |
| Arm bases | (-0.093, +0.138, 0.744) and (-0.093, -0.137, 0.744) m, arms along +x | MakerMods XLeRobot URDF (CAD, not measured; one build measured its mounts 12 cm higher) |
| Head camera | pan at (-0.0675, 0, 1.094), tilt +(0.031, 0, 0.0545) about y, camera +(0.0355, 0.0195, 0.032) looking +x | URDF |
| Head camera FOV | fovy 55 deg, 640x360 | assumed; measure (Stage 0) |
| Wrist camera | fovy 62 deg, 640x480 | zecice's fit |
| Ball on paddle restitution | 0.85 via `restitution_to_solref` (direct spring-damper, k = 1e5) | assumed; measure (Stage 0) |
| Arm servos | kp 150 N m/rad, kv 2 N m s/rad, 2.94 N m cap | placeholder; the file's kp 998 rings at the torque cap. Identify (Stage 0) |

Vertical blade moves are expensive on this arm: with the face normal held level, 3 cm of rise costs about 20 deg of
elbow, because the upper arm is 11 cm and the paddle puts the blade 27 cm beyond the wrist. Fast vertical work is done
with the wrist (1 cm per 2 deg of pitch), as the juggle baseline in xlerobot_playground does.

## Ball perception

The head camera's view runs along the arms, so one camera fixes where the ball is across the arm and how high it
is, but hardly how far out along the arm it is, and that is the direction the paddle has to steer. `BallTracker`
takes rays from any camera at their capture time (70-160 ms late on a robot), plus the ball's apparent radius as a
coarse range and a weak prior that it stays near the column above its blade centre; the wrist camera's ray, about
30 deg off the head's, is what makes the depth firm. The bounce is in the process model with the paddle's pose and
velocity at the instant of contact (fed every physics step in sim; every bus sample on the robot), and the contact
itself lasts pi / sqrt(k) (10 ms for the blade spring here), which matters: an instantaneous bounce puts the ball
1.5 cm ahead right after impact. In the playground's juggle sim with the full noise model (18-30 fps, 70-160 ms,
drops, outliers) the estimate is within about 0.5 cm (median) of the truth and the predicted landing within about
0.5 cm; the post-bounce window, before the first frames of the new flight arrive, is where the error lives.
Measured on the robot at Stage 0: the head camera's frame rate, latency and field of view; the detector's HSV
thresholds on real frames.

## Pins

The base package pins `mujoco==3.17.0`, the physics the balancer was validated on. Both GPU frameworks need MuJoCo 4.x,
so they cannot share this lock file; a spike would add one of them on a branch with its own pins:

- Playground: `playground>=1.0.1`, `warp-lang` 1.18, `mujoco_warp` from its git branch, Python 3.12-3.13.
- mjlab: `mjlab` 1.6.x (it pins `rsl-rl-lib` and `mujoco-warp` itself), `torch>=2.14`.
- Either: `better-actuator-models` from Rhoban's `mjlab_frictionloss` branch while the mjlab API is not on main; it pins
  `protobuf<4` and a broken `zmq` stub that need uv overrides (see microduck_rl's `pyproject.toml` for the exact lines).

Re-validate the current weights on MuJoCo 4.x before comparing them with anything new.

## What each stage must reproduce in sim

| Stage | Sim pass |
|---|---|
| 1. Platform | Balance env ported with the same observation, action, latency (0-4 frames), servo randomization and ball noise. At least 97.5 % success at 10 s; 113/120 with the camera pipeline; the same result with the Rust runtime on the sim backend. Identified STS3215 model and per-joint backlash from Stage 0 added. ONNX export with contract. |
| 2. Head camera | XLeRobot scene with both arms and the head camera on pan/tilt (real FOV, fps, latency). 3D error under 1 cm at rest; landing prediction under 2 cm for drops and tosses. |
| 3. Catch | Bounce height within 10 % of measured restitution. Rule-based catcher, then RL. 9 of 10 drops from 30 cm end balanced. Balancer retrained with a wider start range for the handover. |
| 4. Juggle | Mirror-law baseline, then RL. 50 bounces in a row with latency and servo randomization on. |
| 5. Pass | One-way pass then catch; pass and return; continuous rally. 30 passes in a row. |

## Costs and caveats

- Porting the balance env is real work: rewards, resets, randomization and the camera pipeline rewritten in the framework's
  style. Keep the current env until the port reproduces its numbers.
- Calibration mapping: rustypot works in radians on raw registers; the runtime applies the LeRobot calibration so poses and
  home files stay the same. `xlerobot_constants.raw_to_deg` is the same formula.
- Ball and paddle contacts in MuJoCo Warp need a check against CPU MuJoCo and the real ball before they are trusted.
- Licence: do not copy microduck_rl's meshes or microduck-playground's hardware files (CC BY-NC-SA). Code from both is
  Apache-2.0.
- Most microduck-playground tasks are sim-only per its README: use it for code patterns, not as proof a task transfers.
