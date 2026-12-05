# XLeRobot RL

RL training environments for [XLeRobot](https://github.com/Vector-Wangel/XLeRobot), two SO-101 arms with Feetech STS3215
servos, and the sim-to-real recipe that gets a policy from MuJoCo onto the robot. Policies are trained here, exported to
ONNX with a contract file, and run on the robot by the runtime in
**[xlerobot_rust](https://github.com/thingtank-in/xlerobot_rust)**. Tasks beyond the balancer, experiments and hardware
add-ons live in **[xlerobot_playground](https://github.com/thingtank-in/xlerobot_playground)**.

[![CI](https://github.com/thingtank-in/xlerobot_rl/actions/workflows/ci.yml/badge.svg)](https://github.com/thingtank-in/xlerobot_rl/actions/workflows/ci.yml)

The layout follows [microduck_rl](https://github.com/pollen-robotics/microduck_rl): one package, one cfg module per task,
an identified actuator model with domain randomization and backlash, ONNX export with the normalizer baked in, and a
`mjlab.tasks` entry point so other packages add tasks without touching this one.

## Status

**Stage 0: scaffolding, plus the XLeRobot scene.** The package installs, the SO-101 scene loads, the whole-robot scene
(both paddle arms, pan/tilt head camera, white balls) builds from it, the policy contract round-trips with the Rust
runtime's, and the task registry is empty. The balancer that works on the robot today is Python and PyTorch in
[xlerobot-pingpong-balance](https://github.com/PrinceP/xlerobot-pingpong-balance) (both arms, 4 minutes, pretrained
weights from [zecice](https://github.com/zecice/so101-pingpong-balance)). Porting it to a GPU framework and reproducing its
numbers is Stage 1: [docs/sim2real.md](docs/sim2real.md).

## Quickstart

Needs [uv](https://docs.astral.sh/uv/). CPU only: the trainer is multiprocess PPO on MuJoCo 3.17.

```bash
git clone https://github.com/thingtank-in/xlerobot_rl
cd xlerobot_rl
uv sync
uv run list-envs        # the task registry (empty until Stage 1)
uv run pytest           # scene loads, contract round-trips, tracker, exporter, vector env

uv sync --extra train   # the CPU build of torch, for training
uv run --extra train xlerobot-train --env xlerobot_rl.rl.toy_env:make_env --name toy --iters 30   # a smoke test
```

Tasks train with `xlerobot-train --env module:function`; the juggle policy's recipe is in xlerobot_playground.

## Tasks

| Task id | Status | Stage | Description |
|---|---|---|---|
| `XLeRobot-Balance` | planned | 1 | Balance a ping-pong ball on a paddle with the wrist camera. Port of the working balancer; must reproduce 97.5 % at 10 s in sim and 4 min on the robot. |
| `XLeRobot-Catch` | planned | 3 | In [xlerobot_playground](https://github.com/thingtank-in/xlerobot_playground). |
| `XLeRobot-Juggle` | sim, RL | 4 | In xlerobot_playground: a mirror-law juggler on the XLeRobot scene from here, plus an RL residual trained with `xlerobot_rl.rl` from the head-camera tracker; 71 % of randomised 20 s arm-episodes reach 50 bounces (22 % without RL). |
| `XLeRobot-Pass` | planned | 5 | In xlerobot_playground. |

## What is here

- `src/xlerobot_rl/robot/so101/`: the SO-101 MJCF with a clamped paddle and the balance scene
  ([TheRobotStudio](https://github.com/TheRobotStudio/SO-ARM100) model, Apache-2.0; paddle mesh MIT; see its README).
- `src/xlerobot_rl/robot/xlerobot_scene.py`: the whole XLeRobot in MuJoCo: the MakerMods base on a planar (x, y, yaw)
  joint with velocity actuators, two paddle arms from that one arm file, the pan/tilt head with its camera, a white
  ball per paddle. `save_xml()` writes it for `mujoco.viewer`.
- `src/xlerobot_rl/robot/xlerobot/meshes/`: the base and head shells from the
  [MakerMods XLeRobot](https://github.com/MakerMods/XLeRobot) URDF (Apache-2.0), decimated.
- `src/xlerobot_rl/sim/`: `PaddleIk` (blade centre and face normal to five joints) and `Pinhole` (is a point in a
  camera's image, and where; the ray back out through a pixel).
- `src/xlerobot_rl/perception/`: the head-camera ball detector (`head_ball`, a port of
  [asimov-pingpong-balance](https://huggingface.co/cetiennec/asimov-pingpong-balance)'s red-rubber-then-white-blob
  detector, extended upward for a bouncing ball) and the ballistic tracker (`ballistic`, a Kalman filter fed by
  camera rays that arrive late, with the bounce in its process model). Prototypes of the runtime's Rust crates.
- `src/xlerobot_rl/robot/xlerobot_constants.py`: ports, ids, cameras, the LeRobot degree formula, kept in step with the
  runtime's config.
- `src/xlerobot_rl/rl/`: CPU PPO, a port of zecice's trainer (MIT) made generic: any env factory in worker
  processes, several agents per env (one per arm), a running observation normaliser, a linear curriculum (the env's
  `set_level`), checkpoints and a CSV log;
  `xlerobot-train` is its CLI. Torch is only needed here (`--extra train`).
- `src/xlerobot_rl/export.py`: `PolicyContract` and `write_contract`, the file `xlerobot_rust`'s `policy_runner` reads;
  `export_mlp_onnx`, the policy as ONNX (opset 17: normaliser, MLP, output clip and scale) built from plain weights.
- `src/xlerobot_rl/actuator/`, `sysid/`: where the identified STS3215 model and the servo tests go.
- `docs/sim2real.md`: the recipe, the framework choice, and what each stage must reproduce.

## Licence

Apache-2.0. The SO-101 model files are Apache-2.0 (TheRobotStudio); the paddle mesh is MIT (Samuel Galla and Tim Huber);
the balance environment being ported is MIT (zecice).
