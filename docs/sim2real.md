# The sim-to-real recipe

As of 2026-12-02. Recommendation: **adopt the parts, not the stack.**

- Copy **microduck's runtime pattern** (in xlerobot_rust): one process owns the bus, a safety layer has the final say.
- Move training to **microduck_rl's recipe**: MuJoCo Warp on a GPU + rsl_rl PPO, an identified actuator model, backlash,
  and ONNX export with the normalizer baked in.
- Use **microduck-playground** as the worked example of taking that recipe to new tasks: task-package layout, BAM friction
  randomization, the ONNX policy contract, cloud training on Hugging Face Jobs.
- Pick the GPU framework with a short spike at the start of Stage 1: **MuJoCo Playground** (already has an SO-101 with system
  identification, a wrist-camera policy and a sim-to-real deploy path) or **mjlab** (larger community, used by microduck).
  Both are MuJoCo Warp + rsl_rl + PyTorch. Default to Playground for the SO-101 head start.
- Use MuJoCo's built-in `mujoco.batch` for fast CPU work that stays on MuJoCo 3.17: a quick balancer retrain, batched
  planning baselines, GPU-vs-CPU physics checks.

## Prior work

| Project | What it is | Fit |
|---|---|---|
| [microduck_rl](https://github.com/pollen-robotics/microduck_rl) | mjlab + rsl_rl, 4096 envs, BAM actuator model, backlash as a passive hinge, ONNX export. Code Apache-2.0, meshes CC BY-NC-SA. | High: the recipe and tooling. |
| [microduck-playground](https://github.com/Vottivott/microduck-playground) | Continuation of microduck_rl with ten new tasks, an ONNX contract module, HF Jobs training. | Medium-high: the pattern for adding tasks; a ball-balance task to compare with. |
| [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) | PyTorch on MuJoCo Warp with rsl_rl. Has an SO-101: hardware setup, teleop, `mujoco.sysid` task, `SO101PickCubeVision`, a sim/real deploy script. `mujoco[sysid]>=4.0.0`. | High: the only framework with an SO-101, a wrist camera, sysid and a real deploy path. |
| [mjlab](https://github.com/mujocolab/mjlab) | Isaac Lab-style manager API on MuJoCo Warp. `mujoco-warp~=4.0.1`, `rsl-rl-lib` pinned by mjlab itself. No arm tasks. | High: the base of microduck_rl. An SO-101 has to be added. |
| [BAM](https://bam.readthedocs.io/) | Identified actuator models; ships an STS3215. `pip install better-actuator-models`, Python <3.13. | Start from it; check against our step responses at kp 64 with the paddle. |
| `mujoco.batch` | Batched CPU simulation built into MuJoCo 3.17. | Medium: CPU speedup on the current physics; no rendering. |

## Pins

The base package pins `mujoco==3.17.0`, the physics the balancer was validated on. Both GPU frameworks need MuJoCo 4.x,
so they cannot share this lock file; the Stage 1 spike adds one of them on a branch with its own pins:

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
