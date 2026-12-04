# AGENTS.md

RL training environments for XLeRobot (two SO-101 arms, STS3215 servos). Policies trained here at 30 Hz, exported to ONNX
with a contract TOML, run by the runtime in `thingtank-in/xlerobot_rust`. Sim-to-real is the whole point: every convention
exists because breaking it gives a policy that works in the viewer and fails on hardware.

## Commands

```bash
uv sync
uv run list-envs          # task registry (empty until Stage 1)
uv run pytest             # CPU tests: scenes load, balls bounce as configured, IK and projection, contract round-trips
uv run ruff check .
```

## Repo map

- `src/xlerobot_rl/robot/so101/`: MJCF + meshes (third-party, see its README and licences). `robot/__init__.py` has the paths.
- `src/xlerobot_rl/robot/xlerobot_constants.py`: ports, ids, cameras, `raw_to_deg`. Mirror of `xlerobot_rust/config/xlerobot.toml`.
- `src/xlerobot_rl/robot/xlerobot_scene.py`: `build_scene(SceneConfig)` -> `MjSpec` for the whole robot (two arms from the
  SO-101 file via `attach_body`, head, balls), `reset_scene`, `restitution_to_solref`, `save_xml`. Geometry from the
  MakerMods URDF; FOV, restitution and servo gains are placeholders until Stage 0 measures them (docs/sim2real.md).
- `src/xlerobot_rl/sim/`: `ik.PaddleIk` and `camera.Pinhole`, used by the playground's juggle baseline and its tests.
- `src/xlerobot_rl/export.py`: `PolicyContract`, `write_contract`, `balance_contract`. Field set pinned by
  `tests/test_contract_roundtrip.py`; the Rust twin is `xlerobot_rust/policy_runner/src/lib.rs`.
- `src/xlerobot_rl/tasks/`: registry (`TASKS`, `list_envs`) and `balance_env_cfg.py` (the numbers the port must reproduce).
- `src/xlerobot_rl/actuator/`, `sysid/`: STS3215 model and servo tests, Stage 0-1.
- `docs/sim2real.md`: the recipe, framework choice, pins, per-stage sim pass criteria.

## Invariants

- `mujoco==3.17.0` in the base lock. The GPU frameworks need 4.x and go on the Stage 1 spike branch with their own pins.
- A contract field changes in both repos at once, with both round-trip tests.
- Numbers in `balance_env_cfg.py` are measured results, not targets to edit.
- Nothing from microduck_rl's meshes or microduck-playground's hardware files is copied here (non-commercial licences).
