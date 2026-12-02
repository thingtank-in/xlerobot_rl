# Working in this repository

`AGENTS.md` has the map and the commands. The things that are easy to get backwards:

- **The physics pin is deliberate.** `mujoco==3.17.0` is what the working balancer was validated on. Do not bump it in the
  base lock; the GPU frameworks (MuJoCo 4.x) live on the Stage 1 spike branch until the port reproduces the old numbers.
- **The contract is shared with Rust.** `export.PolicyContract` and `policy_runner::PolicyContract` in xlerobot_rust must
  agree field for field. `tests/test_contract_roundtrip.py` pins the key set.
- **Constants mirror the runtime's config.** `xlerobot_constants.py` and `xlerobot_rust/config/xlerobot.toml` name the
  same ports, ids and cameras. Change both.
- **Stage gates, not viewer demos.** A task is done when the same test passes in sim and on the robot
  (xlerobot_rust/docs/design/release-plan.md).
- **Licences.** The SO-101 model is Apache-2.0, the paddle mesh is MIT, the balance env being ported is MIT (zecice).
  microduck_rl's meshes and microduck-playground's hardware are non-commercial and stay out.
