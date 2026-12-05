"""CPU PPO for the XLeRobot tasks: a port of zecice's trainer (MIT) from xlerobot-pingpong-balance, made generic.

- `normalizer.RunningMeanStd`: the observation normaliser (numpy; baked into the exported ONNX graph).
- `vec_env.VecEnv`: any env factory (`"module:function"`) in worker processes; an env may hold several agents
  (the juggle env has one per arm), each one a row of the batch.
- `ppo`: actor-critic MLPs, GAE and the clipped update (needs torch: `uv sync --extra train`).
- `train`: the loop and its CLI, `xlerobot-train --env module:function`; writes checkpoints, a CSV log and the
  policy as ONNX plus its contract (`xlerobot_rl.export`).

Only `ppo` and `train` import torch; envs, the vector env and the exporter do not, so CI tests them without it.
"""
