# scripts

Training, export and analysis entry points arrive with Stage 1: `train`, `play`, `export.py` (ONNX with the normalizer baked
in, plus the contract TOML), `infer_policy.py` (CPU MuJoCo rehearsal), and the `--hf-jobs` launcher for training without a
local GPU. Until then, `uv run list-envs` shows the (empty) registry.
