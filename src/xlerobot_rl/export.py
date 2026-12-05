"""ONNX export and the policy contract.

The exported graph bakes the observation normalizer in, so the robot runs it with no PyTorch and no
normalizer mismatch. Next to it goes `<policy>.toml`: the contract `xlerobot_rust`'s `policy_runner`
reads before it accepts a model. The fields here and in `policy_runner::PolicyContract` must agree
one for one; `tests/test_contract_roundtrip.py` and the Rust tests pin them.
"""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import tomli_w

CONTRACT_SCHEMA = 1


@dataclass
class InputSpec:
    source: str
    """A name the runtime knows: joint_pos, joint_vel, ball_uv, ball_vel, last_action, ..."""
    size: int
    scale: float = 1.0
    offset: float = 0.0
    units: str = ""


@dataclass
class PolicyContract:
    name: str
    rate_hz: float
    action_history: int
    trained_delay_frames: tuple[int, int]
    inputs: list[InputSpec] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    schema: int = CONTRACT_SCHEMA

    def observation_size(self) -> int:
        return sum(i.size for i in self.inputs)

    def to_toml(self) -> str:
        d = asdict(self)
        d["trained_delay_frames"] = list(self.trained_delay_frames)
        return tomli_w.dumps(d)

    @classmethod
    def from_toml(cls, text: str) -> PolicyContract:
        d = tomllib.loads(text)
        d["inputs"] = [InputSpec(**i) for i in d.get("inputs", [])]
        d["trained_delay_frames"] = tuple(d["trained_delay_frames"])
        return cls(**d)


def write_contract(contract: PolicyContract, onnx_path: Path) -> Path:
    """Write the contract next to the ONNX file and return its path."""
    path = onnx_path.with_suffix(".toml")
    path.write_text(contract.to_toml())
    return path


def balance_contract() -> PolicyContract:
    """The contract of the current balancer, for the Stage 1 runtime check."""
    return PolicyContract(
        name="balance",
        rate_hz=30.0,
        action_history=2,
        trained_delay_frames=(0, 4),
        inputs=[
            InputSpec("ball_uv", 2, units="m"),
            InputSpec("ball_vel", 2, units="m/s"),
            InputSpec("joint_pos", 5, units="deg"),
            InputSpec("last_action", 10, units="deg"),
        ],
        outputs=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
    )


# ONNX ----------------------------------------------------------------------------------------------------------

ONNX_INPUT = "obs"
ONNX_OUTPUT = "action"
ONNX_OPSET = 17


def mlp_forward(obs: np.ndarray, layers: list[tuple[np.ndarray, np.ndarray]], obs_mean: np.ndarray,
                obs_std: np.ndarray, obs_clip: float = 10.0, action_scale: np.ndarray | None = None,
                action_clip: float = 1.0) -> np.ndarray:
    """What the exported graph computes, in numpy: normalise and clip the observation, tanh MLP, clip the output
    to +-`action_clip`, multiply by `action_scale` (physical units)."""
    h = np.clip((np.asarray(obs, np.float32) - obs_mean) / obs_std, -obs_clip, obs_clip)
    for i, (w, b) in enumerate(layers):
        h = h @ w.T + b
        if i < len(layers) - 1:
            h = np.tanh(h)
    h = np.clip(h, -action_clip, action_clip)
    return h * (1.0 if action_scale is None else action_scale)


def export_mlp_onnx(path: str | Path, layers: list[tuple[np.ndarray, np.ndarray]], obs_mean: np.ndarray,
                    obs_std: np.ndarray, obs_clip: float = 10.0, action_scale: np.ndarray | None = None,
                    action_clip: float = 1.0, contract: PolicyContract | None = None) -> Path:
    """Write a deterministic MLP policy (the actor's mean) as ONNX with the normaliser and output scale baked in.

    Input `obs` [batch, obs_dim] float32, output `action` [batch, act_dim] float32, opset 17: Sub, Mul, Clip, Gemm,
    Tanh only, so any ONNX runtime runs it. `layers` are (weight [out, in], bias [out]) pairs, input to output (torch
    `nn.Linear` layout). With `contract`, its TOML is written next to the model (`write_contract`)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    f32 = np.float32
    obs_dim, act_dim = layers[0][0].shape[1], layers[-1][0].shape[0]
    if contract is not None and contract.observation_size() != obs_dim:
        raise ValueError(f"contract has {contract.observation_size()} inputs, the policy {obs_dim}")
    inits = [
        numpy_helper.from_array(np.asarray(obs_mean, f32), "obs_mean"),
        numpy_helper.from_array((1.0 / np.asarray(obs_std, f32)).astype(f32), "obs_inv_std"),
        numpy_helper.from_array(np.array(-obs_clip, f32), "obs_lo"),
        numpy_helper.from_array(np.array(obs_clip, f32), "obs_hi"),
        numpy_helper.from_array(np.array(-action_clip, f32), "act_lo"),
        numpy_helper.from_array(np.array(action_clip, f32), "act_hi"),
        numpy_helper.from_array(np.ones(act_dim, f32) if action_scale is None else np.asarray(action_scale, f32),
                                "act_scale"),
    ]
    nodes = [
        helper.make_node("Sub", [ONNX_INPUT, "obs_mean"], ["obs_c"]),
        helper.make_node("Mul", ["obs_c", "obs_inv_std"], ["obs_n"]),
        helper.make_node("Clip", ["obs_n", "obs_lo", "obs_hi"], ["h0"]),
    ]
    h = "h0"
    for i, (w, b) in enumerate(layers):
        inits += [numpy_helper.from_array(np.asarray(w, f32), f"w{i}"), numpy_helper.from_array(np.asarray(b, f32), f"b{i}")]
        nodes.append(helper.make_node("Gemm", [h, f"w{i}", f"b{i}"], [f"z{i}"], transB=1))
        h = f"z{i}"
        if i < len(layers) - 1:
            nodes.append(helper.make_node("Tanh", [h], [f"h{i + 1}"]))
            h = f"h{i + 1}"
    nodes += [helper.make_node("Clip", [h, "act_lo", "act_hi"], ["a_clip"]),
              helper.make_node("Mul", ["a_clip", "act_scale"], [ONNX_OUTPUT])]
    graph = helper.make_graph(
        nodes, contract.name if contract is not None else "policy",
        [helper.make_tensor_value_info(ONNX_INPUT, TensorProto.FLOAT, ["batch", obs_dim])],
        [helper.make_tensor_value_info(ONNX_OUTPUT, TensorProto.FLOAT, ["batch", act_dim])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", ONNX_OPSET)], producer_name="xlerobot_rl")
    model.ir_version = 9
    onnx.checker.check_model(model)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, path)
    if contract is not None:
        write_contract(contract, path)
    return path
