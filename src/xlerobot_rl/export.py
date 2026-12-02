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
