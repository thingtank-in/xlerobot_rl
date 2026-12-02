from pathlib import Path

from xlerobot_rl.export import PolicyContract, balance_contract, write_contract

RUST_FIELDS = {"schema", "name", "rate_hz", "action_history", "trained_delay_frames", "inputs", "outputs"}
RUST_INPUT_FIELDS = {"source", "size", "scale", "offset", "units"}


def test_round_trip(tmp_path: Path):
    c = balance_contract()
    p = write_contract(c, tmp_path / "balance.onnx")
    assert p.name == "balance.toml"
    back = PolicyContract.from_toml(p.read_text())
    assert back == c
    assert back.observation_size() == 19


def test_fields_match_policy_runner():
    """The Rust side (xlerobot_rust/policy_runner) deserializes exactly these keys."""
    import tomllib

    d = tomllib.loads(balance_contract().to_toml())
    assert set(d) == RUST_FIELDS
    assert all(set(i) == RUST_INPUT_FIELDS for i in d["inputs"])
