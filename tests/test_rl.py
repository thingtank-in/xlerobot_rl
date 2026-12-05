"""The trainer's parts that need no torch (CI): ONNX export, normaliser, vector env. PPO itself when torch is there."""

import itertools
from pathlib import Path

import numpy as np
import pytest

from xlerobot_rl.export import InputSpec, PolicyContract, export_mlp_onnx, mlp_forward
from xlerobot_rl.rl.normalizer import RunningMeanStd
from xlerobot_rl.rl.vec_env import VecEnv, load_factory


def _layers(rng, sizes):
    return [(rng.normal(0, 0.5, (o, i)), rng.normal(0, 0.1, o)) for i, o in itertools.pairwise(sizes)]


def test_exported_onnx_matches_the_numpy_forward(tmp_path: Path):
    import onnxruntime as ort

    rng = np.random.default_rng(0)
    layers = _layers(rng, [5, 16, 16, 3])
    mean, std, scale = rng.normal(size=5), rng.uniform(0.5, 2, 5), np.array([0.02, 0.1, 0.1])
    contract = PolicyContract("toy", 30.0, 1, (0, 1), [InputSpec("a", 2), InputSpec("b", 3)], ["x", "y", "z"])
    path = export_mlp_onnx(tmp_path / "toy.onnx", layers, mean, std, 5.0, scale, 1.0, contract)
    assert (tmp_path / "toy.toml").exists()
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    obs = rng.normal(0, 3, (64, 5)).astype(np.float32)
    out = sess.run(None, {"obs": obs})[0]
    ref = mlp_forward(obs, layers, mean, std, 5.0, scale, 1.0)
    assert out.shape == (64, 3)
    np.testing.assert_allclose(out, ref, atol=1e-5)
    assert np.all(np.abs(out) <= scale + 1e-6)


def test_export_refuses_a_contract_of_the_wrong_size(tmp_path: Path):
    layers = _layers(np.random.default_rng(1), [4, 8, 2])
    contract = PolicyContract("bad", 30.0, 1, (0, 1), [InputSpec("a", 3)], ["x", "y"])
    with pytest.raises(ValueError):
        export_mlp_onnx(tmp_path / "bad.onnx", layers, np.zeros(4), np.ones(4), contract=contract)


def test_normalizer_matches_the_batch_statistics():
    rng = np.random.default_rng(2)
    data = rng.normal([1.0, -3.0], [0.5, 4.0], (3000, 2))
    n = RunningMeanStd(2)
    for chunk in np.array_split(data, 7):
        n.update(chunk)
    np.testing.assert_allclose(n.mean, data.mean(0), atol=1e-3)
    np.testing.assert_allclose(n.std, data.std(0), rtol=1e-3)
    m = RunningMeanStd(2)
    m.load_state_dict(n.state_dict())
    np.testing.assert_allclose(m(data[:5]), n(data[:5]))


def test_vec_env_steps_resets_and_marks_the_other_agent_truncated():
    env = VecEnv("xlerobot_rl.rl.toy_env:make_env", n_workers=2, envs_per_worker=2, seed=3)
    try:
        assert (env.obs_dim, env.act_dim, env.n_agents, env.n_rows) == (2, 1, 2, 8)
        obs = env.reset()
        assert obs.shape == (8, 2)
        # Push row 0 off the line: it fails, its partner in the same env is cut off (truncated) by the reset.
        acts = np.zeros((8, 1))
        acts[0] = 1.0
        failed = None
        for _ in range(40):
            obs, _rew, term, trunc, final, eps = env.step(acts)
            if term[0]:
                failed = (term.copy(), trunc.copy(), final.copy(), eps)
                break
        assert failed is not None
        term, trunc, final, eps = failed
        assert trunc[1] and not term[1] and not trunc[2]
        assert abs(final[0, 0]) > 2 and len(eps) == 2
    finally:
        env.close()


def test_vec_env_set_level_reaches_every_env_at_its_next_reset():
    env = VecEnv("xlerobot_rl.rl.toy_env:make_env", n_workers=2, envs_per_worker=2, seed=3)
    try:
        env.set_level(0.25)
        obs = env.reset()
        assert np.abs(obs).max() <= 0.25  # start and target drawn within the level's range
        eps = []
        for _ in range(40):
            *_, e = env.step(np.zeros((8, 1)))
            eps += e
        assert eps and {e["level"] for e in eps} == {0.25}
    finally:
        env.close()


def test_load_factory_needs_module_and_function():
    assert load_factory("xlerobot_rl.rl.toy_env:make_env")().n_agents == 2
    with pytest.raises(ValueError):
        load_factory("xlerobot_rl.rl.toy_env")


def test_ppo_learns_the_toy_task(tmp_path: Path):
    pytest.importorskip("torch")
    from xlerobot_rl.rl.train import parse_args, train

    run = train(parse_args(["--env", "xlerobot_rl.rl.toy_env:make_env", "--name", "toy", "--out", str(tmp_path),
                            "--iters", "30", "--steps", "64", "--workers", "2", "--envs-per-worker", "2",
                            "--hidden", "32", "--init-std", "0.5", "--lr", "1e-3", "--save-every", "10"]))
    import csv

    rows = list(csv.DictReader((run / "log.csv").open()))
    first, last = float(rows[1]["ep_return"]), float(rows[-1]["ep_return"])
    assert last > first + 5, (first, last)
    assert (run / "policy.onnx").exists() and (run / "best.onnx").exists()


def test_curriculum_ramps_then_holds_and_best_waits_for_the_full_task(tmp_path: Path):
    pytest.importorskip("torch")
    from xlerobot_rl.rl.train import curriculum_level, parse_args, train

    a = parse_args(["--env", "x:y", "--curriculum-iters", "10", "--curriculum-start", "0.2"])
    assert [round(curriculum_level(a, i), 2) for i in (0, 5, 10, 50)] == [0.2, 0.6, 1.0, 1.0]
    assert curriculum_level(parse_args(["--env", "x:y"]), 0) == 1.0

    run = train(parse_args(["--env", "xlerobot_rl.rl.toy_env:make_env", "--name", "cur", "--out", str(tmp_path),
                            "--iters", "12", "--steps", "64", "--workers", "2", "--envs-per-worker", "2",
                            "--hidden", "32", "--curriculum-iters", "6", "--save-every", "100"]))
    import csv

    rows = list(csv.DictReader((run / "log.csv").open()))
    levels = [round(float(r["level"]), 4) for r in rows[:7]]
    assert levels == [0.0, 0.1667, 0.3333, 0.5, 0.6667, 0.8333, 1.0]
    import torch

    assert torch.load(run / "best.pt", weights_only=False)["iter"] > 6  # never from the easy part
