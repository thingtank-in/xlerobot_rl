"""Train a PPO policy on an env factory, on the CPU.

    uv run --extra train xlerobot-train --env xlerobot_playground.tasks.juggle_env:make_env --name juggle

One iteration: rollout (`--steps` ticks of every row) -> GAE -> PPO update -> log -> checkpoint. Writes
`<out>/<name>/`: args.json, log.csv, last.pt, and the policy as `policy.onnx` + `policy.toml` (the contract comes
from the env's `meta()`), plus `best.*` for the best rolling mean of `--metric` over finished episodes. The
simulators run in `--workers` processes; the policy and the update stay in this one (torch on 2 threads).

Curriculum: with `--curriculum-iters N` the env's difficulty (`env.set_level`, 0 easy .. 1 the full task) ramps
linearly from `--curriculum-start` to 1 over the first N iterations, then stays at 1. `best.*` is only picked from
iterations at the full task, so an easy-level score never stands in for the real one.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from xlerobot_rl.export import PolicyContract, export_mlp_onnx
from xlerobot_rl.rl.normalizer import RunningMeanStd
from xlerobot_rl.rl.ppo import ActorCritic, compute_gae, ppo_update
from xlerobot_rl.rl.vec_env import VecEnv


def export(ac: ActorCritic, norm: RunningMeanStd, meta: dict, path: Path) -> Path:
    contract = PolicyContract.from_toml(meta["contract"]) if meta.get("contract") else None
    scale = np.asarray(meta["action_scale"], np.float32) if meta.get("action_scale") is not None else None
    return export_mlp_onnx(path, ac.actor_layers(), norm.mean, norm.std, norm.clip, scale, 1.0, contract)


def _save(obj: dict, path: Path) -> None:
    """Write to a temporary file, then rename: a crash mid-write cannot corrupt the checkpoint."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--env", required=True, help="env factory, module:function")
    p.add_argument("--env-kwargs", default="{}", help="JSON keyword arguments for the factory")
    p.add_argument("--name", default="dev")
    p.add_argument("--out", default="runs")
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--steps", type=int, default=256, help="ticks per row per iteration")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    p.add_argument("--envs-per-worker", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--reward-scale", type=float, default=1.0, help="rewards are multiplied by this for learning")
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--init-std", type=float, default=0.3)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--metric", default="return", help="episode stat that picks best.onnx (rolling mean)")
    p.add_argument("--curriculum-iters", type=int, default=0, help="ramp the env's difficulty to 1 over this many")
    p.add_argument("--curriculum-start", type=float, default=0.0, help="difficulty at iteration 0")
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="continue from <out>/<name>/last.pt")
    return p.parse_args(argv)


def curriculum_level(a: argparse.Namespace, it: int) -> float:
    """Difficulty for iteration `it` (0-based): a linear ramp to 1, or 1 without a curriculum."""
    if a.curriculum_iters <= 0:
        return 1.0
    return float(min(1.0, a.curriculum_start + (1.0 - a.curriculum_start) * it / a.curriculum_iters))


def train(a: argparse.Namespace) -> Path:
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)  # the cores belong to the simulators
    run = Path(a.out) / a.name
    run.mkdir(parents=True, exist_ok=True)
    env = VecEnv(a.env, a.workers, a.envs_per_worker, seed=a.seed, env_kwargs=json.loads(a.env_kwargs))
    ac = ActorCritic(env.obs_dim, env.act_dim, a.hidden, a.layers, a.init_std)
    opt = torch.optim.Adam(ac.parameters(), lr=a.lr, eps=1e-5)
    norm = RunningMeanStd(env.obs_dim)
    start, best = 0, -np.inf
    if a.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", weights_only=False)
        ac.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        norm.load_state_dict(ck["norm"])
        start, best = ck["iter"], ck.get("best", -np.inf)
    (run / "args.json").write_text(json.dumps(vars(a), indent=1))
    T, N, D, A = a.steps, env.n_rows, env.obs_dim, env.act_dim
    print(f"{run}: {N} rows ({a.workers} workers x {a.envs_per_worker} envs x {env.n_agents} agents), "
          f"obs {D}, act {A}, {T * N} samples per iteration")
    level = curriculum_level(a, start)
    env.set_level(level)
    obs = env.reset()
    if start == 0:
        norm.update(obs)
    window: deque[dict] = deque(maxlen=200)
    log_path = run / "log.csv"
    writer, log_file = None, None
    total = start * T * N
    try:
        for it in range(start, a.iters):
            t0 = time.time()
            if curriculum_level(a, it) != level:
                level = curriculum_level(a, it)
                env.set_level(level)
            b_obs = np.zeros((T, N, D), np.float32)
            b_act = np.zeros((T, N, A), np.float32)
            b_logp, b_val, b_rew, b_vnext, b_done = (np.zeros((T, N), np.float32) for _ in range(5))
            raw, n_eps = [], 0
            for t in range(T):
                o = norm(obs)
                act, logp, val = ac.act(torch.as_tensor(o))
                nobs, rew, term, trunc, final, eps = env.step(act.numpy())
                b_obs[t], b_act[t], b_logp[t], b_val[t] = o, act.numpy(), logp.numpy(), val.numpy()
                b_rew[t] = rew * a.reward_scale
                boot = np.where(trunc[:, None], final, nobs)
                with torch.no_grad():
                    vn = ac.value(torch.as_tensor(norm(boot))).numpy()
                vn[term] = 0.0
                b_vnext[t], b_done[t] = vn, term | trunc
                raw.append(nobs)
                window.extend(eps)
                n_eps += len(eps)
                obs = nobs
            norm.update(np.concatenate(raw))
            t_roll = time.time() - t0
            adv, ret = compute_gae(b_rew, b_val, b_vnext, b_done, a.gamma, a.lam)
            batch = {k: torch.as_tensor(v.reshape(T * N, *v.shape[2:])) for k, v in
                     {"obs": b_obs, "act": b_act, "logp": b_logp, "adv": adv, "ret": ret}.items()}
            st = ppo_update(ac, opt, batch, a.epochs, a.minibatches, a.clip, ent_coef=a.ent_coef, target_kl=a.target_kl)
            total += T * N
            row = {"iter": it + 1, "samples": total, "sps": round(T * N / (time.time() - t0)), "level": round(level, 4),
                   "rollout_s": round(t_roll, 2), "episodes": n_eps,
                   "std": round(float(ac.log_std.detach().exp().mean()), 4), **{k: round(v, 5) for k, v in st.items()}}
            keys = sorted({k for e in window for k, v in e.items() if isinstance(v, int | float | bool)})
            for k in keys:
                vals = [float(e[k]) for e in window if k in e and e[k] is not None]
                row[f"ep_{k}"] = round(float(np.mean(vals)), 4) if vals else None
            if writer is None:
                fields = list(row) + [f"ep_{k}" for k in ("return", "length", "bounces") if f"ep_{k}" not in row]
                log_file = log_path.open("a", newline="")
                writer = csv.DictWriter(log_file, fieldnames=fields, extrasaction="ignore")
                if log_path.stat().st_size == 0:
                    writer.writeheader()
            writer.writerow(row)
            log_file.flush()
            print("  ".join(f"{k} {v}" for k, v in row.items() if k in ("iter", "samples", "sps", "level", "std", "kl")
                            or k.startswith("ep_")), flush=True)
            # At the full task only, and over episodes that ran at it (the window outlives a level change).
            full = [float(e[a.metric]) for e in window if e.get(a.metric) is not None and e.get("level", 1.0) >= 1.0]
            metric = float(np.mean(full)) if len(full) >= 50 else None
            improved = level >= 1.0 and metric is not None and metric > best
            if improved:
                best = metric
            if (it + 1) % a.save_every == 0 or it + 1 == a.iters or improved:
                ck = {"model": ac.state_dict(), "opt": opt.state_dict(), "norm": norm.state_dict(), "iter": it + 1,
                      "best": best, "args": vars(a), "meta": env.info}
                _save(ck, run / "last.pt")
                export(ac, norm, env.info, run / "policy.onnx")
                if improved:
                    for ext in ("onnx", "toml"):
                        if (run / f"policy.{ext}").exists():
                            shutil.copyfile(run / f"policy.{ext}", run / f"best.{ext}")
                    shutil.copyfile(run / "last.pt", run / "best.pt")
    finally:
        env.close()
        if log_file is not None:
            log_file.close()
    return run


def main(argv: list[str] | None = None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
