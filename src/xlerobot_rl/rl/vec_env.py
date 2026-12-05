"""Envs in worker processes, each worker stepping several envs per message.

Port of zecice's `sim/vec_env.py` (MIT), made generic: the env comes from a factory named `"module:function"`
(imported in the worker, so the parent never builds a simulator), and an env may hold several agents.

The env protocol (no gymnasium dependency):

    env.n_agents, env.obs_dim, env.act_dim
    env.reset(seed) -> obs (n_agents, obs_dim)
    env.step(actions (n_agents, act_dim)) -> obs, reward (n_agents,), terminated (n_agents,), truncated (n_agents,),
                                             info (dict; info["episodes"]: one stats dict per agent when it ends)
    env.meta() -> dict (anything the trainer passes to the exporter: action scale, contract TOML, ...)
    env.set_level(level)  (optional) curriculum difficulty in [0, 1], 1 = the full task; used from the next reset

Each agent is one row of the batch. When any agent's episode ends the worker resets the whole env (domain
randomisation is per env); the others are marked truncated there, so their value is bootstrapped, not zeroed.
`step` returns final_obs: the last observation of each row whose episode just ended (for that bootstrap).
"""

from __future__ import annotations

import importlib
import multiprocessing as mp

import numpy as np


def load_factory(spec: str):
    module, _, fn = spec.partition(":")
    if not fn:
        raise ValueError(f"env factory must be 'module:function', not {spec!r}")
    return getattr(importlib.import_module(module), fn)


def _worker(conn, factory: str, env_kwargs: dict, seeds: list[int]) -> None:
    make = load_factory(factory)
    envs = [make(**env_kwargs) for _ in seeds]
    rng = np.random.default_rng(seeds[0] if seeds else 0)
    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            conn.send(np.concatenate([e.reset(s) for e, s in zip(envs, seeds, strict=True)]))
        elif cmd == "step":
            obs, rew, term, trunc, final, eps = [], [], [], [], [], []
            k = 0
            for e in envs:
                a = data[k : k + e.n_agents]
                k += e.n_agents
                o, r, te, tr, info = e.step(a)
                te, tr = np.asarray(te, bool), np.asarray(tr, bool)
                fo = np.zeros_like(o)
                if np.any(te | tr):
                    tr = tr | ~te  # the agents still going are cut off by the reset
                    fo = o
                    eps.extend(info.get("episodes", []))
                    o = e.reset(int(rng.integers(2**31)))
                obs.append(o)
                rew.append(np.asarray(r, np.float32))
                term.append(te)
                trunc.append(tr)
                final.append(fo)
            conn.send((np.concatenate(obs), np.concatenate(rew), np.concatenate(term), np.concatenate(trunc),
                       np.concatenate(final), eps))
        elif cmd == "level":
            for e in envs:
                if hasattr(e, "set_level"):
                    e.set_level(data)
            conn.send(None)
        elif cmd == "meta":
            conn.send(envs[0].meta())
        elif cmd == "close":
            conn.close()
            return


class VecEnv:
    def __init__(self, factory: str, n_workers: int = 4, envs_per_worker: int = 2, seed: int = 0,
                 env_kwargs: dict | None = None):
        ctx = mp.get_context("spawn")  # fork is unsafe with torch in the parent
        env_kwargs = env_kwargs or {}
        self.conns, self.procs = [], []
        for w in range(n_workers):
            parent, child = ctx.Pipe()
            seeds = [seed * 100_003 + w * envs_per_worker + k for k in range(envs_per_worker)]
            p = ctx.Process(target=_worker, args=(child, factory, env_kwargs, seeds), daemon=True)
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)
        self.conns[0].send(("meta", None))
        self.info = self.conns[0].recv()
        self.obs_dim, self.act_dim, self.n_agents = self.info["obs_dim"], self.info["act_dim"], self.info["n_agents"]
        self.rows_per_worker = envs_per_worker * self.n_agents
        self.n_rows = n_workers * self.rows_per_worker

    def reset(self) -> np.ndarray:
        for c in self.conns:
            c.send(("reset", None))
        return np.concatenate([c.recv() for c in self.conns])

    def set_level(self, level: float) -> None:
        """Curriculum difficulty for every env that has `set_level`; it takes effect at each env's next reset."""
        for c in self.conns:
            c.send(("level", float(level)))
        for c in self.conns:
            c.recv()

    def step(self, actions: np.ndarray):
        actions = np.asarray(actions, np.float32).reshape(self.n_rows, self.act_dim)
        k = self.rows_per_worker
        for i, c in enumerate(self.conns):  # send all first, so the workers run in parallel
            c.send(("step", actions[i * k : (i + 1) * k]))
        out = [c.recv() for c in self.conns]
        obs, rew, term, trunc, final = (np.concatenate([o[j] for o in out]) for j in range(5))
        return obs, rew, term, trunc, final, [ep for o in out for ep in o[5]]

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
