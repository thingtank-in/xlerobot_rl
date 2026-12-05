"""A tiny two-agent env for testing the trainer: each agent moves a point on a line toward its target.

obs = (position, target), action = velocity (clipped to +-1, times 0.1), reward = -|position - target|. An agent
that leaves [-2, 2] fails (terminated); episodes are cut at 40 steps. Learnable in a few thousand samples.
`set_level` scales how far apart start and target may be drawn (the curriculum hook); each episode reports it.
"""

from __future__ import annotations

import numpy as np


class ToyEnv:
    n_agents = 2
    obs_dim = 2
    act_dim = 1

    def __init__(self, horizon: int = 40):
        self.horizon = horizon
        self.rng = np.random.default_rng(0)
        self.level = 1.0

    def set_level(self, level: float) -> None:
        self.level = float(level)

    def meta(self) -> dict:
        return {"obs_dim": 2, "act_dim": 1, "n_agents": 2, "action_scale": [0.1], "contract": None}

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.x = self.rng.uniform(-1, 1, 2) * self.level
        self.target = self.rng.uniform(-1, 1, 2) * self.level
        self.t = 0
        self.ret = np.zeros(2)
        return self._obs()

    def _obs(self) -> np.ndarray:
        return np.stack([self.x, self.target], axis=1).astype(np.float32)

    def step(self, actions: np.ndarray):
        a = np.clip(np.asarray(actions, float).reshape(2), -1, 1)
        self.x = self.x + 0.1 * a
        self.t += 1
        rew = -np.abs(self.x - self.target)
        self.ret += rew
        term = np.abs(self.x) > 2
        trunc = np.full(2, self.t >= self.horizon)
        info = {}
        if np.any(term | trunc):
            info["episodes"] = [{"return": float(self.ret[i]), "length": self.t, "failed": bool(term[i]),
                                 "level": self.level}
                                for i in range(2)]
        return self._obs(), rew, term, trunc, info


def make_env(**kwargs) -> ToyEnv:
    return ToyEnv(**kwargs)
