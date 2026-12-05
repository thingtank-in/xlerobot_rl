"""Running mean and variance of the observations (Welford, batched), the normaliser the policy sees through."""

from __future__ import annotations

import numpy as np


class RunningMeanStd:
    def __init__(self, dim: int, clip: float = 10.0, eps: float = 1e-4):
        self.mean = np.zeros(dim)
        self.var = np.ones(dim)
        self.count = eps
        self.clip = clip

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, float).reshape(-1, self.mean.size)
        b_mean, b_var, n = x.mean(0), x.var(0), x.shape[0]
        delta = b_mean - self.mean
        total = self.count + n
        self.mean = self.mean + delta * n / total
        m2 = self.var * self.count + b_var * n + delta**2 * self.count * n / total
        self.var = m2 / total
        self.count = total

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.var + 1e-8)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(x, float) - self.mean) / self.std, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "count": float(self.count), "clip": self.clip}

    def load_state_dict(self, d: dict) -> None:
        self.mean, self.var = np.asarray(d["mean"], float), np.asarray(d["var"], float)
        self.count, self.clip = float(d["count"]), float(d["clip"])
