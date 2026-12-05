"""PPO in plain PyTorch: actor-critic MLPs, GAE and the clipped update.

Port of zecice's `sim/ppo.py` (MIT, via xlerobot-pingpong-balance), unchanged in substance: separate actor and
critic MLPs with tanh, a state-independent learned log std, orthogonal init with a near-zero last actor layer (so
the first actions are near zero: for a residual policy, the baseline itself), GAE, and the clipped surrogate with
early stop on the approximate KL.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def mlp(inp: int, out: int, hidden: int = 256, layers: int = 2, out_gain: float = 1.0) -> nn.Sequential:
    mods, d = [], inp
    for _ in range(layers):
        lin = nn.Linear(d, hidden)
        nn.init.orthogonal_(lin.weight, np.sqrt(2))
        nn.init.zeros_(lin.bias)
        mods += [lin, nn.Tanh()]
        d = hidden
    last = nn.Linear(d, out)
    nn.init.orthogonal_(last.weight, out_gain)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*mods, last)


class ActorCritic(nn.Module):
    """Gaussian policy: the actor gives the mean, the std is a learned observation-independent parameter."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256, layers: int = 2, init_std: float = 0.5):
        super().__init__()
        self.actor = mlp(obs_dim, act_dim, hidden, layers, out_gain=0.01)
        self.critic = mlp(obs_dim, 1, hidden, layers, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(np.log(init_std))))

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample actions: (action, log_prob, value). Unclipped; the env clips."""
        d = self.dist(obs)
        a = d.sample()
        return a, d.log_prob(a).sum(-1), self.value(obs)

    def actor_layers(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """The actor's (weight, bias) pairs as numpy, input to output, for the ONNX exporter."""
        return [(m.weight.detach().cpu().numpy(), m.bias.detach().cpu().numpy())
                for m in self.actor if isinstance(m, nn.Linear)]


def compute_gae(rew: np.ndarray, val: np.ndarray, val_next: np.ndarray, done: np.ndarray, gamma: float = 0.99,
                lam: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Generalized advantage estimation on (T, N) arrays; returns (advantages, returns).

    `val_next[t]` is set by the caller: V(s_t+1) normally, 0 where the episode failed, V(last state) where it hit
    the time limit. `done[t]` is 1 where an episode ended, so the advantage does not run across episodes."""
    T = rew.shape[0]
    delta = rew + gamma * val_next - val
    adv = np.zeros_like(rew)
    last = np.zeros_like(rew[0])
    for t in reversed(range(T)):
        last = delta[t] + gamma * lam * (1.0 - done[t]) * last
        adv[t] = last
    return adv, adv + val


def ppo_update(ac: ActorCritic, opt: torch.optim.Optimizer, batch: dict[str, torch.Tensor], epochs: int = 10,
               minibatches: int = 8, clip: float = 0.2, vf_coef: float = 0.5, ent_coef: float = 0.0,
               max_grad: float = 0.5, target_kl: float = 0.03) -> dict[str, float]:
    """PPO update on a batch (obs, act, logp, adv, ret). Returns mean diagnostics."""
    n = batch["obs"].shape[0]
    mb = n // minibatches
    stats = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0, "clipfrac": 0.0}
    steps = 0
    for _ in range(epochs):
        perm = torch.randperm(n, device=batch["obs"].device)
        for i in range(minibatches):
            idx = perm[i * mb : (i + 1) * mb]
            d = ac.dist(batch["obs"][idx])
            logp = d.log_prob(batch["act"][idx]).sum(-1)
            log_ratio = logp - batch["logp"][idx]
            ratio = log_ratio.exp()
            adv = batch["adv"][idx]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            pg = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
            v = ac.value(batch["obs"][idx])
            vf = 0.5 * (v - batch["ret"][idx]).pow(2).mean()
            ent = d.entropy().sum(-1).mean()
            loss = pg + vf_coef * vf - ent_coef * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(ac.parameters(), max_grad)
            opt.step()
            with torch.no_grad():
                kl = ((ratio - 1) - log_ratio).mean()
                stats["pg"] += pg.item()
                stats["vf"] += vf.item()
                stats["ent"] += ent.item()
                stats["kl"] += kl.item()
                stats["clipfrac"] += ((ratio - 1).abs() > clip).float().mean().item()
                steps += 1
        if stats["kl"] / steps > target_kl:  # moved too far from the policy that collected the data
            break
    return {k: v / steps for k, v in stats.items()}
