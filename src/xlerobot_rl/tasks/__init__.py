"""Task registry.

Tasks register here through the `mjlab.tasks` entry point, one cfg module per task family, the
layout microduck_rl and microduck-playground use. Nothing is registered until Stage 1 ports the
balancer (`balance_env_cfg.py`). `xlerobot_playground` adds catch, juggle and pass the same way.
"""

from __future__ import annotations

TASKS: dict[str, str] = {}
"""Task id -> cfg module path. Empty until Stage 1."""


def list_envs() -> list[str]:
    return sorted(TASKS)


def main() -> None:
    envs = list_envs()
    if not envs:
        print("no tasks registered yet: the balancer port is Stage 1 (docs/sim2real.md)")
    for name in envs:
        print(name)
