"""Placeholder for the identified STS3215 model and its domain-randomization ranges.

Filled in by Stage 0/1 (docs/sim2real.md). Until then the balancer's randomized PD gains stand.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Sts3215Ranges:
    """Domain-randomization ranges used in training, to be measured, not guessed."""

    kp_range: tuple[float, float] = (0.6, 1.4)
    """Multiplier on the nominal position gain (kp 64 on the robot)."""
    delay_frames: tuple[int, int] = (0, 4)
    """Extra control-frame delay the policy must tolerate (0-133 ms at 30 Hz)."""
    backlash_deg: tuple[float, float] = (0.0, 2.0)
    """Measured in Stage 0 per joint; 1-2 deg of paddle play changes where a hit goes."""
