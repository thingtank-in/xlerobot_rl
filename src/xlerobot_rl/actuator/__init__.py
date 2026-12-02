"""Actuator models for the STS3215.

The balancer transferred with soft, randomized PD gains. The next step is an identified model:
voltage, back-EMF and friction (BAM's pre-identified STS3215, `better-actuator-models`), or
MuJoCo Playground's `mujoco.sysid` fit, plus per-joint backlash as a passive hinge with the encoder
read through it (microduck_rl's trick). Stage 0 measures step responses and dead bands on the
assembled arm with its paddle at kp 64; Stage 1 picks whichever model fits those logs better.
"""
