"""servo_sysid: standard tests on the arm, a fitted model out.

Runs steps, chirps, slow reversals (backlash) and holds under load (heat) on the assembled arm,
fits delay, gains, friction and backlash, and writes MuJoCo actuator parameters plus
domain-randomization ranges. Builds on `mujoco.sysid` (MuJoCo Playground's SO-101 task) or BAM.
The data comes from the robot through the Rust runtime's MCAP logs. Stage 0-1; empty for now.
"""
