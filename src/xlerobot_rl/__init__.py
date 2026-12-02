"""RL training environments and the sim-to-real recipe for XLeRobot.

Policies are trained here, exported to ONNX with a contract file, and run on the robot by
`xlerobot_rust`. See docs/sim2real.md for the recipe and the stages.
"""

__version__ = "0.1.0"
