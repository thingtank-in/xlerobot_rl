"""The balance task: port of `sim/env.py` from PrinceP/xlerobot-pingpong-balance (zecice's env, MIT).

What the port must reproduce before anything is added (the Stage 1 sim pass):

- observation: ball (u, w) and velocity in the blade plane, the five arm joints, the past actions;
- action: joint position targets at 30 Hz;
- latency 0-4 frames, soft randomized servo gains, FdVel ball noise;
- success: 97.5 % of episodes balanced for 10 s in the randomized sim; 113/120 with the full camera
  pipeline; both real arms for 4 minutes (249 s / 245 s).

Framework: MuJoCo Playground first (it has an SO-101 with sysid and a wrist-camera task), mjlab if
Playground blocks. Both are MuJoCo Warp + rsl_rl. The MJCF is `xlerobot_rl.robot.SO101_PADDLE_XML`.
"""

BALANCE_SUCCESS_RATE = 0.975
BALANCE_CAMERA_PIPELINE = (113, 120)
BALANCE_REAL_SECONDS = {"left": 249, "right": 245}
