"""Import and render check for the uv-managed SAC environment (run with `uv run`)."""
import sys

import week12_sac  # noqa: E402,F401  (selects MUJOCO_GL before mujoco is imported)
import cv2  # noqa: E402
import gymnasium  # noqa: E402
import mujoco  # noqa: E402
import numpy  # noqa: E402
import stable_baselines3  # noqa: E402
import torch  # noqa: E402
from week12_sac.env import PushEnv  # noqa: E402

print("Python", sys.version.split()[0], "| torch", torch.__version__, "| numpy", numpy.__version__,
      "| MuJoCo", mujoco.__version__, "| SB3", stable_baselines3.__version__,
      "| gymnasium", gymnasium.__version__, "| OpenCV", cv2.__version__)
env = PushEnv()
obs, _ = env.reset(seed=0)
assert obs.shape == (20,), obs.shape
for _ in range(3):
    obs, *_ = env.step(env.action_space.sample())
print("MuJoCo env + top camera render OK: obs", obs.shape, "cube source", env.physics.cube_source)
env.close()
print("SAC environment ready")
