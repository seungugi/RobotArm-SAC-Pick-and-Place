"""Week 12 SAC lab (MuJoCo environment, training, evaluation).

Choose a MuJoCo OpenGL backend before mujoco is imported: a Linux machine without a
display (SSH, server, Jetson headless) renders offscreen with EGL; Windows, macOS and
Linux desktops use MuJoCo's default. Set MUJOCO_GL yourself to override.
"""
import os
import sys

if ("MUJOCO_GL" not in os.environ and sys.platform.startswith("linux")
        and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")):
    os.environ["MUJOCO_GL"] = "egl"
