"""Shared observation and motion contract; all positions metres, joints radians."""
import numpy as np
ENVIRONMENT_VERSION = 'advanced_pick_place_topcam20_loadgrasp_levelgrasp_openonce_realservo_sb3_v5'
# Recovered from prior conversation; verify against the actual six /joint_states values before torque.
FOLDED = np.array([0.042951, -1.498699, 1.478757, 0.898913, 1.616816, 0.003068], dtype=float)
WORK_LOW = np.array([.180,-.11,-.0048495945+.010])
WORK_HIGH = np.array([.424,.11,.135])

PITCH_STEP = np.deg2rad(5.)
PITCH_MIN = np.deg2rad(-60.)
PITCH_MAX = np.deg2rad(75.)
ACTION_SIZE = 5
