"""Cartesian command/encoder feedback, independent of contact and task phase."""
import numpy as np

XYZ_SCALE = .008  # meters per normalized action, each axis
MIN_COMMAND_M = .001
MIN_PROGRESS_RATIO = .20
CONSECUTIVE_STEPS = 3
DIRECTION_COS = float(np.cos(np.deg2rad(30.)))
BLOCKED_PENALTY = -.5


def settings():
    return dict(xyz_scale_m=XYZ_SCALE, min_command_m=MIN_COMMAND_M,
                min_progress_ratio=MIN_PROGRESS_RATIO, consecutive_steps=CONSECUTIVE_STEPS,
                same_direction_cos=DIRECTION_COS, penalty=BLOCKED_PENALTY,
                reference='requested_xyz_before_workspace_or_joint_limits')


class MotionHistory:
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous_action = np.zeros(3)
        self.previous_pitch_action = 0.
        self.pitch_delta = 0.
        self.displacement = np.zeros(3)
        self.blocked_steps = 0
        self.blocked_direction = None
        self.progress_ratio = None

    def update_pitch(self, action, before, after):
        self.previous_pitch_action = float(np.clip(action,-1.,1.))
        self.pitch_delta = float(after-before)

    def update(self, action_xyz, before_tip, after_tip, *, full_step=True):
        """Compare requested displacement with measured FK along its direction.

        Use the requested command before clipping to catch repeated workspace
        limit commands too. Both positions must refer to the same FK tool point.
        Incomplete terminal control intervals cannot trigger the penalty.
        """
        self.previous_action = np.clip(np.asarray(action_xyz, dtype=float).reshape(3), -1., 1.)
        self.displacement = np.asarray(after_tip, dtype=float).reshape(3) - np.asarray(before_tip, dtype=float).reshape(3)
        command = self.previous_action * XYZ_SCALE
        magnitude = float(np.linalg.norm(command))
        self.progress_ratio = None
        if not full_step or magnitude < MIN_COMMAND_M:
            self.blocked_steps = 0
            self.blocked_direction = None
            return 0.
        direction = command / magnitude
        self.progress_ratio = float(np.dot(self.displacement, direction) / magnitude)
        if self.progress_ratio >= MIN_PROGRESS_RATIO:
            self.blocked_steps = 0
            self.blocked_direction = None
            return 0.
        # A new direction starts a new streak, rather than punishing exploration.
        if self.blocked_direction is None or np.dot(self.blocked_direction, direction) < DIRECTION_COS:
            self.blocked_steps = 0
            self.blocked_direction = direction.copy()
        self.blocked_steps += 1
        return BLOCKED_PENALTY if self.blocked_steps >= CONSECUTIVE_STEPS else 0.
