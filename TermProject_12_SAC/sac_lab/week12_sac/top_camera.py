"""Top camera geometry and cube tracking shared by training and the robot node.

The real top camera captures 1920x1080 and the YOLO pipeline resizes it to 640x480,
so pixels are not square (x/3, y/2.25). The simulator renders the same 16:9 field at
640x360 and stretches it to 640x480, which reproduces that image exactly.

Pose estimated from the board calibration (TermProject_12_YOLO/calibration/camera.yaml):
the four reference corners and the red dot reproject within 0.5 px. The height above the
board (0.983 m) comes from the homography alone and is weakly determined because the camera
looks almost straight down.
"""
import cv2
import numpy as np

from .observation import CubeDetection, CUBE_SIDE, SURFACE, IMAGE_WIDTH, IMAGE_HEIGHT

RENDER_WIDTH = 640
RENDER_HEIGHT = 360
CAMERA_POSITION = np.array([0.2889, 0.0885, 0.9781])
CAMERA_XYAXES = np.array([-0.01249, 0.99949, -0.02947, -0.99982, -0.01206, 0.01451])
CAMERA_FOVY_DEG = 32.12
# A cube with less than this share of its unoccluded image area visible is not detected.
MIN_VISIBLE_FRACTION = .40
MIN_VISIBLE_PIXELS = 25
# Reference square used to build the board-plane homography (same points as the robot's calibration).
BOARD_POINTS = np.array([[.210, -.060], [.210, .060], [.330, .060], [.330, -.060]])
# Cube position when it is not detected (same rule on the robot).
VISION_HOLD_S = 3.
# Held: the jaw stopped open on an object while its command keeps closing.
GRASP_MIN_JAW = .05
GRASP_COMMAND_GAP = .10


def intrinsics(fovy_deg=CAMERA_FOVY_DEG):
    """fx, fy, cx, cy of the 640x480 image (non-square pixels)."""
    f = .5 * RENDER_HEIGHT / np.tan(np.radians(fovy_deg) / 2)
    return f, f * IMAGE_HEIGHT / RENDER_HEIGHT, IMAGE_WIDTH / 2, IMAGE_HEIGHT / 2


def project(points_world, camera_position, camera_matrix, fovy_deg=CAMERA_FOVY_DEG):
    """World points -> 640x480 pixels. camera_matrix columns are MuJoCo camera axes (right, up, back)."""
    p = np.asarray(points_world, dtype=float).reshape(-1, 3)
    rotation = np.asarray(camera_matrix, dtype=float).reshape(3, 3)
    local = (p - np.asarray(camera_position)) @ rotation
    depth = -local[:, 2]
    fx, fy, cx, cy = intrinsics(fovy_deg)
    with np.errstate(divide='ignore', invalid='ignore'):
        u = cx + fx * local[:, 0] / depth
        v = cy - fy * local[:, 1] / depth
    out = np.c_[u, v]
    out[depth <= 1e-8] = np.nan
    return out


def board_homography(camera_position, camera_matrix, fovy_deg=CAMERA_FOVY_DEG):
    """640x480 pixel -> board XY homography of this camera (the board plane is exact for a pinhole)."""
    world = np.c_[BOARD_POINTS, np.full(4, SURFACE)]
    pixels = project(world, camera_position, camera_matrix, fovy_deg)
    return cv2.getPerspectiveTransform(pixels.astype(np.float32), BOARD_POINTS.astype(np.float32)).astype(float)


def board_xy(points, homography):
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ np.asarray(homography, dtype=float).T
    if not np.isfinite(q).all() or np.any(np.abs(q[:, 2]) < 1e-10):
        return None
    return q[:, :2] / q[:, 2, None]


def detection_from_corners(corners, homography):
    """Four OBB corners in the 640x480 image -> cube detection on the board plane.

    Identical for the simulated camera and for YOLO on the robot.
    """
    p = np.asarray(corners, dtype=float).reshape(-1, 2)
    if len(p) == 0 or p.shape != (4, 2) or not np.isfinite(p).all():
        return None
    if np.any(p < 0) or np.any(p > np.array([IMAGE_WIDTH - 1, IMAGE_HEIGHT - 1])):
        return None
    xy = board_xy(p, homography)
    if xy is None:
        return None
    center, (a, b), angle = cv2.minAreaRect(xy.astype(np.float32))
    size = float(np.sqrt(a * b) / CUBE_SIDE)
    if not .25 <= size <= 4. or min(a, b) <= 0 or max(a, b) / min(a, b) > 2.5:
        return None
    return CubeDetection(np.array(center, dtype=float), float(np.deg2rad(angle)), size)


def corners_from_mask(mask, full_area):
    """Visible cube pixels (render resolution) -> OBB corners in the 640x480 image, like YOLO's box.

    Partly hidden cubes give a box around the visible part only; under
    MIN_VISIBLE_FRACTION of the unoccluded area the cube counts as not detected.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) < MIN_VISIBLE_PIXELS or full_area <= 0 or len(xs) / full_area < MIN_VISIBLE_FRACTION:
        return None
    points = np.c_[xs + .5, ys + .5].astype(np.float32)
    box = cv2.boxPoints(cv2.minAreaRect(points)).astype(float)
    box[:, 1] *= IMAGE_HEIGHT / RENDER_HEIGHT
    return np.clip(box, 0, [IMAGE_WIDTH - 1, IMAGE_HEIGHT - 1])


def holding_cube(jaw, jaw_command):
    """Jaw stopped open on an object while its command keeps closing (measured angles, rad)."""
    return bool(jaw >= GRASP_MIN_JAW and jaw_command <= jaw - GRASP_COMMAND_GAP)


class CubeTracker:
    """Cube XY given to the policy: detection, else jaw estimate while held, else the last value."""

    def __init__(self, hold_s=VISION_HOLD_S):
        self.hold_s = hold_s
        self.reset()

    def reset(self):
        self.xy = None
        self.seen = None
        self.source = 'missing'

    def update(self, now, detection, tool_xy, jaw, jaw_command):
        if detection is not None:
            self.xy = np.asarray(detection.xy, dtype=float).copy(); self.seen = now; self.source = 'detected'
        elif holding_cube(jaw, jaw_command):
            self.xy = np.asarray(tool_xy, dtype=float)[:2].copy(); self.seen = now; self.source = 'grasp_estimate'
        elif self.seen is not None and now - self.seen <= self.hold_s:
            self.source = 'last_xy'
        else:
            self.source = 'missing' if self.xy is None else 'stale'
        return self.xy, self.source
