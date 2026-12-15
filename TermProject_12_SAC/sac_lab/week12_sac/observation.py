"""20D input. Cube XY comes from the top camera in training and on the robot alike
(top_camera.py: board-plane XY of the visible cube's box; CubeTracker while hidden).
No yaw channels.
"""
from dataclasses import dataclass
import cv2
import numpy as np

from .motion_history import XYZ_SCALE
from .task_contract import PITCH_STEP

OBSERVATION_SIZE = 20
# Index 19: the policy's own last jaw action (-1..1). Without it the policy could not tell a jaw
# that is still closing past the cube width from one that has stopped on the cube (grasped).
JAW_COMMAND_INDEX = 19
DETECTED_INDEX = 9
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
XY_ORIGIN = np.array([.300, 0.])
XY_SCALE = .08
CUBE_SIDE = .025
SURFACE = -.0048495945

@dataclass(frozen=True)
class CubeDetection:
    xy: np.ndarray
    yaw: float
    apparent_size: float  # rectified apparent side / 25 mm, not true height


def pixels_to_plane(pixels, camera_position, camera_rotation, intrinsics, plane_z):
    """Undistorted RGB pixels -> intersection with fixed reference plane.

    intrinsics=(fx,fy,cx,cy); rotation maps MuJoCo camera axes (right/up/back)
    into base_link. For hardware convert OpenCV right/down/forward by diag(1,-1,-1).
    The plane is the nominal top face of a resting cube, not its actual height.
    """
    p = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    fx, fy, cx, cy = intrinsics
    rays = np.column_stack(((p[:,0]-cx)/fx, -(p[:,1]-cy)/fy, -np.ones(len(p))))
    rays = rays @ np.asarray(camera_rotation).reshape(3,3).T
    if np.any(np.abs(rays[:,2]) < 1e-9):
        return None
    origin = np.asarray(camera_position)
    t = (plane_z-origin[2])/rays[:,2]
    if np.any(t <= 0):
        return None
    return (origin + t[:,None]*rays)[:,:2]


def detect_cube(rgb, camera_position, camera_rotation, intrinsics,
                plane_z=SURFACE+CUBE_SIDE, hsv_lower=(40,75,40), hsv_upper=(90,255,255)):
    """Largest plausible green contour; no ground-truth masks or pose.

    HSV defaults match the simulated green cube; calibrate hue for the assigned
    physical cube. Input real images should be undistorted first.
    Partial occlusion may bias the contour; insufficient pixels return None.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array(hsv_lower,np.uint8), np.array(hsv_upper,np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < 20:
            break
        (_, _), (w,h), _ = cv2.minAreaRect(contour)
        if min(w,h) < 4 or max(w,h)/min(w,h) > 2.5 or cv2.contourArea(contour)/(w*h) < .50:
            continue
        xy = pixels_to_plane(contour.reshape(-1,2), camera_position, camera_rotation, intrinsics, plane_z)
        if xy is None:
            continue
        # Fit in base_link XY, not raw image axes. 4-fold symmetry removes 90-degree flips.
        center, (a,b), angle = cv2.minAreaRect(xy.astype(np.float32))
        size = float(np.sqrt(a*b)/CUBE_SIDE)
        if not np.isfinite(size) or not .25 <= size <= 4.:
            continue
        return CubeDetection(np.asarray(center), float(np.deg2rad(angle)), size)
    return None


def encode_observation(tip_xyz, jaw, goal, detection, previous_action=None, displacement=None, *, cube_xy_override=None, pitch=0., previous_pitch_action=0., pitch_delta=0., previous_jaw_action=0.):
    """Fixed 21D vector shared by simulation and the robot node.

    Without detection the size/visible channels are zero; cube_xy_override then carries
    the tracker's XY (jaw estimate while held, else the last detection).
    """
    tip = np.asarray(tip_xyz)
    robot = np.r_[(tip[:2]-XY_ORIGIN)/XY_SCALE, (tip[2]-SURFACE)/.07]
    if detection is None:
        cube_xy = np.zeros(2)
        direction = np.zeros(2)
        size_visible = np.zeros(2)
    else:
        cube_xy = (detection.xy-XY_ORIGIN)/XY_SCALE
        direction = (np.asarray(goal)-detection.xy)/XY_SCALE
        size_visible = np.array([detection.apparent_size, 1.])
    if cube_xy_override is not None:
        true_xy = np.asarray(cube_xy_override, dtype=float).reshape(2)
        cube_xy = (true_xy-XY_ORIGIN)/XY_SCALE
        direction = (np.asarray(goal)-true_xy)/XY_SCALE
    previous_action = np.zeros(3) if previous_action is None else np.asarray(previous_action).reshape(3)
    displacement = np.zeros(3) if displacement is None else np.asarray(displacement).reshape(3)
    return np.r_[robot, cube_xy, direction, jaw, size_visible, previous_action, displacement/XYZ_SCALE, pitch/(np.pi/2), previous_pitch_action, pitch_delta/PITCH_STEP, previous_jaw_action].astype(np.float32)


def observe(self, goal):
    # tip is FK from measured arm qpos, jaw is the measured joint angle.
    return encode_observation(self.tip, self.jaw, goal, self.camera_detection(),
                              self.motion_history.previous_action, self.motion_history.displacement,
                              cube_xy_override=self.cube[:2], pitch=self.pitch,
                              previous_pitch_action=self.motion_history.previous_pitch_action,
                              pitch_delta=self.motion_history.pitch_delta)
