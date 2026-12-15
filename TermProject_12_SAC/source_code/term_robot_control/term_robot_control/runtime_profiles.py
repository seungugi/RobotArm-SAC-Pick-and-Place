"""Read and validate runtime camera geometry and optional gripper settings."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .top_camera import board_xy, holding_cube

GRID = np.array([[x, y] for x in (270, 330, 390) for y in (60, 0, -60)], float) / 1000
CAMERA_FILE = "cube_grid9.json"
LOAD_FILE = "grip_load.json"


def fingerprint(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True, allow_nan=False).encode()).hexdigest()


def grip_key(joints):
    return fingerprint({k: joints[k]['gripper'] for k in
                        ('servo_id', 'sign', 'zero_offset_rad', 'limit_rad')})


def load_profile(path, kind, key):
    data = json.loads(Path(path).read_text(encoding='utf8'))
    if data.get('type') != kind or data.get('key') != key:
        raise ValueError(f"{path}: configuration mismatch, recalibrate or disable this profile")
    return data


def checked_array(values, shape):
    a = np.asarray(values, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f'expected finite measurements of shape {shape}')
    return a


def fit_camera(groups, board):
    # groups have 15 independent OBB centres per location in 640x480 space.
    uv = checked_array(groups, (9, 15, 2))
    if (uv < 0).any() or (uv > [639, 479]).any():
        raise ValueError("pixels outside 640x480")
    med = np.median(uv, axis=1)
    before = board_xy(med, board)
    if before is None or np.linalg.norm(before-GRID, axis=1).max() > .030:
        raise ValueError("point order, board or camera mismatch (>30 mm)")
    jitter = np.linalg.norm(board_xy(uv, board).reshape(uv.shape) - before[:, None], axis=2)
    p90 = np.percentile(jitter, 90, axis=1) * 1000
    if p90.max() > 3.:
        raise ValueError(f"unstable OBB at point {1+p90.argmax()}, p90 {p90.max():.2f} mm")
    def solve(mask):
        matrix, _ = cv2.findHomography(med[mask], GRID[mask], method=0)
        if matrix is None or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
            raise ValueError("degenerate homography")
        return matrix
    H = solve(np.ones(9, bool))
    err = np.linalg.norm(board_xy(med, H) - GRID, axis=1)*1000
    cv = np.array([np.linalg.norm(board_xy([med[i]], solve(np.arange(9) != i))[0]-GRID[i])
                   for i in range(9)]) * 1000
    rms = float(np.sqrt(np.mean(err**2)))
    if rms > 3 or err.max() > 5 or cv.max() > 8:
        raise ValueError(f"bad fit RMS {rms:.2f}, max {err.max():.2f}, leave-one-out {cv.max():.2f} mm")
    return H, dict(rms_mm=rms, max_mm=float(err.max()), loo_max_mm=float(cv.max()),
                   jitter_p90_mm=p90.tolist(), residual_mm=err.tolist(),
                   board_rms_mm=float(np.sqrt(np.mean(np.sum((before-GRID)**2, axis=1)))*1000))


def corrected_xy(uv, H, board_point):
    out = board_xy([uv], H)
    if out is None or np.linalg.norm(out[0] - board_point) > .030:
        return None  # never follow an extreme extrapolation
    return out[0]


def fit_load(empty, cube):
    """Rows are [measured jaw radians, commanded jaw radians, signed raw load]."""
    stats = []
    for name, rows in (('empty', empty), ('cube', cube)):
        if not 10 <= len(rows) <= 10000:
            raise ValueError(f'{name}: need 10..10000 stable samples')
        jaw, cmd, raw = checked_array(rows, (len(rows), 3)).T
        if np.max(abs(raw)) > 1.023 or np.max(abs(cmd)) > 1.8 or np.max(abs(jaw)) > 1.8:
            raise ValueError('check units, radians and signed load required')
        if np.ptp(cmd) > .04 or np.ptp(jaw) > .05 or np.max(cmd) > .02:
            raise ValueError(f'{name}: use a steady, closed target window')
        if name == 'cube' and not all(holding_cube(j, c) for j, c in zip(jaw, cmd)):
            raise ValueError('cube: jaw gap is inconsistent with a grasp')
        stats.append((np.median(jaw), np.median(cmd), np.median(raw),
                      np.percentile(abs(raw-np.median(raw)), 95)))
    (j0, c0, a, n0), (j1, c1, b, n1) = stats
    if j1-j0 < .045 or abs(c1-c0) > .04:
        raise ValueError('empty and cube jaw widths must separate at comparable commands')
    if abs(b) < .025 or abs(b-a) < max(.025, 3*max(n0, n1)):
        raise ValueError('load distributions overlap or are too close, repeat measurement')
    return dict(empty=float(a), held=float(b), jaw=float(j1),
                jaw_tol=float(min(.055, .45*(j1-j0))), target=float(c1))


SIZE = (640, 480)
WORLD = np.array([[.210,-.060],[.210,.060],[.330,.060],[.330,-.060]], dtype=np.float64)
METHOD = 'board_homography_base_top_v2'


def project(points, H):
    p = np.asarray(points, dtype=float).reshape(-1,2)
    H = np.asarray(H, dtype=float).reshape(3,3)
    q = np.c_[p, np.ones(len(p))] @ H.T
    if not np.isfinite(q).all() or np.any(np.abs(q[:,2]) < 1e-10):
        raise ValueError('Invalid perspective projection')
    return q[:,:2] / q[:,2,None]


def fit(points):
    p = np.asarray(points, dtype=float)
    if p.shape != (4,2) or not np.isfinite(p).all() or np.any(p<0) or np.any(p>=SIZE):
        raise ValueError('Four valid image points required')
    q = p.astype(np.float32)
    if not cv2.isContourConvex(q) or cv2.contourArea(q, oriented=True) < 400:
        raise ValueError('Click convex, nondegenerate TL, TR, BR, BL in that order')
    if (np.min(np.linalg.norm(p-np.roll(p,1,axis=0),axis=1))<15
        or np.mean(p[:2,1])>=np.mean(p[2:,1])
        or np.mean(p[[0,3],0])>=np.mean(p[[1,2],0])):
        raise ValueError('Wrong corner order or points too close')
    H = cv2.getPerspectiveTransform(q, WORLD.astype(np.float32))
    if not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-12:
        raise ValueError('Invalid homography')
    image_corners=np.array([[0,0],[639,0],[639,479],[0,479]])
    d=np.c_[image_corners,np.ones(4)] @ H[2]
    if np.min(np.abs(d))<1e-8 or not (np.all(d>0) or np.all(d<0)):
        raise ValueError('Perspective horizon intersects image; check clicks')
    if not np.allclose(project(p,H),WORLD,atol=1e-6):
        raise ValueError('Homography correspondence failed')
    return H


def validated_matrix(cfg, require_confirmed=True):
    if cfg.get('method')!=METHOD or cfg.get('image_size')!=list(SIZE) or (require_confirmed and cfg.get('confirmed') is not True):
        raise ValueError('Unconfirmed or incompatible board calibration')
    if not np.allclose(np.asarray(cfg['board_corners_xy_m']), WORLD, atol=1e-9):
        raise ValueError('Wrong board reference coordinates')
    H=fit(cfg['pixel_corners'])
    saved=np.asarray(cfg['pixel_to_board_xy'],dtype=float)
    if saved.shape!=(3,3) or not np.allclose(H,saved,rtol=1e-7,atol=1e-9):
        raise ValueError('Stored homography inconsistent with clicked points')
    return H
