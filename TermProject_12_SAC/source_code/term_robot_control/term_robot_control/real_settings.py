"""Shared configuration for the standard SO-101 driver and SAC policy."""
from pathlib import Path

import numpy as np
import yaml

from .control import LOW, HIGH, NAMES


def config_dir():
    # A source checkout (including colcon --symlink-install) and a regular ROS install.
    source = Path(__file__).resolve().parents[1]
    if (source / "package.xml").is_file():
        return source / "config"
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory("term_robot_control")) / "config"


CONFIG_DIR = config_dir()
REAL_ARM_PATH = CONFIG_DIR / "real_arm_calibration.yaml"
JOINTS_PATH = CONFIG_DIR / "joints.yaml"
_values = yaml.safe_load(REAL_ARM_PATH.read_text(encoding="utf-8"))


def _number(key):
    value = float(_values[key])
    if not np.isfinite(value):
        raise ValueError(f"{REAL_ARM_PATH}: invalid {key}")
    return value


TIP_DX_MM = _number("tip_dx_mm")
GOAL_DX_MM = _number("goal_dx_mm")
HELD_JAW_BIAS_RAD = _number("held_jaw_bias_rad")
REFERENCE_LAG = _number("reference_lag_rad")
CUBE_DEADBAND_MM = _number("cube_deadband_mm")
CUBE_DX_MM = _number("cube_dx_mm")
CUBE_DY_MM = _number("cube_dy_mm")
CAMERA_EXTRA_DELAY_MS = _number("camera_extra_delay_ms")
ARM_RAMP_MS = _number("arm_ramp_ms")
_PROFILE_NAMES = {95: "soft", 80: "smooth", 50: "classic"}
if ARM_RAMP_MS not in _PROFILE_NAMES:
    raise ValueError(f"{REAL_ARM_PATH}: arm_ramp_ms must be 95, 80 or 50")
ARM_PROFILE = _PROFILE_NAMES[ARM_RAMP_MS]

OFFSET = np.array([_values["joint_offset_rad"][name] for name in NAMES], dtype=float)
if OFFSET.shape != (len(NAMES),) or not np.isfinite(OFFSET).all():
    raise ValueError(f"{REAL_ARM_PATH}: invalid joint_offset_rad")
OFFSET.setflags(write=False)


# ROS messages use model coordinates. The inverse below is for raw CSV columns only.
def to_model(raw):
    return np.asarray(raw,dtype=float)+OFFSET

def to_driver(q):
    return np.asarray(q,dtype=float)-OFFSET

def calibrated_limits(joints):
    base=np.array([joints['zero_offset_rad'][n] for n in NAMES],float)
    signs=np.array([joints['sign'][n] for n in NAMES])
    if not np.all(base==0.) or not np.all(signs==1):
        raise ValueError('드라이버 영점 또는 부호가 측정 때와 다릅니다. 중복 보정 방지.')
    limits=np.array([joints['limit_rad'][n] for n in NAMES],float)
    return np.maximum(LOW,to_model(limits[:,0])),np.minimum(HIGH,to_model(limits[:,1]))


STATES='/v5_measured/joint_states'
TARGETS='/v5_measured/joint_targets'

def apply_measured_config(cfg, path):
    """Apply encoder offsets to this in-memory bus config once, before bus creation."""
    settings=yaml.safe_load(Path(path).read_text(encoding="utf8"))
    low,high=calibrated_limits(settings)
    for i,n in enumerate(NAMES):
        cfg.zero_offset_rad[n]=float(OFFSET[i])
        cfg.limit_rad[n]=(float(low[i]),float(high[i]))
    print('V5 driver · 실측 영점(rad)',cfg.zero_offset_rad,flush=True)
    return cfg
