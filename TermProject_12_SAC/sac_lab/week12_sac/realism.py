"""Real-robot effects for training (config.yaml `realism`): what the SO-101 does that the ideal
simulator did not, and what the robot reads wrong.

Servo (fitted to the real arm using recorded trajectories):
  - the command reaches the servo through arm_driver's path: a straight ramp to each new target
    over `ramp_s`, at most `max_velocity` rad/s, then a transport delay `delay_s` (bus + servo);
  - each arm servo is a position loop with gain `kp`, damping `kv`, torque limit `force` and joint
    static friction `friction`: low gain and friction give the real sag and dead band.
  Every episode multiplies kp/kv/force/friction by a factor from `scale_range` and draws the delay
  from `delay_s`, so the policy works across servos, loads and bus latencies.

Readings (drawn once per episode, as a calibration error stays fixed during a trial):
  - joint zero errors (encoder angle = true angle + bias) for the IK, the tool point and the pitch;
  - jaw reading error, as the gripper zero (it decides whether the cube is held);
  - board height error (the height the policy sees);
  - camera cube XY error, plus a small per-frame jitter;
The reward and the success test keep using the true state.
"""
from pathlib import Path

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
ARM = 5                                  # arm actuators/joints 0..4; 5 is the gripper
DRIVER_HZ = 100.                         # arm_driver control rate


def load_settings(path=None):
    config = yaml.safe_load(Path(path or ROOT / 'config.yaml').read_text()) or {}
    return config.get('realism') or {}


def _uniform(rng, bound):
    bound = np.asarray(bound, dtype=float)
    return rng.uniform(-bound, bound)


class Realism:
    def __init__(self, model, settings=None):
        self.m = model
        self.settings = load_settings() if settings is None else settings
        self.enabled = bool(self.settings.get('enabled', False))
        self.base = dict(gain=model.actuator_gainprm[:ARM, 0].copy(), bias=model.actuator_biasprm[:ARM, :3].copy(),
                         force=model.actuator_forcerange[:ARM].copy(), friction=model.dof_frictionloss[:ARM].copy())
        self.rng = np.random.default_rng(0)
        self.neutral()

    def neutral(self):
        m, b = self.m, self.base
        m.actuator_gainprm[:ARM, 0] = b['gain']; m.actuator_biasprm[:ARM, :3] = b['bias']
        m.actuator_forcerange[:ARM] = b['force']; m.dof_frictionloss[:ARM] = b['friction']
        self.delay_s = 0.; self.ramp_s = 0.; self.max_velocity = np.full(ARM, np.inf)
        self.joint_bias = np.zeros(6); self.jaw_bias = 0.; self.height_bias = 0.
        self.camera_bias = np.zeros(2); self.camera_noise = 0.
        self.camera_delay_ms = 0
        self.camera_rng = np.random.default_rng(0)
        self.jaw_max = np.inf

    def sample(self, seed):
        """Draw this episode's servo and calibration errors (deterministic per seed)."""
        self.neutral()
        if not self.enabled:
            return
        self.rng = rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 2027])
        # The real jaw stops here (joints.yaml gripper limit); the model's jaw opens further.
        self.jaw_max = float(self.settings.get('jaw_max_rad', np.inf))
        s = self.settings.get('servo', {})
        lo, hi = s.get('scale_range', [1., 1.])
        scale = lambda: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        m = self.m
        for j, name in enumerate(('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex')):
            p = s.get(name)
            if p is None:
                continue
            kp, kv = p['kp'] * scale(), p['kv'] * scale()
            m.actuator_gainprm[j, 0] = kp; m.actuator_biasprm[j, 1] = -kp; m.actuator_biasprm[j, 2] = -kv
            force = p['force'] * scale(); m.actuator_forcerange[j] = [-force, force]
            m.dof_frictionloss[j] = p['friction'] * scale()
        delay = s.get('delay_s', [0., 0.])
        self.delay_s = float(rng.uniform(*delay))
        self.ramp_s = float(s.get('ramp_s', .05))
        self.max_velocity = np.asarray(s.get('max_velocity', [1., 1., 1., 1.5, 2.]), dtype=float)
        o = self.settings.get('observation', {})
        self.joint_bias[:ARM] = _uniform(rng, o.get('joint_bias_rad', [0.] * ARM))
        self.jaw_bias = float(_uniform(rng, o.get('jaw_bias_rad', 0.)))
        self.height_bias = float(_uniform(rng, o.get('board_height_bias_m', 0.)))
        self.camera_bias = _uniform(rng, [o.get('camera_bias_m', 0.)] * 2)
        self.camera_noise = float(o.get('camera_noise_m', 0.))
        # Separate stream so changing latency does not change motors or XY jitter.
        self.camera_rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, 3989])
        self.sample_camera_delay()

    def sample_camera_delay(self):
        choices = self.settings.get('observation', {}).get('camera_delay_ms', [0])
        if (not isinstance(choices, list) or not choices or
                any(type(x) is not int or x < 0 or x % 2 for x in choices)):
            raise ValueError('camera_delay_ms must be a nonempty list of nonnegative multiples of 2 ms')
        self.camera_delay_ms = int(self.camera_rng.choice(choices)) if self.enabled else 0

    def camera_jitter(self):
        return self.rng.normal(0., self.camera_noise, 2) if self.camera_noise > 0 else np.zeros(2)
