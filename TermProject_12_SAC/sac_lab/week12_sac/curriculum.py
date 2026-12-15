"""Training-only reset wrapper. SAC itself is unmodified Stable-Baselines3.

Two kinds of training starts besides the normal folded pose:
  - ready starts: a built-in approach (true simulator state, never seen by SAC) brings the open
    jaw around the cube at a random pitch, then a new episode starts there. The policy has to
    close, confirm the grasp and finish the task. Nothing of the approach enters the replay
    buffer, and the approach never closes the jaw or touches the cube on purpose.
  - restored starts: snapshots of carry/lower/release taken from the policy's own transitions.
Evaluation and seeded resets always start normally.
"""
from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np

from .env import GOAL
from .reward import RewardState, OPEN_JAW, READY_OFFSET, approach_offset, ready_at_gap
from .task_contract import PITCH_STEP
from .motion_history import MotionHistory
from .gripper_load import SIM_FULL_SCALE


@dataclass
class SuccessState:
    integration: np.ndarray
    spawn: np.ndarray
    yaw: float
    phase: int
    tracker: object
    contact_history: object
    events: set
    peak: float
    grasp: bool
    landing: object
    scenario: str
    reward_state: object
    previous_jaw_action: float


def capture(env) -> SuccessState:
    e = env.physics
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(e.m, spec), dtype=np.float64)
    mujoco.mj_getState(e.m, e.d, state, spec)
    return SuccessState(state, e.spawn.copy(), e.yaw, e.phase,
                        copy.deepcopy(e.tracker), copy.deepcopy(e.contact_history),
                        e.events.copy(), e.peak, e.grasp, copy.deepcopy(e.landing),
                        env._scenario_name, copy.deepcopy(e.reward_state), e.previous_jaw_action)


def restore(env, state: SuccessState):
    e = env.physics
    mujoco.mj_resetData(e.m, e.d)
    mujoco.mj_setState(e.m, e.d, state.integration, mujoco.mjtState.mjSTATE_INTEGRATION)
    # A training episode gets a fresh 30-second budget; preserve grasp history,
    # one-time rewards and physical state. Rebase the landing clock if necessary.
    old_time = float(e.d.time)
    e.d.time = 0.0
    e.spawn = state.spawn.copy()
    e.yaw = state.yaw
    e.phase = state.phase
    e.tracker = copy.deepcopy(state.tracker)
    e.contact_history = copy.deepcopy(state.contact_history)
    e.events = state.events.copy()
    e.peak = state.peak
    e.grasp = state.grasp
    e.landing = copy.deepcopy(state.landing)
    e.reward_state = copy.deepcopy(state.reward_state)
    e.reward_state.start_step()
    e.previous_jaw_action = state.previous_jaw_action
    # Servo driver state (realism): continue from the restored command, no queued history.
    e.arm_command = e.d.ctrl[:5].copy()
    e.command_queue.clear()
    # Planning continues from the restored command (keeps the servos' sag compensation).
    e.last_target = e.d.ctrl[:6].copy() + e.realism.joint_bias
    # Gripper load model from the restored jaw; a restored grasp is already squeezing.
    e.gripper_load.reset(e.d.qpos[5])
    if e.reward_state.held:
        e.gripper_load.torque = SIM_FULL_SCALE
        e.gripper_load.true = 1.
    # New episode: no command or displacement has occurred since reset.
    e.motion_history = MotionHistory()
    e.ik_scale = 1.
    if e.landing.first_time is not None:
        e.landing.first_time -= old_time
    e.n = 0
    e.success = False
    e.reason = ''
    e.contact_substep = -1
    e.reward_terms = {}
    env._elapsed_steps = 0
    env._scenario_name = state.scenario
    e.realism.sample_camera_delay()
    mujoco.mj_forward(e.m, e.d)
    e.measure()
    return e.obs(), env.info(0.0)


READY_PITCH_DEG = (20., 30.)   # pitch range of ready starts (lower puts the fingers on the board)
READY_STEPS = 120               # give up the built-in approach after this many steps


def ready_start(env, rng):
    """Normal reset, then a built-in open-jaw approach to the grasp point; a fresh episode
    starts from there. Returns (obs, info) or None when the approach did not get ready."""
    env.reset()
    e = env.physics
    pitch_goal = np.deg2rad(rng.uniform(*READY_PITCH_DEG))
    last_tip = e.tip.copy()
    for _ in range(READY_STEPS):
        off = approach_offset(e)
        flat = np.linalg.norm(off[:2])
        # Come in from 2 cm above until over the cube, then to 3 mm above the grasp point so the
        # fingers stay off the board.
        target = off + np.array([0., 0., .02 if flat > .012 else .003])
        gain = .8 if np.linalg.norm(target) > .015 else .25
        a = np.zeros(5)
        a[:3] = np.clip(target / .008, -1., 1.) * gain
        a[3] = 1.
        a[4] = np.clip((pitch_goal - e.pitch) / PITCH_STEP, -1., 1.)
        e.step(a.astype(np.float32))
        moved = np.linalg.norm(e.tip - last_tip)
        last_tip = e.tip.copy()
        # The approach must not push the cube or close on it.
        if np.linalg.norm(e.cube[:2] - e.spawn[:2]) > .004 or e.reward_state.held:
            return None
        board = e.reward_state.terms.get('gripper_board', 0.) < 0
        reach = float(np.linalg.norm(approach_offset(e)))
        if (ready_at_gap(e, reach) and reach <= READY_OFFSET * .8 and e.jaw >= OPEN_JAW and not board
                and abs(e.pitch - pitch_goal) < .1 and moved < .0008):
            break
    else:
        return None
    # New episode from here: fresh reward bookkeeping and clocks; the jaw opened on the way in,
    # so the ready bonus counts as already paid and the approach as open.
    e.reward_state = RewardState()
    e.reward_state.milestones.add('ready')
    e.reward_state.paid.add('ready')
    e.reward_state.ready_open = True
    e.reward_state.start_step()
    e.phase = 0
    e.n = 0
    e.success = False
    e.reason = ''
    e.events = set()
    e.contact_substep = -1
    e.reward_terms = {}
    e.motion_history = MotionHistory()
    e.cube_tracker.reset()
    e.measure()
    env._elapsed_steps = 0
    return e.obs(), env.info(0.0)


def milestone_valid(e, phase):
    """Phase 2 carry / 3 lower: cube held in the air. Phase 4 release: held on the board."""
    if not (e.reward_state.held and e.dual):
        return False
    if phase in (2, 3):
        return not e.support and e.h > .002
    return phase == 4


class SuccessStateReplay(gym.Wrapper):
    """Cache actual carry/lower/release starts (phases 2-4) and sample at episode reset.

    No artificial resets within a transition and no change to replay buffer,
    update schedule, losses, or SAC action sampling. Validation/test use the
    unwrapped environment. Explicit seeded resets always start normally.
    """
    def __init__(self, env, enabled=True, restore_probability=0.48,
                 capacity_per_phase=120, phases=(2, 3, 4), ready_probability=0.):
        super().__init__(env)
        self.enabled = bool(enabled)
        self.probability = float(restore_probability)
        self.ready_probability = float(ready_probability)
        if not (0 <= self.probability <= 1 and 0 <= self.ready_probability <= 1):
            raise ValueError('restore_probability and ready_probability must be in [0, 1]')
        if int(capacity_per_phase) < 1 or not set(phases) <= {2, 3, 4}:
            raise ValueError('Use a positive capacity and phases 2, 3, 4 only')
        self.cache = {int(p): deque(maxlen=int(capacity_per_phase)) for p in phases}
        self.saved = dict.fromkeys(self.cache, 0)
        self.restored = dict.fromkeys(self.cache, 0)
        self.normal_resets = 0
        self.ready_starts = 0
        self.ready_failures = 0

    def reset(self, *, seed=None, options=None):
        # Gymnasium's reset initializes the environment RNG on first use.
        # An explicit seed/options is reserved for ordinary deterministic reset.
        if self.enabled and seed is None and not options:
            rng = self.env.np_random
            if self.ready_probability > 0 and rng.random() < self.ready_probability:
                started = ready_start(self.env, rng)
                if started is not None:
                    self.ready_starts += 1
                    self.start_mode = "ready"
                    return started
                self.ready_failures += 1
            available = [p for p, items in self.cache.items() if items]
            if available and rng.random() < self.probability:
                p = int(rng.choice(available))
                state = self.cache[p][int(rng.integers(len(self.cache[p])))]
                obs, info = restore(self.env, state)
                e = self.env.physics
                # A stored contact can be lost after forward/recomputation.
                # Never restart from a state that no longer satisfies the milestone.
                if milestone_valid(e, p):
                    self.restored[p] += 1
                    self.start_mode = f"restored_{p}"
                    return obs, info
        self.normal_resets += 1
        self.start_mode = "normal"
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        old = self.env.physics.phase
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["start_mode"] = self.start_mode
        e = self.env.physics
        p = e.phase
        if (self.enabled and not (terminated or truncated) and p > old
                and p in self.cache and milestone_valid(e, p)):
            self.cache[p].append(capture(self.env))
            self.saved[p] += 1
        return obs, reward, terminated, truncated, info

    def statistics(self):
        return {'enabled': self.enabled, 'restore_probability': self.probability,
                'ready_probability': self.ready_probability,
                'ready_starts': self.ready_starts, 'ready_failures': self.ready_failures,
                'normal_resets': self.normal_resets,
                'saved_by_phase': self.saved.copy(), 'restored_by_phase': self.restored.copy(),
                'cache_size_by_phase': {p: len(c) for p, c in self.cache.items()}}
