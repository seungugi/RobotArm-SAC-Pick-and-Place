"""Reward v5: the pick-and-place the user specified, judged with the real robot in mind.

Approach an open-jaw waypoint with 10 mm of fixed-finger clearance.
Once ready, the reward target follows the measured jaw angle to the original V5 contact point.
The actor, observations, IK and physical contacts do not receive a position correction.

Wanted behaviour, in order:
  1. open the jaw fully (>= OPEN_JAW; the real jaw opens to ~1.6 rad) and keep it open on the
     way to the cube;
  2. close after reaching the open waypoint with the required clearance; each premature close
     and each reopening after it costs;
     a retry at the grasp point after a failed grasp costs REGRASP_CLOSE_COST;
  3. after the grasp is confirmed (both fingers on the cube and the gripper servo squeezing,
     load >= GRASP_MIN_LOAD, for GRASP_CONFIRM_S), lift until the cube bottom is LIFT_HEIGHT
     above the board, then carry it to the goal at that height;
  4. lower it onto the board inside the goal, open the jaw and back away (retreat pays up to
     RETREAT_GAP); success, as the course defines it (TERM_PROJECT 1.3 Advanced), when after the
     release the cube rests on the board with its whole footprint in the goal square, untouched,
     for SUCCESS_STABLE_S = 2 s.
Heights only ask for what the real arm can do with margin: lifted = cube bottom >= 10 mm (the
board-height reading may be off by +-4 mm and the soft servos sag under load, so a 20-30 mm target
was missed on the real arm), set down = <= 5 mm.
Set down and release are judged by height, not by contact: at a 20-30 deg grasp the lower finger
reaches the board first, so a held cube stops 0.1-0.3 mm above it and only lands when the jaw
opens. A release counts when the hold was lost at most PLACED_HEIGHT above the board, inside the
goal, after the held cube was in the air over the goal (not dragged in along the board), and the
cube lies within RELEASE_DRIFT of where it was let go: a drop, a cube dragged or pushed into the
goal is not a placement (TERM_PROJECT: pushing or adjusting while held does not count).
Grasp angle: as level as the arm allows (20-30 deg; level 0-10 deg puts the fingers into the board
and the wrist at its limit), so the top camera keeps seeing the cube:
  - the pitch potential near the grasp point is highest at 20-30 deg (differences only);
  - grasp quality q = open approach x pitch x camera visibility scales the grasp bonus and the
    final success bonus (50 x (0.4 + 0.6 q)); pitch quality is 1 up to 30 deg and 0.1 at 60 deg.
There are no per-step costs for being near the cube.

Rules against reward hacking:
  - approach and pitch are differences of state potentials: going back gives back what was earned;
  - the lift progress term pays only for progress beyond the best reached so far in the
    episode, and going back costs: oscillating, or dropping/regrasping and repeating a stage,
    never gains;
  - carry is v3's rule: toward the goal pays while held high, away from it always costs, held or
    not, so jitter while carrying nets zero and no carry-drop-push-back cycle gains;
  - lower is the plain difference of the lower value while held, also after the cube is set down
    and until the release: jitter nets zero, lowering again needs lifting while held first, which
    costs the same, and lifting a placed cube back off the board costs what lowering earned;
  - from setting the cube down until success, the jaw touching the board is not charged (at a
    20-30 deg grasp the lower finger rests on the board when the cube does);
  - milestone bonuses are paid once per episode even when a stage is repeated (regrasp after
    release, knocked out of the goal);
  - opening the jaw while holding costs only a little (HOLD_OPEN_COST per unit of opening action,
    until the cube is lowered): a tie-breaker that keeps the jaw still once the task is learned,
    far smaller than the release credit so it does not teach "never open"; as in v3, the drop
    is what really costs: a cube lost above PLACED_HEIGHT costs
    DROP_BASE + DROP_PER_M x height, at most DROP_MAX (-13 from 4 cm);
  - release is v3's potential: on the board inside the goal after lowering, RELEASE_WEIGHT x jaw
    up to JAW_FULL_OPEN; closing again or being knocked out gives it back, so it cannot be pumped;
    from lowering until the release the approach and pitch potentials are off, so opening next to
    the cube costs nothing there;
  - carrying earns only while the cube is high (>= CARRY_MIN_HEIGHT);
  - pushing the cube before the grasp, board contact and time all cost.
All judgements use the true simulator state; the policy only sees what the robot sees.
"""
from dataclasses import dataclass, field
import numpy as np

# Judgement thresholds (metres, radians, seconds)
OPEN_JAW = 1.40                 # "fully open": reachable by the real jaw (max ~1.60 rad)
OPEN_TOLERANCE = .05
NEAR_CLOSE = (.010, .0035)      # hand potential: closing credit ramps in between these grasp-point distances
FAR_OPEN = (.010, .015)         # hand potential: the open-jaw requirement ramps in between these distances
NEAR_PITCH = (.035, .010)       # pitch potential ramps in between these grasp-point distances
TARGET_PITCH = np.deg2rad(25.)  # level grasp: 20-30 deg is the flat top of the pitch potential
READY_OFFSET = .010             # positioning tolerance around the open waypoint
APPROACH_GAP_M = .010           # cube surface to the fixed pad plane, along local +Z
CLOSED_PLANE_M = -.001          # original V5 final grasp calibration in gripperframe
READY_JAW = OPEN_JAW - OPEN_TOLERANCE
CONTACT_JAW = .21               # blend ends by this measured aperture (rad)
CLOSE_ALLOWED = .015            # closing farther than this from the grasp point is premature
GRASP_CONFIRM_S = .04           # both fingers on the cube this long = grasp confirmed
LOSE_S = .05                    # finger contact gone this long = cube no longer held
GRASP_MIN_LOAD = .50            # gripper servo load (1 = squeezing the cube; gripper_load.py)
LIFT_HEIGHT = .010              # cube bottom above the board = lifted (10 mm: a margin the real arm
                                # reaches despite servo sag and the board-height error, see below)
CARRY_MIN_HEIGHT = .010         # carrying earns only above this (same as LIFT_HEIGHT)
ARRIVE_XY = .008                # cube centre within this of the goal centre = arrived
ARRIVE_MIN_HEIGHT = .010        # arrived over the goal while still lifted
LOWER_REFERENCE = .080          # lowering credit counts heights up to this
PLACED_HEIGHT = .005            # cube bottom at most this high = on the board
RELEASE_OPEN = .50              # jaw open enough to clear the 25 mm cube
RETREAT_GAP = .020              # retreat pays until the tool point is this much farther than at release
AIRBORNE_H = .002               # cube bottom above this and not touching the board = in the air
RELEASE_DRIFT = .010            # cube moved at most this since the hold was lost = set down, not pushed
SUCCESS_STABLE_S = 2.0          # course criterion: whole footprint in the goal for 2 s
GOOD_PITCH = np.deg2rad(30.)    # grasp pitch quality 1 up to here (target band 20-30 deg) ...
BAD_PITCH = np.deg2rad(60.)     # ... falling linearly to PITCH_FLOOR here
PITCH_FLOOR = .10
GOOD_VISIBLE, BAD_VISIBLE = .90, .50
CLOSED_APPROACH_QUALITY = .30   # grasp quality factor when the jaw was not open at the cube

# Weights
APPROACH_WEIGHT = 160.          # hand potential (v3): per metre of grasp-point distance
FAR_OPEN_WEIGHT = 3.            # hand potential: per rad the jaw is below OPEN_JAW away from the cube
NEAR_CLOSE_WEIGHT = 6.          # hand potential: per rad the jaw has closed at the grasp point
JAW_FULL_OPEN = 1.6             # the real jaw opens to ~1.6 rad
PITCH_WEIGHT = 2.               # pitch potential: full value at 20-30 deg near the grasp point
READY_BONUS = 2.
JAW_DEADBAND = .10              # |jaw action| below this does not change the jaw direction
CLOSE_BONUS = 0.                # (the hand potential already pays for closing at the grasp point)
FAR_CLOSE_COST = -.50           # each close started farther than CLOSE_ALLOWED from the grasp point
REGRASP_CLOSE_COST = -.20       # each later close at the grasp point (a retry costs a little)
FAR_REOPEN_COST = -.50          # each reopening after a close that started away from the grasp point
PUSH_WEIGHT = 60.
GRASP_BONUS = 8.
LIFT_WEIGHT = 450.              # x LIFT_HEIGHT: the same 4.5 lift credit as 150 x 30 mm
LIFT_BONUS = 5.
CARRY_WEIGHT = 120.
ARRIVE_BONUS = 5.
LOWER_WEIGHT = 120.
LOWER_BONUS = 4.
RELEASE_WEIGHT = 4.
RELEASE_BONUS = 5.
RETREAT_WEIGHT = 150.
SUCCESS_BONUS = 50.
DROP_BASE = 5.                  # v3 drop cost: -(DROP_BASE + DROP_PER_M x height), at most DROP_MAX
DROP_PER_M = 200.
DROP_MAX = 15.
HOLD_OPEN_COST = -.05            # per unit of opening jaw action while holding, until lowered (weak)
DISTURB_PENALTY = -5.
EXIT_PENALTY = -10.
STEP_COST = -.025
ACTION_COST = -.006
JAW_RATE_COST = -.03
PITCH_EFFORT_COST = -.003
TIMEOUT_PENALTY = -5.

TERMS = ('approach', 'pitch', 'ready', 'close', 'cube_push', 'grasp', 'hold_open', 'lift', 'carry', 'lower',
         'release', 'retreat', 'stage_bonus', 'drop', 'disturbance', 'exit', 'success', 'timeout', 'step',
         'action', 'jaw_rate', 'pitch_effort', 'blocked_motion', 'gripper_board', 'link_board')
PHASE_NAMES = ('approach', 'lift', 'carry', 'lower', 'release', 'retreat', 'done')


def goal_error(points, goal):
    """Footprint overflow beyond the 50 mm goal square (0 = fully inside)."""
    over = np.maximum(np.max(np.abs(points[:, :2] - goal), axis=0) - .025, 0.)
    return float(np.linalg.norm(over))


def pitch_quality(pitch):
    return float(np.clip(1. - (pitch - GOOD_PITCH) / (BAD_PITCH - GOOD_PITCH) * (1. - PITCH_FLOOR), PITCH_FLOOR, 1.))


def visibility_quality(visible):
    return float(np.clip((visible - BAD_VISIBLE) / (GOOD_VISIBLE - BAD_VISIBLE), .1, 1.))


def ramp(reach, band):
    """0 at band[0], 1 at band[1], clipped (band may run either way)."""
    return float(np.clip((band[0] - reach) / (band[0] - band[1]), 0., 1.))


def fixed_pad_gap(e):
    """Signed distance to the pad plane at local z=0. Env.offset already removes
    the cube half-extent projected onto the jaw normal, including cube rotation.
    """
    return float(e.offset @ e.rot[:, 2]) + CLOSED_PLANE_M


def approach_offset(e):
    """World-space error to the open waypoint, then to the closing target."""
    # A folded arm also starts with a closed jaw. Require a valid open approach
    # before allowing the target to retreat from 10 mm to the V5 grip point.
    blend = ramp(e.jaw, (CONTACT_JAW, READY_JAW)) if e.reward_state.ready_open else 1.
    return e.offset - e.rot[:, 2] * ((APPROACH_GAP_M - CLOSED_PLANE_M) * blend)


def ready_at_gap(e, reach):
    return (e.jaw >= READY_JAW and not e.touch and reach <= READY_OFFSET
            and fixed_pad_gap(e) >= APPROACH_GAP_M - 1e-9)


def hand_potential(e, reach=None):
    """Reward progress toward the waypoint and subsequent closing, by differences."""
    if reach is None:
        reach = float(np.linalg.norm(approach_offset(e)))
    near = ramp(reach, NEAR_CLOSE)
    far = ramp(reach, FAR_OPEN)
    # Until the waypoint is reached, closing early cannot collect closing credit.
    # At jaw >= READY_JAW both forms agree, avoiding a potential jump on entry.
    deficit = max(0., OPEN_JAW - e.jaw)
    credit = max(0., JAW_FULL_OPEN - e.jaw)
    if not e.reward_state.ready_open:
        credit = min(credit, JAW_FULL_OPEN - READY_JAW)
        deficit = max(far * deficit, READY_JAW - e.jaw)
    else:
        deficit *= far
    return -APPROACH_WEIGHT * reach - FAR_OPEN_WEIGHT * deficit + near * NEAR_CLOSE_WEIGHT * credit


def pitch_potential(e, reach=None):
    """Near the grasp point: highest at 20-30 deg, falling to 0 at 55 deg off that band."""
    if reach is None:
        reach = float(np.linalg.norm(approach_offset(e)))
    near = ramp(reach, NEAR_PITCH)
    off = max(0., abs(e.pitch - TARGET_PITCH) - np.deg2rad(5.))
    return PITCH_WEIGHT * near * (1. - min(1., off / np.deg2rad(50.)))


def goal_distance(e):
    return float(np.linalg.norm(e.cube[:2] - e.goal_xy))


def tool_distance(e):
    return float(np.linalg.norm(e.tip - e.cube))


def lower_value(e):
    # Centring keeps paying all the way to the goal centre (not only to ARRIVE_XY): margin for the
    # real camera bias (+-5 mm) and a turned cube, whose corners leave the 50 mm square sooner.
    return (-CARRY_WEIGHT * goal_distance(e)
            - LOWER_WEIGHT * min(max(0., e.h), LOWER_REFERENCE))


def release_value(e):
    """v3 release potential: opening credit only on the board inside the goal after lowering."""
    s = e.reward_state
    if 'lower' in s.milestones and e.inside and e.h <= PLACED_HEIGHT:
        return RELEASE_WEIGHT * min(max(0., e.jaw), JAW_FULL_OPEN)
    return 0.


def snapshot(e):
    """State values at the start of a policy step; the progress terms are their differences."""
    s = e.reward_state
    reach = float(np.linalg.norm(approach_offset(e)))
    return dict(held=s.held, released=s.released, reach=reach,
                can_close=s.ready_open and reach <= CLOSE_ALLOWED and
                          (e.jaw < READY_JAW or ready_at_gap(e, reach)),
                h=max(0., e.h), goal=goal_distance(e), lower=lower_value(e), xy=e.cube[:2].copy(),
                jaw=e.jaw, tool=tool_distance(e), milestones=set(s.milestones),
                hand=hand_potential(e, reach), pitch=pitch_potential(e, reach), release=release_value(e))


@dataclass
class RewardState:
    grasp_time: float = 0.
    lost_time: float = 0.
    lost_h: float = 0.
    lost_xy: object = None                      # cube XY when the fingers last left it
    carried_in: bool = False                    # held cube was in the air over the goal since it last
                                                # sat outside it: set down after a carry, not dragged in
    held: bool = False
    ready_open: bool = False
    jaw_direction: int = 0                      # last jaw action direction: +1 open, -1 close, 0 none yet
    close_at_grasp: bool = False                # the last close started at the grasp point
    quality: float = 0.
    milestones: set = field(default_factory=set)
    paid: set = field(default_factory=set)      # bonuses already paid this episode (stages may repeat)
    best_lift: float = 0.                       # progress high-water marks: progress pays once,
    best_goal: float = None                     # going back costs, and earning the same progress
    best_lower: float = None                    # again after a regrasp or a repeated stage pays nothing
    released: bool = False
    release_xy: object = None
    release_tool: float = 0.
    touched_after_release: bool = False
    disturbed: bool = False
    stable_time: float = 0.
    success: bool = False
    terms: dict = field(default_factory=dict)

    def start_step(self):
        self.terms = dict.fromkeys(TERMS, 0.)

    def sample(self, e, dt, previous_h):
        """Every 2 ms physics step: grasp confirmation, loss, release and success timing."""
        t = self.terms
        h = max(0., e.h)
        squeezing = e.gripper_load.true >= GRASP_MIN_LOAD
        self.grasp_time = self.grasp_time + dt if (e.dual and squeezing) else 0.
        if not self.held and self.grasp_time >= GRASP_CONFIRM_S - 1e-9:
            self.held = True; self.lost_time = 0.
        elif self.held:
            if e.dual:
                self.lost_time = 0.
            else:
                if self.lost_time == 0.:
                    self.lost_h = max(h, max(0., previous_h)); self.lost_xy = e.cube[:2].copy()
                self.lost_time += dt
                if self.lost_time >= LOSE_S - 1e-9:
                    self.held = False; self.grasp_time = 0.
                    if self.lost_h > PLACED_HEIGHT:
                        t['drop'] -= min(DROP_MAX, DROP_BASE + DROP_PER_M * self.lost_h)
        # Carried in: the held cube was off the board inside the goal. A cube on the board or loose
        # outside the goal clears it, so dragging it in along the board or pushing it in does not count.
        if self.held and e.inside and h > AIRBORNE_H and not e.support:
            self.carried_in = True
        elif not e.inside and (not self.held or h <= PLACED_HEIGHT):
            self.carried_in = False
        # Release: set down in the goal (held at most PLACED_HEIGHT above the board there), fingers
        # off the cube, jaw open, and the cube still where it was let go.
        if ('lower' in self.milestones and not self.released and not self.held and not e.dual
                and not e.touch and e.support and e.inside and h <= PLACED_HEIGHT and e.jaw >= RELEASE_OPEN
                and self.carried_in and self.lost_h <= PLACED_HEIGHT and self.lost_xy is not None
                and float(np.linalg.norm(e.cube[:2] - self.lost_xy)) <= RELEASE_DRIFT):
            self.released = True; self.release_xy = e.cube[:2].copy(); self.release_tool = tool_distance(e)
            self.touched_after_release = False; self.disturbed = False; self.stable_time = 0.
        if self.released:
            self.touched_after_release |= bool(e.touch or e.dual)
            moved = float(np.linalg.norm(e.cube[:2] - self.release_xy))
            if self.touched_after_release and not self.disturbed and moved > .003:
                t['disturbance'] += DISTURB_PENALTY; self.disturbed = True
            if not e.inside or e.dual:
                # Knocked out of the goal or grasped again: back to an earlier stage.
                if not e.inside:
                    t['exit'] += EXIT_PENALTY
                self.released = False; self.stable_time = 0.
                self.milestones.discard('lower'); self.milestones.discard('arrive')
            else:
                settled = (e.support and not e.touch and h <= PLACED_HEIGHT
                           and e.linear_speed < .02 and e.angular_speed < .5)
                self.stable_time = self.stable_time + dt if settled else 0.
                self.success = self.stable_time >= SUCCESS_STABLE_S - 1e-9


def phase_of(e):
    s = e.reward_state
    if s.success:
        return 6
    if s.released:
        return 5
    if not s.held:
        return 0
    if 'lower' in s.milestones:
        return 4
    if 'arrive' in s.milestones:
        return 3
    if 'lift' in s.milestones:
        return 2
    return 1


def milestone(s, name, value):
    """Mark a stage reached; its bonus is paid only the first time in the episode."""
    s.milestones.add(name)
    if name in s.paid:
        return 0.
    s.paid.add(name)
    return value


def progress(value, before, best):
    """Progress term for a value that should rise: a fall costs, a rise pays only above the best
    value reached so far in the episode. Returns (reward, new best)."""
    if value < before:
        return value - before, best
    gain = max(0., value - max(best, before))
    return gain, max(best, value)


def transition_reward(e, old, action, before, phases):
    s = e.reward_state; t = s.terms
    a = np.asarray(action, dtype=float)
    h = max(0., e.h); d = goal_distance(e)
    done = before['milestones']

    if (not before['held'] and not s.held and not s.released and not before['released']
            and 'lower' not in done):
        reach = float(np.linalg.norm(approach_offset(e)))
        t['approach'] += hand_potential(e, reach) - before['hand']
        t['pitch'] += pitch_potential(e, reach) - before['pitch']
        t['cube_push'] -= PUSH_WEIGHT * float(np.linalg.norm(e.cube[:2] - before['xy']))
        if ready_at_gap(e, reach):
            s.ready_open = True
            t['ready'] += milestone(s, 'ready', READY_BONUS)
        # Jaw direction changes before the grasp (against opening and closing while approaching).
        # A close is the moment the jaw action turns to closing. A close started away from the grasp
        # point, and reopening after it, each cost; a later close at the grasp point (a retry after
        # a failed grasp) costs a little, and reopening after it is free.
        direction = 1 if a[3] > JAW_DEADBAND else (-1 if a[3] < -JAW_DEADBAND else 0)
        if direction == -1 and s.jaw_direction != -1:
            s.close_at_grasp = before['can_close']
            if not s.close_at_grasp:
                t['close'] += FAR_CLOSE_COST
            elif 'close' in s.paid:
                t['close'] += REGRASP_CLOSE_COST
            else:
                t['close'] += milestone(s, 'close', CLOSE_BONUS)
        elif direction == 1 and s.jaw_direction == -1 and not s.close_at_grasp:
            t['close'] += FAR_REOPEN_COST

    if abs(a[3]) > JAW_DEADBAND:
        s.jaw_direction = 1 if a[3] > 0 else -1

    if s.held and 'grasp' not in s.milestones:
        # 3. First confirmed grasp. Its quality also scales the final success bonus.
        s.quality = max(.05, (1. if s.ready_open else CLOSED_APPROACH_QUALITY)
                        * pitch_quality(e.pitch) * visibility_quality(e.visible_fraction))
        t['grasp'] += milestone(s, 'grasp', GRASP_BONUS * s.quality)

    if 'lift' in done and 'arrive' not in done and not (before['held'] and s.held) and d > before['goal']:
        # Carry stage, cube not held: it moving away from the goal costs as in carrying.
        t['carry'] += CARRY_WEIGHT * (before['goal'] - d)

    if (before['held'] or s.held) and 'lower' not in done:
        # Weak tie-breaker against a jaw target creeping open while holding; the drop cost and
        # the lost carry/lower credit do the real work, as in v3.
        t['hold_open'] += HOLD_OPEN_COST * max(0., float(a[3]))

    if before['held'] and s.held:
        if 'lift' not in done:
            gain, s.best_lift = progress(min(h, LIFT_HEIGHT), min(before['h'], LIFT_HEIGHT), s.best_lift)
            t['lift'] += LIFT_WEIGHT * gain
            if h >= LIFT_HEIGHT:
                t['stage_bonus'] += milestone(s, 'lift', LIFT_BONUS)
        elif 'arrive' not in done:
            # v3 carry: toward the goal pays while the cube is held (and here also only while high,
            # against dragging); away from it always costs, held or not (see below). Jitter while
            # held therefore nets zero, and moving the cube back while not held to carry it again
            # loses more than it earns.
            if d > before['goal'] or (h >= CARRY_MIN_HEIGHT and before['h'] >= CARRY_MIN_HEIGHT):
                t['carry'] += CARRY_WEIGHT * (before['goal'] - d)
            if d <= ARRIVE_XY and h >= ARRIVE_MIN_HEIGHT:
                t['stage_bonus'] += milestone(s, 'arrive', ARRIVE_BONUS)
        else:
            # Lowering is a plain difference of the lower value while held, like carry: jitter nets
            # zero, and lowering again needs lifting while held first, which costs the same. It stays
            # on after the cube is set down, until the release (as v3 charged every upward motion
            # once lowering started): lifting a placed cube back off the board costs what lowering
            # earned, so the release happens on the board, not as a drop from a few millimetres.
            t['lower'] += lower_value(e) - before['lower']
        if 'lift' in done and 'lower' not in done and h <= PLACED_HEIGHT and e.inside and s.carried_in:
            # Set down while held: by height (the cube hovers 0.1-0.3 mm above the board until the
            # jaw opens) and also when it was lowered before reaching ARRIVE_XY at carry height.
            t['stage_bonus'] += milestone(s, 'lower', LOWER_BONUS)

    t['release'] += release_value(e) - before['release']
    if s.released and not before['released']:
        t['stage_bonus'] += milestone(s, 'release', RELEASE_BONUS)
    if s.released and before['released']:
        gap = lambda tool: min(max(tool - s.release_tool, 0.), RETREAT_GAP)
        t['retreat'] += RETREAT_WEIGHT * (gap(tool_distance(e)) - gap(before['tool']))

    if 'lower' in s.milestones and not s.success:
        # With the cube set down at a level-ish grasp the lower finger rests on the board; charging
        # that contact pushed the policy to lift the placed cube instead of releasing it.
        t['gripper_board'] = 0.
    t['step'] = STEP_COST
    t['action'] = ACTION_COST * float(np.dot(a[:4], a[:4]))
    t['jaw_rate'] = JAW_RATE_COST * float((a[3] - e.previous_jaw_action) ** 2)
    t['pitch_effort'] = PITCH_EFFORT_COST * float(a[4] ** 2)
    e.phase = phase_of(e)
    if s.success:
        e.reason = 'success'; t['success'] = SUCCESS_BONUS * (.4 + .6 * s.quality)
    elif e.n >= 15000:
        e.reason = 'timeout_' + phases[min(e.phase, len(phases) - 1)]; t['timeout'] = TIMEOUT_PENALTY
    e.reward_terms = {k: float(v) for k, v in t.items()}
    return float(sum(e.reward_terms.values()))
