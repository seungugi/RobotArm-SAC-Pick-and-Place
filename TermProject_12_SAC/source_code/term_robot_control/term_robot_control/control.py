"""Exact training geometry and Jacobian controller; no MuJoCo dependency."""
import math

import numpy as np
from .chain_data import CHAIN,LIMITS
from .observation import CUBE_SIDE, SURFACE
from .clearance_data import HULLS, MOVING
from .motion_history import XYZ_SCALE
from .task_contract import FOLDED, WORK_LOW, WORK_HIGH, PITCH_STEP, PITCH_MIN, PITCH_MAX, ACTION_SIZE
NAMES=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')
TOOL=np.array([-.005,0.,.0145])
SPEED=np.array([1.,1.,1.,1.5,2.,2.]); SCALE=np.array([XYZ_SCALE]*3+[.22,PITCH_STEP])
LOW,HIGH=np.array(LIMITS).T
GOAL=np.array([.390,0.]); DT=.1

def rotation(quat):
    w,x,y,z=np.asarray(quat)/np.linalg.norm(quat)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)], [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)], [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
FIXED=[(np.array(c['pos']),rotation(c['quat']),c['joint']) for c in CHAIN]
def frame(q):
    p=np.zeros(3); R=np.eye(3); origins=[]; axes=[]; i=0
    for xyz,r,j in FIXED:
        p=p+R@xyz; R=R@r
        if j:
            origins.append(p.copy()); axes.append(R[:,2].copy()); c,s=np.cos(q[i]),np.sin(q[i]); i+=1
            R=R@np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    tip=p+R@TOOL
    jr=np.array(axes).T; jp=np.cross(np.array(axes),tip-np.array(origins)).T
    return tip,R,jp,jr

def tip(q): return frame(q)[0]

# The pitch is the elevation of the tool x-axis, positive downward.
def pitch_from_rotation(R):
    return float(np.arctan2(-R[2,0], np.hypot(R[0,0], R[1,0])))

def pitch(q): return pitch_from_rotation(frame(q)[1])

def _rz(angle):
    c,s=np.cos(angle),np.sin(angle)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])

HULL_ARRAYS=tuple(np.asarray(h) for h in HULLS)
MOVING_POS=np.asarray(MOVING[0]); MOVING_ROT=rotation(MOVING[1])

def clearance(q, *, board_z_m=SURFACE):
    """Minimum height above board for each moving collision body.

    Mesh hull vertices give the exact lowest local support point against a
    horizontal plane (up to CAD accuracy). Not a general obstacle checker.
    """
    p=np.zeros(3); R=np.eye(3); z=[]; i=0
    for xyz,r,j in FIXED[:-1]:
        p=p+R@xyz; R=R@r
        if j:
            R=R@_rz(q[i]); z.append(float(p[2]+np.min(np.einsum('ij,j->i',HULL_ARRAYS[i],R[2])))-board_z_m); i+=1
    p=p+R@MOVING_POS; R=R@MOVING_ROT@_rz(q[5])
    z.append(float(p[2]+np.min(np.einsum('ij,j->i',HULL_ARRAYS[5],R[2])))-board_z_m)
    return np.asarray(z)

# Submillimetre tolerance only for mesh/floating-point accuracy; real operation
# requires confirmed geometry and a clear workspace. Allow retreat from an
# already low pose, never a new penetration or deeper penetration.
FLOOR_MARGIN = .0005

def board_settings(config, *, required=False):
    """Keep the measured collision plane separate from the actor observation."""
    height = config.get("board_surface_z_m")
    if height is None:
        if required:
            raise ValueError("Measure board_surface_z_m in the robot FK frame in joints.yaml")
        return {}
    margin = config.get("board_clearance_margin_m", .003)
    for name, value in (("board_surface_z_m", height), ("board_clearance_margin_m", margin)):
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number in metres")
    if margin < FLOOR_MARGIN:
        raise ValueError("board_clearance_margin_m must be at least 0.0005 m")
    # z_offset: how much higher the measured board is than the training board. Workspace
    # heights and the policy's height observation are shifted by it so the policy works
    # relative to the real board.
    return {"board_z_m": height, "margin": margin, "z_offset": float(height) - SURFACE}


def workspace(mock=False, z_offset=0.):
    """Tool-point box in the FK frame, with heights relative to the (measured) board."""
    lo=WORK_LOW.copy(); hi=WORK_HIGH.copy()
    if mock: lo[2]=SURFACE+.040
    lo[2]+=z_offset; hi[2]+=z_offset
    return lo,hi


def path_safe(q,target,*,mock=False,margin=FLOOR_MARGIN,board_z_m=SURFACE,z_offset=0.):
    q=np.asarray(q); target=np.asarray(target)
    lo,hi=workspace(mock,z_offset)
    start=tip(q); c0=clearance(q, board_z_m=board_z_m)
    lower=np.minimum(lo,start); upper=np.maximum(hi,start)
    # For an already out-of-bounds pose only non-worsening escape is permitted.
    # Use small joint increments and account for the moving jaw geometry too.
    floor=np.minimum(c0,margin)-1e-7
    n=max(5,int(np.ceil(np.max(np.abs(target-q))/.025))+1)
    for u in np.linspace(0,1,n)[1:]:
        x=q+(target-q)*u; p=tip(x)
        if np.any(p<lower-1e-6) or np.any(p>upper+1e-6) or np.any(clearance(x, board_z_m=board_z_m)<floor): return False
    return True


def bounded_dls(j,dx,lo,hi):
    # Solve a box-constrained damped least-squares increment. Per-joint
    # bounds are handled inside the solve, not by clipping an infeasible IK
    # solution afterwards (particularly important at the folded singularity).
    H=j.T@j+np.eye(5)*2e-5; g=j.T@dx
    x=np.clip(np.linalg.solve(H,g),lo,hi)
    # Coordinate descent is monotonic on this strictly convex quadratic.
    # A small free-variable polish reduces residual coupling near limits.
    for _ in range(30):
        old=x.copy()
        for i in range(5):
            x[i]=np.clip(x[i]+(g[i]-H[i]@x)/H[i,i],lo[i],hi[i])
        free=np.flatnonzero((x>lo+1e-7)&(x<hi-1e-7))
        if len(free):
            step=np.linalg.solve(H[np.ix_(free,free)],(g-H@x)[free])
            x[free]=np.clip(x[free]+step,lo[free],hi[free])
        if np.max(np.abs(x-old))<1e-6: break
    return x


# Step scale reported for a pitch-recovery step (tool point held, pitch turned back into range).
PITCH_RECOVERY_SCALE=.01


def pitch_goal(current,a4,gain=1.):
    """Gripper pitch for this step: the policy's change, kept inside [PITCH_MIN, PITCH_MAX].

    In training the pitch never leaves that range. On the real arm the measured pose can (servo
    lag or sag); the old rule then held the pitch where it was, every IK step still moved it a
    hair further out, the guard refused it, and the arm froze for the rest of the trial. Out of
    range, the goal now heads back toward the range by at most one pitch step."""
    step=PITCH_STEP*gain
    goal=float(np.clip(current+a4*step,PITCH_MIN,PITCH_MAX))
    if PITCH_MIN<=current<=PITCH_MAX:
        return goal
    return float(np.clip(goal,current-step,current+step))


def motor_target(q,a,*,gain=1.,mock=False,low=LOW,high=HIGH,jaw_reference=None,z_offset=0.):
    q=np.asarray(q,dtype=float); a=np.clip(np.asarray(a,dtype=float),-1,1)
    if q.shape!=(6,) or a.shape!=(ACTION_SIZE,) or not np.isfinite(q).all() or not np.isfinite(a).all(): raise ValueError('invalid q/action')
    p,R,jp,jr=frame(q)
    lo,hi=workspace(mock,z_offset)
    xyz=np.clip(p+a[:3]*SCALE[:3]*gain,lo,hi)
    current=pitch_from_rotation(R)
    # Relative angle from measured pose; no automatic snap to 20 degrees.
    desired=pitch_goal(current,a[4],gain)
    # Exact first-order pitch Jacobian, regularised near vertical. Roll axis
    # stays horizontal so the fixed/moving jaws retain their grasp alignment.
    cos=max(.12,float(np.hypot(R[0,0],R[1,0])))
    jpitch=-(np.cross(R[:,0],[0.,0.,1.])@jr)/cos
    j=np.vstack([jp,.075*jpitch,.10*(np.cross(R[:,2],[0.,0.,1.])@jr)])
    dx=np.r_[xyz-p,.075*(desired-current),-.10*R[2,2]]
    speed=.095*SPEED[:5]*gain
    # Use physical joint bounds and the tighter calibrated hardware bounds.
    lower=np.maximum(np.maximum(LOW[:5],low[:5])-q[:5],-speed)
    upper=np.minimum(np.minimum(HIGH[:5],high[:5])-q[:5],speed)
    if np.any(lower>upper): return q.copy()
    dq=bounded_dls(j,dx,lower,upper)
    target=q+np.r_[dq,0.]
    # Preserve the existing incremental actuator-command semantics for the
    # gripper: zero action retains closing preload, even when the cube blocks
    # measured jaw motion. XYZ/pitch use measured joints for path safety.
    target[5]=(q[5] if jaw_reference is None else float(jaw_reference))+SCALE[3]*a[3]*gain
    target=np.clip(target,np.maximum(LOW,low),np.minimum(HIGH,high))
    return target


def guarded_target(q,a,*,gain=1.,mock=False,low=LOW,high=HIGH,jaw_reference=None,
                   board_z_m=SURFACE,margin=FLOOR_MARGIN,z_offset=0.):
    q=np.asarray(q,dtype=float)
    target=motor_target(q,a,gain=gain,mock=mock,low=low,high=high,jaw_reference=jaw_reference,z_offset=z_offset)
    start_p,R,*_=frame(q); start_pitch=pitch_from_rotation(R)
    lo,hi=workspace(mock,z_offset)
    a=np.clip(np.asarray(a),-1,1)
    desired_p=np.clip(start_p+a[:3]*XYZ_SCALE*gain,lo,hi)
    desired_pitch=pitch_goal(start_pitch,a[4],gain)
    def objective(p,R):
        return float(np.sum((p-desired_p)**2)+(.075*(pitch_from_rotation(R)-desired_pitch))**2+(.10*R[2,2])**2)
    initial=objective(start_p,R)
    # Try shorter steps; never synthesize a direction or pitch command.
    for scale in (1.,.5,.25,.125,.0625):
        x=q+(target-q)*scale
        p,R,*_=frame(x); delta=pitch_from_rotation(R)-start_pitch
        if abs(delta)>PITCH_STEP*gain+1e-6: continue
        if not min(PITCH_MIN,start_pitch)-1e-6<=start_pitch+delta<=max(PITCH_MAX,start_pitch)+1e-6: continue
        if objective(p,R)>initial+1e-10: continue
        if path_safe(q,x,mock=mock,board_z_m=board_z_m,margin=margin,z_offset=z_offset): return x,scale
    if not PITCH_MIN<=start_pitch<=PITCH_MAX:
        # Real arm only (training never leaves the range): near a vertical gripper the position
        # part of the IK step can still push the pitch further out, so every step above failed.
        # Hold the tool point and turn the pitch one step back toward the range instead.
        back=np.zeros_like(a); back[4]=-1. if start_pitch>PITCH_MAX else 1.
        x=motor_target(q,back,gain=gain,mock=mock,low=low,high=high,jaw_reference=jaw_reference,z_offset=z_offset)
        excess=lambda v: max(v-PITCH_MAX,PITCH_MIN-v,0.)
        p,R,*_=frame(x)
        if (excess(pitch_from_rotation(R))<excess(start_pitch)-1e-4
                and path_safe(q,x,mock=mock,board_z_m=board_z_m,margin=margin,z_offset=z_offset)):
            return x,PITCH_RECOVERY_SCALE
    return q.copy(),0.

APPROACH_JAW_RAD = .72
GRASP_POSITION_TOLERANCE_M = .010


def pickup_approach_action(q, action, detection, jaw_reference, gain, board_z_m):
    """Open monotonically toward the training approach width until aligned."""
    action = action.copy()
    p, rotation, *_ = frame(q)
    jaw_x, jaw_y, jaw_z = (row[2] for row in rotation)
    cos_yaw, sin_yaw = math.cos(detection.yaw), math.sin(detection.yaw)
    half_side = CUBE_SIDE * .5
    half_width = half_side * (
        abs(jaw_x * cos_yaw + jaw_y * sin_yaw)
        + abs(-jaw_x * sin_yaw + jaw_y * cos_yaw)
    )
    jaw_offset = -.001 + half_width - TOOL[2]
    grasp_x = p[0] + jaw_x * jaw_offset
    grasp_y = p[1] + jaw_y * jaw_offset
    grasp_z = p[2] + jaw_z * jaw_offset
    xy_error = math.hypot(detection.xy[0] - grasp_x, detection.xy[1] - grasp_y)
    z_error = board_z_m + half_side - grasp_z
    close_enough = math.hypot(xy_error, z_error) <= GRASP_POSITION_TOLERANCE_M
    jaw_open = abs(q[5] - APPROACH_JAW_RAD) <= .05
    if close_enough and jaw_open and action[3] < 0.:
        return action, True

    jaw_step = SCALE[3] * gain
    action[3] = min(1., max(-1., (APPROACH_JAW_RAD - jaw_reference) / jaw_step))
    # Allow approach from above but prevent the next commanded descent below
    # cube-top level while horizontal alignment or jaw opening is pending.
    aligned_xy = xy_error <= GRASP_POSITION_TOLERANCE_M
    if not aligned_xy or not jaw_open:
        available = grasp_z - (board_z_m + CUBE_SIDE)
        if action[2] < 0.:
            action[2] = max(action[2], min(0., -available / (XYZ_SCALE * gain)))
    return action, False


READY = FOLDED.copy()
