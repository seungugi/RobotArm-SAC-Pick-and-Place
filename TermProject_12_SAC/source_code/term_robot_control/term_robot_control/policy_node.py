"""Real SAC policy node. Start the arm driver and YOLO separately.
Reads config/real_arm_calibration.yaml. Only --execute enables motor target publication.
"""
import os
from pathlib import Path
def project_root():
    for folder in Path(__file__).resolve().parents:
        if (folder/'TermProject_12_SAC').is_dir() and (folder/'TermProject_12_YOLO').is_dir():
            return folder
    return Path(os.environ.get('PROJECT_ROOT',os.getcwd())).resolve()

ROOT=project_root()
SAC=ROOT/'TermProject_12_SAC'
YOLO=ROOT/'TermProject_12_YOLO'
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse,csv,time,json
import numpy as np
import yaml
from term_robot_control.actor import Actor,file_sha
from term_robot_control.control import (
    APPROACH_JAW_RAD, DT, GOAL, HIGH, LOW, NAMES, READY,
    board_settings, clearance, guarded_target, path_safe, pickup_approach_action,
    pitch, tip, workspace,
)
from term_robot_control.guards import backstop_safe
from term_robot_control.motion_history import MotionHistory
from term_robot_control.observation import encode_observation,SURFACE,OBSERVATION_SIZE,DETECTED_INDEX
from term_robot_control.task_contract import ENVIRONMENT_VERSION
from term_robot_control.top_camera import holding_cube as jaw_holds_cube
from term_robot_control.vision_adapter import Camera,mock_detection
from term_robot_control.runtime_profiles import LOAD_FILE, fit_load, grip_key, load_profile
from collections import deque
from dataclasses import replace

from .real_settings import (
    JOINTS_PATH, REAL_ARM_PATH, CUBE_DEADBAND_MM, CUBE_DX_MM, CUBE_DY_MM, CAMERA_EXTRA_DELAY_MS,
    OFFSET, STATES, TARGETS, TIP_DX_MM, GOAL_DX_MM, HELD_JAW_BIAS_RAD,
    REFERENCE_LAG, calibrated_limits, to_driver,
)


# Arm joints only; the gripper legitimately lags its command while squeezing the cube.
# The planning reference never runs more than REFERENCE_LAG ahead of the measured pose; only
# an arm this far from its command (jammed or pushed away) stops the trial.
JAM_LIMIT=.5
# Measured tool point outside the workspace box by more than this is reported (no stop), m.
RUNAWAY_TOLERANCE=.010
WARNING_PERIOD_S=2.
# Homing from a pose near the board: first lift the tool point straight up until every
# body is this far above the board, then move to the ready pose in joint space.
HOME_LIFT_CLEARANCE=.020
HOME_LIFT_GAIN=.5      # 4 mm per 0.1 s step
# Planning reference = last command, but each arm joint at most this far ahead of its measured
# angle, rad (--reference-lag), moving all joints together along the line from the measured pose
# to the command. The old rule switched between the command and the measured pose;
# each switch moved the reference back by the whole servo lag, so the next target reversed (the
# real log: 87 switches in 299 steps, joint targets reversing 3 times in 4 at a switch, the arm
# shook and pushed the cube). The clip changes smoothly with the lag and still keeps the command
# from winding up ahead of a blocked arm. 0.10 matches the v4 training simulator (env.py): with
# 0.05 the fitted servos (kp 10-18 N.m/rad) could not hold the extended arm up near the goal.
# arm_driver skips any target an arm joint is more than 0.25 rad away from (ARM_TARGET_JUMP).
# A large --reference-lag plus one step could pass that, every target was skipped and the arm
# stopped; targets are scaled back toward the measured pose to stay inside this.
TARGET_JUMP_LIMIT=.24
# Encoder reading beyond a joint limit (servo overshoot at a fully open jaw, about 1.4 deg).
LIMIT_TOLERANCE=.025
# Ready pose acceptance (unchanged from the previous manual-positioning check).
READY_JOINT_TOL=.12
READY_TIP_TOL=.015
# Automatic move to the ready pose before the policy starts.
HOME_SPEED=.3          # rad/s per joint, well below the driver/servo limits
HOME_TIMEOUT_S=20.
HOME_SETTLE_S=.5
CUBE_WAIT_S=20.
# A vision frame older than this is not used as a detection.
VISION_FRESH_S=.3        # after reaching the ready pose, wait this long for a first detection
# Grasp heuristic for occlusion handling: jaw stopped open on an object while the
# command keeps closing (simulation grasp: measured ~0.125 rad, command -0.175 rad).




def actor_jaw(measured_rad,held,enabled):
    """Shift only the 25 mm cube angle observation. Never change the feedback array."""
    bias=HELD_JAW_BIAS_RAD if held and enabled else 0.
    return float(measured_rad)+bias,bias


def actor_goal(first_grasp_seen, dx_mm):
    """Keep the same offset through release so a changed target cannot prompt a re-grasp."""
    goal=GOAL.copy()
    if first_grasp_seen:
        goal[0]+=dx_mm/1000.
    return goal


def default_log_path(bias_enabled):
    """Trial logs go to TermProject_12_SAC/logs; PROJECT_ROOT comes from scripts/local_ros.sh."""
    folder=SAC/'logs'
    tag=f"{round(HELD_JAW_BIAS_RAD*1000):03d}" if bias_enabled else "000"
    return folder/f'trial_goalx_{tag}_{time.time_ns()}.csv'

def select_mode(mode, model_path):
    if mode=='auto':
        if not model_path.is_file(): raise FileNotFoundError('YOLO model absent; use simulation or explicit mock dry-run')
        return 'yolo'
    if mode=='yolo' and not model_path.is_file(): raise FileNotFoundError(model_path)
    return mode


def load_actor(path):
    meta=json.loads(path.with_suffix('.json').read_text())
    if meta.get('environment_version') != ENVIRONMENT_VERSION: raise ValueError('Incompatible policy; train and export a new 20D/5-action model (sac_lab with the current task_contract)')
    if meta['actor_sha256']!=file_sha(path): raise ValueError('Actor checksum mismatch')
    return Actor(path)


def safe_target(q,a,gain,mock,low=LOW,high=HIGH,jaw_reference=None,**board):
    return guarded_target(q,a,gain=gain,mock=mock,low=low,high=high,jaw_reference=jaw_reference,**board)


def near_ready(q):
    # Arm joints only: the jaw may still hold a cube from the previous trial.
    return bool(np.max(np.abs(q[:5]-READY[:5]))<=READY_JOINT_TOL and np.linalg.norm(tip(q)-tip(READY))<=READY_TIP_TOL)


def home_waypoint(command):
    # Joint-space straight line from the last command toward READY, speed limited per tick.
    step=HOME_SPEED*DT
    return command+np.clip(READY-command,-step,step)


def holding_cube(q,command_jaw):
    # Same rule as the training CubeTracker: jaw stopped open while its command keeps closing.
    return jaw_holds_cube(q[5],command_jaw)


def offline(args,actor):
    q=READY.copy(); h=MotionHistory(); det=mock_detection(args.seed); previous=np.zeros(3); previous_jaw=0.
    print('OFFLINE (no ROS, no motor), fixed fake cube',det)
    for i in range(args.steps):
        p=tip(q); obs=encode_observation(p,q[5],GOAL,det,previous,h.displacement,pitch=pitch(q),previous_pitch_action=h.previous_pitch_action,pitch_delta=h.pitch_delta,previous_jaw_action=previous_jaw)
        a=actor.predict(obs); target,scale=safe_target(q,a,args.gain,True)
        h.update(a[:3]*args.gain,p,tip(target)); h.update_pitch(a[4],pitch(q),pitch(target)); previous=a[:3].copy(); previous_jaw=float(np.clip(a[3],-1.,1.)); q=target
        if i%10==0: print(i,'tip',np.round(p,4),'action',np.round(a,3),'target',np.round(q,3))
    print('Offline completed; virtual perfect tracking, not physical simulation.')


class CubeXYDeadband:
    """Hold pre-grasp XY relative to the last accepted centre, in board metres."""
    def __init__(self, mm):
        self.radius = mm / 1000.0
        self.xy = None
        self.seen = None

    def update(self, detection, stamp, active):
        if not active or self.radius == 0:
            self.xy = self.seen = None
            return detection
        if detection is None:
            return None
        # Reacquire on the first detection after a gap. Freshness still advances
        # on every visible frame, even if we retain the previous coordinates.
        fresh = self.seen is not None and 0 <= stamp - self.seen <= VISION_FRESH_S
        self.seen = stamp
        if fresh and np.linalg.norm(detection.xy - self.xy) <= self.radius + 1e-12:
            return replace(detection, xy=self.xy.copy())
        self.xy = detection.xy.copy()
        return detection


class GraspXY:
    """Observation-only estimate for the measured V5 25 mm cube setup.

    Inputs use the corrected ROS joint frame. No actuator or policy writes.
    The uncalibrated cutoffs are provisional for this arm, not force units.
    """
    def __init__(self, cal=None, compensate=True):
        self.cal=cal
        self.compensate=compensate
        self.joints=deque(maxlen=48)
        self.candidates=deque(maxlen=12)
        self.held=False
        self.score=None
        self.last_contact=-np.inf
        self.last_xy=None
        self.last_seen=-np.inf
        self.last_camera=None
        self.camera_time=-np.inf
        self.anchor=None
        self.delta=np.zeros(2)
        self.disagree_since=None
        self.released=-np.inf

    def release(self,t):
        if self.held:
            self.released=t
        self.held=False
        self.anchor=None
        self.candidates.clear()
        self.last_contact=-np.inf
        self.disagree_since=None

    def camera(self,t,xy):
        if xy is None or t<=self.camera_time:
            return
        a=np.asarray(xy,float)
        if a.shape==(2,) and np.isfinite(a).all():
            self.last_camera=a.copy()
            self.camera_time=t

    def joint(self,t,xyz,jaw,cmd,load):
        if self.joints:
            gap=t-self.joints[-1][0]
            if gap<=0:
                return
            if gap>.15:
                self.release(t)
                self.joints.clear()
        xy=np.asarray(xyz[:2],float).copy()
        self.joints.append((t,xy))
        if load is None or not np.isfinite(load) or abs(load)>1.023:
            self.score=None
            self.release(t)
            return
        if self.cal is None:
            # The closing direction gave short positive peaks interleaved
            # with negative readings. Do not interpret opening load as grip.
            self.score=float(load/.16)
            contact=load>=.10
            support=load>=.06
            in_band=.065<=jaw<=.165
        else:
            c=self.cal
            self.score=float((load-c['empty'])/(c['held']-c['empty']))
            signed=load*c['held']>0 and abs(load)>=.25*abs(c['held'])
            contact=signed and self.score>=.65
            support=signed and self.score>=.35
            in_band=abs(jaw-c['jaw'])<=c['jaw_tol']
        if self.held:
            if support:
                self.last_contact=t
            if (cmd>=jaw or not .05<=jaw<=.19 or t-self.last_contact>.22):
                self.release(t)
            return
        if not (in_band and jaw-cmd>=.10 and cmd<=.02 and xyz[2]<=.035):
            self.candidates.clear()
            return
        self.candidates.append((t,jaw,xy,contact))
        while self.candidates and t-self.candidates[0][0]>.125:
            self.candidates.popleft()
        if len(self.candidates)<2:
            return
        # Require a brief plateau. Ignore an earlier, rapidly closing part
        # of the window. The nearest recorded camera sample must be recent.
        for i,(start,_,base,_) in enumerate(self.candidates):
            if t-start<.038:
                break
            window=list(self.candidates)[i:]
            if np.ptp([r[1] for r in window])>.022:
                continue
            hits=[r[0] for r in window if r[3]]
            if not hits or self.last_camera is None:
                continue
            if self.camera_time<=self.released or not -.05<=t-self.camera_time<=.30:
                continue
            offset=self.last_camera-base
            if np.linalg.norm(offset)>.020:
                continue
            self.held=True
            self.anchor=(start,base.copy(),self.last_camera.copy())
            self.last_contact=hits[-1]
            break

    def tip_at(self,t):
        for i in range(len(self.joints)-1,0,-1):
            t0,p0=self.joints[i-1]
            t1,p1=self.joints[i]
            if t0<=t<=t1 and t1-t0<=.15:
                return p0+(p1-p0)*((t-t0)/(t1-t0))
        return None

    def estimate(self,now,stamp,xy,hold):
        self.delta=np.zeros(2)
        if xy is not None and stamp is not None:
            self.camera(stamp,xy)
        if not self.joints or not -.05<=now-self.joints[-1][0]<=.15:
            self.release(now)
            self.score=None
        if self.held and self.compensate:
            start,base,cube=self.anchor
            # Compare against encoder position at image time, not now.
            if xy is not None and stamp is not None and stamp>=start:
                then=self.tip_at(stamp)
                if then is not None:
                    if np.linalg.norm(xy-(cube+then-base))>.030:
                        if self.disagree_since is None:
                            self.disagree_since=stamp
                        elif stamp-self.disagree_since>=.18:
                            self.release(now)
                    else:
                        self.disagree_since=None
            if self.held and now-self.camera_time>hold and xy is None:
                self.release(now)
            if self.held:
                self.delta=self.joints[-1][1]-base
                self.last_xy=cube+self.delta
                self.last_seen=now
                return self.last_xy.copy(),'grip_xy',xy is not None
        if xy is not None:
            self.last_xy=np.asarray(xy,float).copy()
            self.last_seen=now
            return self.last_xy.copy(),'detected',True
        if self.last_xy is not None:
            return self.last_xy.copy(),('last_xy' if now-self.last_seen<=hold else 'stale'),False
        return None,'missing',False


def run_ros(args,actor,mode):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from copy import copy
    latest=copy(qos_profile_sensor_data)
    latest.depth=1
    class WaitForFeedback(Exception):
        pass
    from sensor_msgs.msg import JointState
    from geometry_msgs.msg import PolygonStamped
    from std_msgs.msg import Bool
    cfg=JOINTS_PATH
    print(f"Policy settings: {REAL_ARM_PATH}",flush=True)
    joints=yaml.safe_load(cfg.read_text())
    if args.execute and not joints.get('confirmed_calibration',False): raise ValueError(f'Confirm actual joint calibration in {cfg} first')
    if args.execute and mode=='mock' and not args.confirm_empty_workspace: raise ValueError('Mock motor trial requires --confirm-empty-workspace')
    low,high=calibrated_limits(joints)
    print('V5 · 실측 영점 기본 적용(rad)',OFFSET,'| 로그',args.log,flush=True)
    board=board_settings(joints, required=args.execute)
    board_z_m=board.get('board_z_m', SURFACE)
    # Shift of the measured board above the training board; heights the policy sees are relative to the real board.
    z_offset=board.get('z_offset', 0.)
    camera=Camera(args.camera, allow_unconfirmed=not args.execute,field=not args.no_field) if mode=='yolo' else None
    profile=args.camera.with_name(LOAD_FILE)
    cal=None
    if camera is not None and not args.no_field and profile.exists():
        data=load_profile(profile,'grip_load_v1',grip_key(joints))
        cal=fit_load(data['empty'],data['cube'])
        # Old squeeze files use raw angles. Calibrated trial CSVs already include OFFSET.
        frame=data.get('jaw_frame','raw')
        if frame=='raw':
            cal['jaw']+=OFFSET[5]
            cal['target']+=OFFSET[5]
        elif frame!='v5_measured' or data.get('jaw_offset_rad')!=float(OFFSET[5]):
            raise ValueError('grip_load.json: incompatible gripper zero')
    grid=camera is not None and camera.cube_H is not None
    if args.require_field and (not grid or cal is None):
        raise ValueError('need verified cube_grid9.json and grip_load.json beside camera.yaml')
    use_grip=camera is not None and not args.no_field
    compensate=use_grip and not args.no_delay_compensation
    if args.camera_extra_delay_ms and not compensate:
        raise ValueError('extra delay requires enabled XY tracking')
    extra_delay=args.camera_extra_delay_ms*.001
    # Test shift of the detected cube position (--cube-dx/--cube-dy, mm), on top of camera.yaml.
    cube_shift=np.array([args.cube_dx,args.cube_dy])/1000.
    if np.abs(cube_shift).max()>.03: raise ValueError('--cube-dx/--cube-dy must be within 30 mm')
    if not 0.<args.reference_lag<=.15: raise ValueError('--reference-lag must be in (0, 0.15] rad')
    if camera is not None and cube_shift.any(): camera.offset=camera.offset+cube_shift
    class PolicyNode(Node):
        def __init__(self):
            super().__init__('sac_real_policy')
            self.load_raw=None; self.load_time=None
            self.joint_stamp=None; self.frame_stamp=None
            self.hold_time=self.rx_time=self.rx_age=self.wait_since=None
            self.last_tick=None
            self.tick_gap=0.
            self.rx_rejected=0
            self.pause_total=0
            self.tracker=GraspXY(cal,compensate) if use_grip else None
            self.reported_grip=False
            self.first_grasp_seen=False
            self.cube_filter=CubeXYDeadband(args.cube_deadband_mm)
            self.raw_detection=None
            self.q=None; self.qtime=None; self.detection=mock_detection(args.seed) if mode=='mock' else None
            self.vision_time=None; self.vision_age=None; self.torque=False; self.hold=False; self.status_time=None
            self.h=MotionHistory(); self.last_tip=None; self.last_pitch=None; self.last_pitch_action=0.; self.last_action=None; self.previous_raw=np.zeros(3); self.previous_jaw=0.; self.command=None
            self.start=None; self.created=time.monotonic(); self.finished=False; self.n=0
            # Last known cube XY for brief occlusion; refreshed by detections and by the grasp estimate.
            self.cube_xy=None if self.detection is None else self.detection.xy.copy(); self.cube_seen=time.monotonic() if self.detection is not None else None
            # Homing state: None until started, then the time it began; ready_since marks settling.
            self.home_started=None; self.ready_since=None
            self.pickup_started=False
            self.last_warning={}; self.last_release=None
            self.create_subscription(JointState,STATES,self.on_joints,latest)
            self.create_subscription(Bool,'/safety/torque_active',self.on_torque,1)
            self.create_subscription(Bool,'/safety/hold_latched',self.on_hold,1)
            if mode=='yolo': self.create_subscription(PolygonStamped,'/vision/cube/corners',self.on_vision,qos_profile_sensor_data)
            self.pub=self.create_publisher(JointState,TARGETS,1) if args.execute else None
            self.stop_pub=self.create_publisher(Bool,'/safety/hold',10) if args.execute else None
            args.log.parent.mkdir(parents=True,exist_ok=True)
            self.stream=args.log.open('x',newline=''); self.writer=csv.writer(self.stream)
            self.writer.writerow(['step','elapsed_s','mode','detected','cube_source','progress_ratio','blocked_steps']+[f'obs{i}' for i in range(OBSERVATION_SIZE)]+[f'action{i}' for i in range(5)]+['gain','workspace_step_scale','applied_jaw_action','pickup_started','board_clearance_m']+[f'target_{n}' for n in NAMES]+['arm_lag_rad','reference']+[f'measured_{n}' for n in NAMES]+['gripper_load_raw','feedback_command_rad','camera_grid9','load_score','grasp_estimated','read_to_tick_ms','extra_delay_ms','camera_x_m','camera_y_m','used_x_m','used_y_m','tip_dx_m','tip_dy_m','joint_age_ms','frame_stamp_s','joint_stamp_s']+['raw_cmd_'+n for n in NAMES]+['raw_meas_'+n for n in NAMES]+['tick_interval_ms','feedback_pauses','joint_rejects','jaw_bias_enabled','jaw_bias_rad','jaw_obs_rad','tip_x_fk_mm','tip_x_obs_mm','tip_x_bias_mm','sac_goal_x_mm']); self.stream.flush()
            self.timer=self.create_timer(DT,self.tick)
            self.get_logger().warning(f'{mode} | motor commands={args.execute} | gain={args.gain} | auto home={args.execute and args.home} | board offset={1000*z_offset:+.1f} mm | cube shift=({args.cube_dx:+.1f}, {args.cube_dy:+.1f}) mm | cube_grid9={grid} | calibrated grip={cal is not None} | delay compensation={compensate} | extra={1000*extra_delay:.1f} ms | no automatic torque enable')
            if use_grip:
                self.get_logger().info(f'첫 파지 추정 전 SAC 손끝 X 관측 보정 {args.tip_dx_mm:+.1f} mm')
                self.get_logger().info(f'첫 파지 추정 후 SAC 목표 X {GOAL[0]*1000:.1f} → {actor_goal(True,args.goal_dx_mm)[0]*1000:.1f} mm')
                self.get_logger().info(f'첫 파지 전 큐브 XY 무시 반경 {args.cube_deadband_mm:.2f} mm')
                method='grip_load.json' if cal is not None else '실측 로그 기반 추정'
                self.get_logger().info(f'파지 판단 ON ({method}) | XY 추적={compensate} | 파지 중 SAC 관측 보정 {HELD_JAW_BIAS_RAD if args.jaw_bias_enabled else 0.:+.3f} rad')
            if mode=='mock': self.get_logger().warning(f'FAKE cube fixed for this trial: {self.detection}')
        def stamp_ok(self,header,limit):
            t=header.stamp.sec+header.stamp.nanosec*1e-9
            now=self.get_clock().now().nanoseconds*1e-9
            return t>0 and -.05<=now-t<=limit
        def on_joints(self,m):
            self.rx_time=time.monotonic()
            self.rx_age=(self.get_clock().now().nanoseconds-m.header.stamp.sec*10**9-m.header.stamp.nanosec)*1e-9
            self.rx_rejected+=1
            if not self.stamp_ok(m.header,.2) or len(m.name)!=len(m.position) or len(set(m.name))!=len(m.name): return
            d=dict(zip(m.name,m.position))
            if not all(n in d for n in NAMES): return
            q=np.array([d[n] for n in NAMES],dtype=float)
            ts=m.header.stamp.sec+m.header.stamp.nanosec*1e-9
            if not np.isfinite(q).all() or (self.joint_stamp is not None and ts<=self.joint_stamp): return
            self.rx_rejected-=1
            self.joint_stamp=ts
            self.q=q; self.qtime=time.monotonic()
            self.load_raw=None; self.load_time=None
            if len(m.effort)==len(m.name):
                raw=dict(zip(m.name,m.effort)).get('gripper')
                if raw is not None and np.isfinite(raw): self.load_raw=float(raw); self.load_time=time.monotonic()
            if self.tracker is not None and self.start is not None:
                xyz=tip(q).copy()
                xyz[2]-=board_z_m
                self.tracker.joint(ts,xyz,q[5],self.command[5],self.load_raw)
        def on_torque(self,m): self.torque=m.data; self.status_time=time.monotonic()
        def on_hold(self,m): self.hold=m.data; self.hold_time=time.monotonic()
        def on_vision(self,m):
            if m.header.frame_id!='top_camera_pixel': return
            # Keep the latest frame age for diagnostics, even when the frame is too old to use.
            self.vision_age=self.get_clock().now().nanoseconds*1e-9-(m.header.stamp.sec+m.header.stamp.nanosec*1e-9)
            ts=m.header.stamp.sec+m.header.stamp.nanosec*1e-9
            if self.frame_stamp is not None and ts<=self.frame_stamp: return
            if not self.stamp_ok(m.header,VISION_FRESH_S-extra_delay): return
            self.frame_stamp=ts
            try:
                self.detection=camera.detection([(p.x,p.y) for p in m.polygon.points])
            except (ValueError, RuntimeError):
                self.detection=None
            self.vision_time=time.monotonic()
            self.raw_detection=self.detection
            active=(self.tracker is not None and not self.tracker.held and not self.first_grasp_seen)
            self.detection=self.cube_filter.update(self.raw_detection,ts,active)
            if self.detection is not None and self.tracker is not None:
                self.tracker.camera(ts-extra_delay,self.detection.xy)
            if self.detection is not None and self.tracker is None:
                self.cube_xy=self.detection.xy.copy(); self.cube_seen=self.vision_time
        def frame_fresh(self,now):
            if mode=='mock': return True
            if self.vision_time is None or now-self.vision_time>=VISION_FRESH_S: return False
            return -.05 <= self.get_clock().now().nanoseconds*1e-9-self.frame_stamp+extra_delay <= VISION_FRESH_S
        def publish_target(self,target,homing=False):
            # Always inside the driver's joint limits: a pose measured slightly past a limit (jaw
            # squeezed shut, sag) or a shortened IK step from it must not become a rejected target.
            target=np.clip(np.asarray(target,dtype=float),low,high)
            if self.pub is None: return target
            # A slow inference can make a once-fresh observation obsolete.
            if not self.inputs_fresh(time.monotonic()):
                raise WaitForFeedback()
            msg=JointState(); msg.header.stamp=self.get_clock().now().to_msg(); msg.header.frame_id='home' if homing else ''; msg.name=list(NAMES); msg.position=target.tolist(); self.pub.publish(msg)
            return target
        def warn(self,key,text):
            now=time.monotonic()
            if now-self.last_warning.get(key,-1e9)>=WARNING_PERIOD_S:
                self.get_logger().warning(text); self.last_warning[key]=now
        def stop(self,reason):
            if self.finished: return
            self.finished=True; self.timer.cancel()
            if self.stop_pub is not None: self.stop_pub.publish(Bool(data=True))
            self.get_logger().warning(f'STOP: {reason}; no success claimed. Support arm before torque-off.')
            self.stream.flush()
        def inputs_fresh(self,now):
            if self.qtime is None or now-self.qtime>=.2: return False
            age=self.get_clock().now().nanoseconds*1e-9-self.joint_stamp
            if not -.05<=age<.2: return False
            return not args.execute or all(t is not None and now-t<.25 for t in (self.status_time,self.hold_time))

        def rx_summary(self,now):
            def ms(t):
                return '-' if t is None else str(round(1000*(now-t)))
            age='-' if self.rx_age is None else str(round(1000*self.rx_age))
            return (f'last_callback_ms={ms(self.rx_time)} valid_ms={ms(self.qtime)} '
                    f'last_msg_age_at_rx_ms={age} rejected={self.rx_rejected} '
                    f'tick_gap_ms={self.tick_gap*1000:.0f} torque_ms={ms(self.status_time)} hold_ms={ms(self.hold_time)}')

        def wait_feedback(self,now):
            # Return immediately to the ROS executor, with no additional motor command.
            if self.wait_since is None:
                self.wait_since=now
                self.pause_total+=1
                self.get_logger().warning('WAIT feedback | '+self.rx_summary(now))
            if now-self.wait_since>=1.:
                self.stop('feedback did not recover | '+self.rx_summary(now))

        def tick(self):
            if self.finished: return
            now=time.monotonic()
            self.tick_gap=0. if self.last_tick is None else now-self.last_tick
            self.last_tick=now
            try:
                active=self.home_started is not None or self.ready_since is not None or self.start is not None
                if active and args.execute and (self.hold or not self.torque):
                    self.stop('driver HOLD or torque off | '+self.rx_summary(now))
                    return
                if active and not self.inputs_fresh(now):
                    self.wait_feedback(now)
                    return
                if self.wait_since is not None:
                    # Accept only data received since the interruption, including
                    # both independent driver status topics and the latest image.
                    times=[self.qtime]
                    if args.execute: times.extend([self.status_time,self.hold_time])
                    if self.start is not None and mode=='yolo': times.append(self.vision_time)
                    if now-self.wait_since>=1. or any(t is None or t<=self.wait_since for t in times):
                        self.wait_feedback(now)
                        return
                    reason=self.common_guards(now)
                    if reason: self.stop(reason); return
                    if self.command is not None and (self.start is not None or self.ready_since is None):
                        # Discard the pending arm trajectory, preserve jaw intent.
                        self.command[:5]=self.q[:5]
                    if self.start is not None and mode=='yolo' and not self.frame_fresh(now):
                        self.wait_feedback(now)
                        return
                    self.last_tip=None; self.last_pitch=None; self.h.reset()
                    self.get_logger().info('Feedback restored | '+self.rx_summary(now))
                    self.wait_since=None
                self._tick()
            except WaitForFeedback:
                self.wait_feedback(time.monotonic())
            except Exception as e: self.stop(f'exception: {e}')
        def common_guards(self,now):
            # Returns a stop reason or None; shared by homing, waiting and policy phases.
            if self.command is not None and not self.inputs_fresh(now):
                raise WaitForFeedback()
            if self.qtime is None or now-self.qtime>=.2:
                return 'joint feedback stale: '+('no /v5_measured/joint_states yet' if self.qtime is None else f'last /v5_measured/joint_states {now-self.qtime:.2f} s ago')+' (check arm_driver terminal for read errors)'
            if args.execute:
                if self.status_time is None or now-self.status_time>=.25:
                    return 'driver status stale: '+('no /safety/torque_active yet' if self.status_time is None else f'last /safety/torque_active {now-self.status_time:.2f} s ago')
                if self.hold: return 'arm_driver is holding (reason in the arm_driver terminal: "Holding pose: ...")'
                if not self.torque: return 'torque is off'
            if args.execute and self.count_publishers(TARGETS)!=1: return 'multiple joint-target publishers'
            # Reported only: targets are always clipped to the joint limits and planned above the board.
            outside=np.flatnonzero((self.q<low-LIMIT_TOLERANCE)|(self.q>high+LIMIT_TOLERANCE))
            if len(outside): self.warn('limit','measured joint beyond limit: '+', '.join(f'{NAMES[i]}={self.q[i]:.4f}' for i in outside))
            board_clearance=clearance(self.q,board_z_m=board_z_m)[1:].min()   # moving links (base excluded)
            if args.execute and board_clearance<0.: self.warn('floor',f'measured pose {1000*board_clearance:.1f} mm into the board (continuing)')
            if args.execute and self.command is not None and np.max(np.abs(self.q[:5]-self.command[:5]))>JAM_LIMIT: return f'arm jammed: {np.max(np.abs(self.q[:5]-self.command[:5])):.3f} rad from its command'
            return None
        def _tick(self):
            now=time.monotonic()
            if self.start is None:
                self.before_policy(now)
                return
            self.policy_step(now)
        def before_policy(self,now):
            valid=self.inputs_fresh(now)
            status_ok=not args.execute or (self.status_time is not None and now-self.status_time<.25 and self.torque and not self.hold)
            if args.execute and valid and self.hold and self.home_started is None and self.ready_since is None:
                # A hold left by the previous trial: release it, no driver restart needed.
                if self.last_release is None or now-self.last_release>.5:
                    self.stop_pub.publish(Bool(data=False)); self.last_release=now
                    self.get_logger().warning('Releasing the driver hold left by the previous trial')
            if self.home_started is None and self.ready_since is None and not (valid and status_ok):
                if now-self.created>20: self.stop('startup: '+(self.common_guards(now) or 'missing fresh joints or torque state'))
                return
            reason=self.common_guards(now)
            if reason: self.stop(reason); return
            if args.require_field and (self.load_raw is None or abs(self.load_raw)>1.023):
                self.stop('no valid gripper effort at startup'); return
            q=self.q.copy()
            if args.execute and self.ready_since is None:
                if near_ready(q) and self.home_started is None:
                    # Already in place: start from the measured pose, no motion needed.
                    self.ready_since=now; self.command=q.copy()
                elif not args.home:
                    self.stop('not in checked ready pose; enable auto home or position manually'); return
                else:
                    self.home_step(now,q)
                    return
            if args.execute and self.home_started is not None:
                # Keep the driver fed with the ready target while settling/waiting; avoids its 300 ms timeout.
                self.command=self.publish_target(self.command,homing=True)
                if not near_ready(q): self.ready_since=now; return
                if now-self.ready_since<HOME_SETTLE_S: return
            wait_from=self.ready_since if self.ready_since is not None else self.created
            vision_ok=self.frame_fresh(now)
            if not (vision_ok and self.detection is not None):
                if now-wait_from>CUBE_WAIT_S:
                    if self.vision_age is None:
                        why='no /vision/cube/corners message at all (YOLO launch running? same ROS_DOMAIN_ID?)'
                    elif self.vision_age>VISION_FRESH_S:
                        why=f'frames arrive {self.vision_age:.2f} s old, limit {VISION_FRESH_S:.2f} s (camera/YOLO latency or clock)'
                    else:
                        why='frames arrive but YOLO finds no usable cube (check camera view and /vision/cube/corners)'
                    self.stop(f'startup: no fresh cube detection: {why}')
                return
            self.start=now
            if self.command is None: self.command=q.copy()
            self.get_logger().warning('Ready pose confirmed; policy started')
        def home_step(self,now,q):
            if self.home_started is None:
                self.home_started=now; self.command=q.copy()
                self.get_logger().warning(f'Moving to ready pose at {HOME_SPEED} rad/s; keep the workspace clear')
            if now-self.home_started>HOME_TIMEOUT_S:
                worst=int(np.argmax(np.abs(q[:5]-READY[:5])))
                self.stop(f'ready pose not reached in {HOME_TIMEOUT_S:.0f} s: {NAMES[worst]} still {q[worst]-READY[worst]:+.3f} rad away, tool {1000*np.linalg.norm(tip(q)-tip(READY)):.0f} mm away'); return
            target=None
            # Moving links only: the base link (index 0) turns about a vertical axis and always sits
            # ~21 mm above the training board (less on a higher real board), so it never asks for a lift.
            if clearance(q,board_z_m=board_z_m)[1:].min()<HOME_LIFT_CLEARANCE:
                lift,scale=safe_target(self.command,np.array([0.,0.,1.,0.,0.]),HOME_LIFT_GAIN,False,low,high,jaw_reference=self.command[5],**board)
                if scale>0.: target=lift
            if target is None: target=home_waypoint(self.command)
            # Homing is a joint-space move to the start pose: only the board limits it (no workspace box).
            if not backstop_safe(q,target,board_z_m=board_z_m,z_offset=z_offset,check_workspace=False):
                self.warn('home','homing step paused: it would go into the board'); self.command=self.publish_target(self.command,homing=True); return
            self.command=self.publish_target(target,homing=True)
            if np.max(np.abs(target[:5]-READY[:5]))<1e-9 and near_ready(q):
                self.ready_since=now
                self.get_logger().warning('Ready pose reached; settling')
        def policy_step(self,now):
            reason=self.common_guards(now)
            if reason: self.stop(reason); return
            vision_ok=self.frame_fresh(now)
            if not vision_ok and now-self.vision_time>args.vision_hold:
                age='none' if self.vision_age is None else f'{self.vision_age:.2f} s'
                self.stop(f'stale vision stream: no fresh frame for {now-self.vision_time:.1f} s, latest frame age {age}'); return
            # A late or missing frame counts as an undetected cube for this tick.
            detection=self.detection if vision_ok else None
            raw_detection=self.raw_detection if vision_ok and mode=='yolo' else detection
            if self.tracker is not None and (self.tracker.held or self.first_grasp_seen):
                detection=raw_detection
            if now-self.start>=30 or self.n>=min(args.steps,300): self.stop('trial limit'); return
            q=self.q.copy(); p=tip(q)
            lo,hi=workspace(mode=='mock',z_offset)
            # Reported only. Targets stay inside the box; sag or contact can put the measured tool point outside.
            low_limit=lo-RUNAWAY_TOLERANCE; high_limit=hi+RUNAWAY_TOLERANCE
            outside=[f'{axis}={p[i]:.4f} (box {low_limit[i]:.3f}..{high_limit[i]:.3f})' for i,axis in enumerate('xyz') if not low_limit[i]<=p[i]<=high_limit[i]]
            if outside: self.warn('workspace','measured tool point outside workspace: '+', '.join(outside))
            if self.last_tip is not None:
                self.h.update(self.last_action,self.last_tip,p)
                self.h.update_pitch(self.last_pitch_action,self.last_pitch,pitch(q))
            ros_now=self.get_clock().now().nanoseconds*1e-9
            original=None if raw_detection is None else raw_detection.xy.copy()
            tracked_xy=None if detection is None else detection.xy.copy()
            measured_cmd=self.command[5]
            tracker=self.tracker
            if tracker is not None:
                self.cube_xy,source,visible=tracker.estimate(
                    ros_now,None if self.frame_stamp is None else self.frame_stamp-extra_delay,tracked_xy,args.vision_hold)
                if tracker.held!=self.reported_grip:
                    state='파지 추정' if tracker.held else '파지 추정 해제'
                    shown,_=actor_jaw(q[5],tracker.held,args.jaw_bias_enabled)
                    self.get_logger().info(f'step={self.n} {state} | cube_source={source} | jaw {q[5]:.4f} → SAC {shown:.4f} rad')
                    self.reported_grip=tracker.held
                if not visible:
                    detection=None
                if tracker.score is None:
                    self.warn('effort','missing or stale gripper load, grasp tracking disabled')
                if source=='stale' and args.execute:
                    self.warn('cube','cube not detected; retaining last position')
            elif detection is not None:
                source='detected'
            elif holding_cube(q,self.command[5]):
                self.cube_xy=p[:2].copy(); self.cube_seen=now; source='grasp_estimate'
            elif self.cube_seen is not None and now-self.cube_seen<=args.vision_hold:
                source='last_xy'
            else:
                source='missing' if self.cube_xy is None else 'stale'
                if args.execute: self.warn('cube','cube not detected for more than %.1f s; using its last position' % args.vision_hold)
            override=None if source in ('detected','missing') else self.cube_xy
            # Height relative to the measured board, as in training.
            p_obs=p.copy(); p_obs[2]-=z_offset
            # Bias only the actor input, never the FK used for tracking, IK or guards.
            # Stop at first estimated grasp, even if the tracker later loses contact.
            if tracker is not None and tracker.held:
                self.first_grasp_seen=True
            approaching=(tracker is not None and not self.first_grasp_seen
                         and source in ('detected','last_xy'))
            tip_bias_mm=args.tip_dx_mm if approaching else 0.
            p_obs[0]+=tip_bias_mm/1000.
            jaw_obs,bias_rad=actor_jaw(q[5],tracker is not None and tracker.held,args.jaw_bias_enabled)
            goal_obs=actor_goal(self.first_grasp_seen,args.goal_dx_mm)
            obs=encode_observation(p_obs,jaw_obs,goal_obs,detection,self.previous_raw,self.h.displacement,cube_xy_override=override,pitch=pitch(q),previous_pitch_action=self.h.previous_pitch_action,pitch_delta=self.h.pitch_delta,previous_jaw_action=self.previous_jaw)
            a=actor.predict(obs)
            jaw_reference=self.command[5] if args.execute else q[5]
            # Plan from the last command while the arm tracks it. Planning from the measured
            # pose loses the servo's steady-state (gravity) error on every step, so small
            # actions barely move the real arm. When the arm is held back (contact), the
            # reference stays at most reference_lag ahead of it so the command cannot wind up.
            lag=float(np.max(np.abs(q[:5]-self.command[:5])))
            reference=q.copy(); reference_source='measured'
            if args.execute:
                # On the straight line from the measured pose to the command (all joints scaled
                # together): clipping each joint on its own mixed lagging and leading joints into a
                # pose neither of them had, and drove the gripper pitch past its training range.
                reference[:5]=q[:5]+(self.command[:5]-q[:5])*min(1.,args.reference_lag/max(lag,1e-9))
                reference_source='command' if lag<=args.reference_lag else 'clipped'
            applied=a; start_pickup=False
            if args.pickup_assist and mode=='yolo' and detection is not None and not self.pickup_started:
                applied,start_pickup=pickup_approach_action(q,a,detection,jaw_reference,args.gain,board_z_m)
            target,scale=safe_target(reference,applied,args.gain,mode=='mock',low,high,jaw_reference=jaw_reference,**board)
            if scale==0.:
                # Rejected step: hold the arm at the reference pose but keep the jaw command so the grip is not released.
                target=reference.copy(); target[5]=jaw_reference
            if args.execute:
                jump=float(np.max(np.abs(target[:5]-q[:5])))
                if jump>TARGET_JUMP_LIMIT: target[:5]=q[:5]+(target[:5]-q[:5])*(TARGET_JUMP_LIMIT/jump)
            if args.pickup_assist and mode=='yolo' and not self.pickup_started:
                if start_pickup and scale>0. and target[5]<min(q[5],jaw_reference):
                    self.pickup_started=True
                else:
                    # Shortening an IK step must not undo a previous opening
                    # command when the measured gripper is still catching up.
                    held_jaw=np.clip(target[5],min(jaw_reference,APPROACH_JAW_RAD),APPROACH_JAW_RAD)
                    if held_jaw!=target[5]:
                        candidate=target.copy(); candidate[5]=held_jaw
                        # If the jaw hold itself is unsafe keep the IK target instead of stopping.
                        if path_safe(reference,candidate,**board): target=candidate
            target=self.publish_target(target)
            self.command=target; self.last_action=applied[:3]*args.gain; self.previous_raw=a[:3].copy(); self.previous_jaw=float(np.clip(a[3],-1.,1.)); self.last_tip=p; self.last_pitch=pitch(q); self.last_pitch_action=float(a[4])
            pair_blank=('','')
            field_log=[measured_cmd,int(grid),'' if tracker is None or tracker.score is None else tracker.score,
                       '' if tracker is None else int(tracker.held),
                       '' if self.frame_stamp is None else (ros_now-self.frame_stamp)*1000, extra_delay*1000,
                       *(pair_blank if original is None else original),
                       *(pair_blank if self.cube_xy is None else self.cube_xy),
                       *(pair_blank if tracker is None else tracker.delta),
                       (ros_now-self.joint_stamp)*1000,self.frame_stamp,self.joint_stamp]
            self.writer.writerow([self.n,now-self.start,mode,int(obs[DETECTED_INDEX]),source,self.h.progress_ratio,self.h.blocked_steps,*obs,*a,args.gain,scale,applied[3],int(self.pickup_started),clearance(q,board_z_m=board_z_m).min(),*target,lag,reference_source,*q,'' if self.load_time is None or time.monotonic()-self.load_time>=.2 else self.load_raw,*field_log,*to_driver(target),*to_driver(q),self.tick_gap*1000,self.pause_total,self.rx_rejected,int(args.jaw_bias_enabled),bias_rad,float(obs[7]),float(p[0])*1000,float(p_obs[0])*1000,tip_bias_mm,float(goal_obs[0])*1000]); self.stream.flush()
            if self.n%10==0: self.get_logger().info(f'step={self.n} xyz={np.round(p,4)} action={np.round(a,3)} cube={source}')
            self.n+=1
    rclpy.init(args=[]); node=None
    try:
        node=PolicyNode()
        while rclpy.ok() and not node.finished: rclpy.spin_once(node,timeout_sec=.05)
    except KeyboardInterrupt: pass
    finally:
        if node is not None:
            node.stop('shutdown'); node.stream.close()
            # Give reliable stop publisher time to deliver; driver watchdog is independent.
            if args.execute and rclpy.ok():
                for _ in range(3): node.stop_pub.publish(Bool(data=True)); rclpy.spin_once(node,timeout_sec=.05)
            node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--actor',type=Path,default=SAC/'policies/policy_best.npz'); p.add_argument('--model-path',type=Path,default=Path(os.environ.get('YOLO_MODEL',YOLO/'source_code/week07_vision_control/models/vision_obb_best.pt')))
    p.add_argument('--camera',type=Path,default=Path(os.environ.get('CAMERA_CFG',YOLO/'calibration/camera.yaml'))); p.add_argument('--mode',choices=['auto','mock','yolo'],default='auto')
    p.add_argument('--offline',action='store_true'); p.add_argument('--execute',action='store_true'); p.add_argument('--confirm-empty-workspace',action='store_true'); p.add_argument('--seed',type=int,default=12); p.add_argument('--steps',type=int,default=300); p.add_argument('--gain',type=float,default=1.); p.add_argument('--log',type=Path)
    p.add_argument('--cube-deadband-mm',type=float,default=CUBE_DEADBAND_MM,help='Pre-grasp cube XY deadband radius in mm (0 disables)')
    p.add_argument('--goal-dx-mm',type=float,default=GOAL_DX_MM,help='SAC goal X shift in mm after first estimated grasp (negative toward base, 0 disables)')
    p.add_argument('--tip-dx-mm',type=float,default=TIP_DX_MM,help='First approach SAC tip X observation shift in mm (negative toward base, 0 disables)')
    p.add_argument('--no-jaw-bias',action='store_true',help='Control run: keep grasp and XY tracking, disable only the gripper observation shift')
    p.add_argument('--no-home',dest='home',action='store_false',help='do not move to the ready pose automatically; require manual positioning')
    p.add_argument('--pickup-assist',action='store_true',help='hold the jaw at the approach width until the first close (off: the policy decides the jaw)')
    p.add_argument('--vision-hold',type=float,default=3.,help='seconds to keep the last cube XY while undetected')
    p.add_argument('--cube-dx',type=float,default=CUBE_DX_MM,help='test only: add this many mm to the detected cube X (negative = toward the robot)')
    p.add_argument('--cube-dy',type=float,default=CUBE_DY_MM,help='test only: add this many mm to the detected cube Y (positive = left seen from the robot)')
    p.add_argument('--reference-lag',type=float,default=REFERENCE_LAG,help='plan from the last command, each arm joint at most this many rad ahead of its measured angle')
    field=p.add_mutually_exclusive_group()
    field.add_argument('--no-field',action='store_true',help='ignore both optional field profiles')
    field.add_argument('--require-field',action='store_true',help='require grid and load profiles before startup')
    p.add_argument('--no-delay-compensation',action='store_true',help='use detected positions without motion correction')
    p.add_argument('--camera-extra-delay-ms',type=float,default=CAMERA_EXTRA_DELAY_MS,help='measured exposure-to-read delay only, 0..200 ms')
    a=p.parse_args()
    if not 0.<=a.cube_deadband_mm<=5.: p.error('--cube-deadband-mm must be in 0..5 mm')
    if not -20.<=a.goal_dx_mm<=20.: p.error('--goal-dx-mm must be within +/-20 mm')
    if not -10.<=a.tip_dx_mm<=10.: p.error('--tip-dx-mm must be within +/-10 mm')
    a.jaw_bias_enabled=not (a.no_jaw_bias or a.no_field or a.offline or a.mode=='mock')
    if a.log is None:
        a.log=default_log_path(a.jaw_bias_enabled)
    if not 0<=a.camera_extra_delay_ms<=200: p.error('extra delay must be in 0..200 ms')
    if not 0<a.gain<=1 or not 1<=a.steps<=300: p.error('gain must be (0,1], steps 1..300')
    if not 0<=a.vision_hold<=10: p.error('--vision-hold must be 0..10 s')
    if a.offline and a.execute: p.error('--offline and --execute are mutually exclusive')
    if a.execute and a.mode=='mock': p.error('mock is dry-run only')
    actor=load_actor(a.actor)
    if a.offline: offline(a,actor)
    else: run_ros(a,actor,select_mode(a.mode,a.model_path))
if __name__=='__main__': main()
