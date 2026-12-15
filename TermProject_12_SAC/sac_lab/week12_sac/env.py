"""Advanced task physics and the Week 13 Gymnasium environment interface."""
from __future__ import annotations
import dataclasses
import itertools
from collections import deque
from pathlib import Path
from typing import Optional
import cv2
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from scipy.optimize import least_squares
from .gripper_load import GripperLoad, DRIVER_DT
from .reward import (PHASE_NAMES, RELEASE_OPEN, CLOSED_PLANE_M, RewardState,
                     goal_error, snapshot, transition_reward)
from .observation import encode_observation, OBSERVATION_SIZE, IMAGE_HEIGHT, IMAGE_WIDTH
from .top_camera import (RENDER_WIDTH, RENDER_HEIGHT, CubeTracker, board_homography, corners_from_mask,
                         detection_from_corners, project as top_project)
from .motion_history import MotionHistory, XYZ_SCALE
from .task_contract import ENVIRONMENT_VERSION, FOLDED, WORK_LOW, WORK_HIGH, ACTION_SIZE
from .control import guarded_target, pitch_from_rotation
from .realism import Realism, DRIVER_HZ


HALF=.0125
SURFACE=-.0048495945
CORNERS=np.array(list(itertools.product([-HALF,HALF],repeat=3)))

def world_corners(pos, rotation):
    return CORNERS @ rotation.T + pos

def inside_goal(pos,rotation):
    # Projection of all 8 corners also rejects tilted overhang.
    xy=world_corners(pos,rotation)[:,:2]-[.390,0]
    return bool(np.max(np.abs(xy))<=.025+1e-9)

class AirborneTransport:
    def __init__(self):self.origin=None;self.distance=0.;self.peak=0.
    def update(self,xy,uninterrupted_grasp):
        if not uninterrupted_grasp:
            self.origin=None;self.distance=0.
        else:
            if self.origin is None:self.origin=np.array(xy).copy()
            self.distance=float(np.linalg.norm(np.asarray(xy)-self.origin))
            self.peak=max(self.peak,self.distance)
        return self.distance

class SuccessTracker:
    def __init__(self):
        self.lifted=False
        self.carried=False
        self.hold=0.
        self.grasp_air_time=0.
        self.previous_valid=False

    def update(self,dt,*,inside,supported,released,bilateral,airborne,air_xy):
        if bilateral and airborne:
            self.grasp_air_time+=dt
            if self.grasp_air_time>=.1-1e-9: self.lifted=True
        else: self.grasp_air_time=0.
        if self.lifted and airborne and bilateral and inside and air_xy>=.02: self.carried=True
        valid=self.lifted and self.carried and inside and supported and released
        self.hold=self.hold+dt if valid and self.previous_valid else 0.
        self.previous_valid=valid
        return self.hold>=2.-1e-9


SPEED=np.array([1.,1.,1.,1.5,2.,2.])

def rate_target(previous,desired,dt,lower,upper):
    return np.clip(previous+np.clip(desired-previous,-SPEED*dt,SPEED*dt),lower,upper)

class IK:
    def __init__(self,model):
        self.m=model; self.d=mujoco.MjData(model)
        self.sid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,'gripperframe')
        self.lo=model.jnt_range[:5,0]+.01
        self.hi=model.jnt_range[:5,1]-.01

    def frame(self,q):
        self.d.qpos[:5]=q
        mujoco.mj_kinematics(self.m,self.d)
        return self.d.site_xpos[self.sid].copy(),self.d.site_xmat[self.sid].reshape(3,3).copy()

    def solve(self,target,local=np.zeros(3),seed=None,pitch=0.,tries=5):
        """Target is a point at `local` in gripper site frame.

        Pitch=0 constrains site x and z horizontal (site y vertical).
        Pitch>0 is an explicit downward approach alternative.
        Yaw is unconstrained and emerges from the actual five-joint chain.
        """
        target=np.asarray(target)
        def residual(q):
            p,R=self.frame(q)
            return np.r_[p+R@local-target,.10*(R[2,0]+np.sin(pitch)),.10*R[2,2]]
        starts=[seed if seed is not None else [0,-.7,1.2,0,1.57],
                [0,-.7,1.2,0,-1.57],[0,.2,.4,-.8,1.57],
                [0,-1.3,1.5,.6,1.57],[0,.8,-1.2,.4,1.57]]
        results=[]
        for start in starts[:tries]:
            r=least_squares(residual,np.clip(start,self.lo,self.hi),bounds=(self.lo,self.hi),
                            max_nfev=120,ftol=1e-9,xtol=1e-9,gtol=1e-9)
            p,R=self.frame(r.x)
            poserr=np.linalg.norm(p+R@local-target)
            orienterr=np.linalg.norm([R[2,0]+np.sin(pitch),R[2,2]])
            margin=np.min(np.minimum(r.x-self.lo,self.hi-r.x))
            facing=np.dot(R[:2,0],target[:2]-[.008,0])
            score=poserr+.1*orienterr+max(0,-facing)
            results.append((score,r.x,poserr,orienterr,margin,R,p))
        return min(results,key=lambda x:x[0])


class Landing:
    def __init__(self):
        self.first_time=None
        self.touch_speed=None
        self.release_height=None
        self.rebound=0.
        self.slide=0.
        self.support_now=False
        self.dual_now=False
        self.last_dual_h=None
        self.previous_z=None
        self.previous_vz=None
        self.first_xy=None
        self.first_h=None
        self.air_gap=0.

    def sample(self,e):
        d=e.d
        p=d.xpos[e.body]
        h=float(world_corners(p,d.xmat[e.body].reshape(3,3))[:,2].min()-SURFACE)
        pairs=d.contact.geom
        active=set()
        for i in np.flatnonzero((pairs[:,0]==e.cg)|(pairs[:,1]==e.cg)):
            a,b=pairs[i]
            force=np.zeros(6)
            mujoco.mj_contactForce(e.m,d,int(i),force)
            if force[0]>.005: active.add(b if a==e.cg else a)
        self.dual_now=bool(e.fixed&active and e.moving&active)
        self.support_now=e.floor in active
        if self.dual_now: self.last_dual_h=h
        vz=float(d.qvel[e.m.jnt_dofadr[e.m.body_jntadr[e.body]]+2])
        if self.first_time is None and self.support_now:
            self.first_time=float(d.time)
            self.touch_speed=max(0.,-(self.previous_vz if self.previous_vz is not None else vz))
            self.release_height=max(0.,self.last_dual_h) if self.last_dual_h is not None else None
            self.first_xy=p[:2].copy();self.first_h=h
        if self.first_time is None and not self.dual_now:
            self.air_gap=max(self.air_gap,max(h,0.))
        if self.first_time is not None and d.time-self.first_time<=.5:
            self.rebound=max(self.rebound,h-self.first_h)
            self.slide=max(self.slide,float(np.linalg.norm(p[:2]-self.first_xy)))
        self.previous_vz=vz
        callback = getattr(e, 'landing_frame', None)
        if callback is not None:
            callback(e)


ROOT=Path(__file__).resolve().parents[1]
GOAL=np.array([.390,0.])
DT=.002
SUBSTEPS=50
# policy_node.py: planning reference and per-step joint jump limits (rad)
REFERENCE_LAG=.10
TARGET_JUMP_LIMIT=.24
SCALE=np.array([XYZ_SCALE,XYZ_SCALE,XYZ_SCALE,.22])
PHASES=PHASE_NAMES
# Control point relative to the fixed finger. The physical contact plane is calibrated in the model.
TOOL=np.array([-.005,0.,.0145])


class Env:
    goal_xy = GOAL
    def __init__(self, reward_version='z_peak'):
        self.reward_version=reward_version
        folder=ROOT/'models'
        scene=folder/'advanced_scene.xml'
        assets={p.relative_to(folder).as_posix():p.read_bytes() for p in folder.rglob('*') if p.is_file() and p!=scene}
        self.m=m=mujoco.MjModel.from_xml_string(scene.read_text(encoding='utf8'),assets)
        self.d=mujoco.MjData(m)
        self._observation_renderer=None
        self._observation_camera=m.camera("top_view").id
        self._top_homography=None
        # Cube XY the policy sees: camera detection, else jaw estimate while held, else last value (as on the robot).
        self.cube_tracker=CubeTracker()
        self.camera_history=deque()
        self.gripper_load=GripperLoad()
        self.cube_source='missing'
        self.previous_jaw_action=0.
        self.fk=mujoco.MjData(m)
        self.ik=IK(m)
        self.sid=m.site('gripperframe').id
        self.body=m.body('object_cube').id
        self.cg=m.geom('object_cube_geom').id
        self.floor=m.geom('floor').id
        self.fixed={i for i in range(m.ngeom) if m.geom(i).name.startswith('fixed_jaw_collision')}
        self.moving={i for i in range(m.ngeom) if m.geom(i).name.startswith('moving_jaw_collision')}
        self.robot={i for i in range(m.ngeom) if 0<m.geom_bodyid[i]<self.body and m.body(int(m.geom_bodyid[i])).name not in ('black_basket','white_basket')}
        self.gripper_geoms={i for i in self.robot if m.body(int(m.geom_bodyid[i])).name in ('gripper','moving_jaw_so101_v1')}
        self.link_geoms={i for i in self.robot-self.gripper_geoms if m.body(int(m.geom_bodyid[i])).name!='base'}
        self.ready=FOLDED.copy()
        if np.any(self.ready < m.actuator_ctrlrange[:,0]) or np.any(self.ready > m.actuator_ctrlrange[:,1]):
            raise ValueError("Folded initial joint outside actuator range")
        m.geom_solref[self.cg]=[.004,1]
        m.geom_solimp[self.cg]=[.98,.99,.001,.5,2]
        m.geom_priority[self.cg]=1
        m.actuator_forcerange[5]=[-.6,.8]
        # Real-robot servo and calibration errors (config.yaml realism; off = the ideal simulator).
        self.realism=Realism(m)
        self.visible_fraction=1.
        self.jp=np.zeros((3,m.nv));self.jr=np.zeros_like(self.jp)
        self.eye=np.eye(5)*1e-7

    def reset(self,seed):
        self.landing=Landing()
        rng=np.random.default_rng(seed)
        self.spawn=np.r_[rng.uniform(.270,.330),rng.uniform(-.060,.060),SURFACE+.0125]
        self.yaw=rng.uniform(-np.pi,np.pi)
        mujoco.mj_resetData(self.m,self.d)
        self.realism.sample(seed)
        self.d.qpos[:6]=self.d.ctrl[:]=self.ready
        self.arm_command=self.ready[:5].copy(); self.command_queue=deque(maxlen=512)
        self.last_target=self.d.qpos[:6].copy()+self.realism.joint_bias
        self.d.qpos[6:9]=self.spawn
        self.d.qpos[9:13]=[np.cos(self.yaw/2),0,0,np.sin(self.yaw/2)]
        mujoco.mj_forward(self.m,self.d)
        self.contact_history=AirborneTransport()
        self.tracker=SuccessTracker()
        self.phase=0;self.n=0;self.success=False;self.grasp=False;self.peak=0.;self.reason=''
        self.events=set()
        self.reward_state=RewardState()
        self.motion_history=MotionHistory()
        self.ik_scale=1.
        self.reward_terms={}
        self.cube_tracker.reset()
        self.previous_jaw_action=0.
        self.gripper_load.reset(self.d.qpos[5])
        self.measure()
        if self.touch: raise RuntimeError('initial contact')
        return self.obs()

    def measure(self):
        d=self.d
        self.cube=d.xpos[self.body].copy()
        self.rot=d.site_xmat[self.sid].reshape(3,3)
        cube_rot=d.xmat[self.body].reshape(3,3)
        self.tip=d.site_xpos[self.sid]+self.rot@TOOL
        self.pitch=pitch_from_rotation(self.rot)
        # Position of the cube measured against the fixed jaw, accounting for its projected width.
        extent=.0125*np.abs(self.rot[:,2]@cube_rot).sum()
        grasp_local=TOOL.copy()
        grasp_local[2]=CLOSED_PLANE_M+extent
        self.offset=self.cube-(d.site_xpos[self.sid]+self.rot@grasp_local)
        points=world_corners(self.cube,cube_rot)
        self.h=float(points[:,2].min()-SURFACE)
        self.inside=bool(np.max(np.abs(points[:,:2]-GOAL))<=.025)
        self.overflow=max(0.,float(np.max(np.abs(points[:,:2]-GOAL))-.025))
        self.goal_error=goal_error(points,GOAL)
        self.cube_rotation=cube_rot.copy()
        dof=self.m.jnt_dofadr[self.m.body_jntadr[self.body]]
        self.linear_speed=float(np.linalg.norm(d.qvel[dof:dof+3]))
        self.angular_speed=float(np.linalg.norm(d.qvel[dof+3:dof+6]))
        pairs=d.contact.geom
        found=set();touch=set()
        for i in np.flatnonzero((pairs[:,0]==self.cg)|(pairs[:,1]==self.cg)):
            a,b=pairs[i];other=b if a==self.cg else a
            if d.contact[i].dist<=0: touch.add(other)
            force=np.zeros(6);mujoco.mj_contactForce(self.m,d,int(i),force)
            if force[0]>.005:found.add(other)
        self.dual=bool(self.fixed&found and self.moving&found)
        self.touch=bool(self.robot&touch)
        self.support=self.floor in found
        self.opened=d.qpos[5]>=RELEASE_OPEN and not self.touch
        self.jaw=float(d.qpos[5])
        self.peak=max(self.peak,self.h)

    def finger_contact(self):
        """A jaw finger touches something other than the gripper itself (gripper load model)."""
        fingers=self.fixed|self.moving
        for contact in self.d.contact[:self.d.ncon]:
            if contact.dist>0: continue
            g1,g2=int(contact.geom1),int(contact.geom2)
            if (g1 in fingers)!=(g2 in fingers) and not (g1 in self.gripper_geoms and g2 in self.gripper_geoms):
                return True
            if (g1 in self.fixed and g2 in self.moving) or (g1 in self.moving and g2 in self.fixed):
                return True     # fingers closed on each other: the servo squeezes too
        return False

    def motor_target(self,a):
        # Shared measured-state Jacobian controller, no cube/phase input. With realism the
        # controller plans as policy_node does: from the encoder angles (true + zero error), but
        # from the previous command when the arm lags it by at most REFERENCE_LAG (the servos'
        # steady-state sag would otherwise be planned in again on every step and the arm would
        # creep down). The servos then turn the plan into true angles.
        bias=self.realism.joint_bias
        reference=self.d.qpos[:6].copy()+bias
        if self.realism.enabled:
            lag=float(np.max(np.abs(reference[:5]-self.last_target[:5])))
            reference[:5]+=(self.last_target[:5]-reference[:5])*min(1.,REFERENCE_LAG/max(lag,1e-9))
        target, self.ik_scale=guarded_target(reference,a,jaw_reference=self.d.ctrl[5])
        if self.ik_scale==0.:
            # Rejected step: hold the reference pose, keep the jaw command (as on the robot).
            target=reference.copy(); target[5]=self.d.ctrl[5]+bias[5]
        jump=float(np.max(np.abs(target[:5]-reference[:5])))
        if self.realism.enabled and jump>TARGET_JUMP_LIMIT:
            target[:5]=reference[:5]+(target[:5]-reference[:5])*(TARGET_JUMP_LIMIT/jump)
        self.last_target=target.copy()
        return target-bias

    def measured_frame(self):
        """Tool point, pitch and jaw as the robot reads them (zero, jaw and board errors)."""
        r=self.realism
        if not r.enabled:
            return self.tip, self.pitch, self.jaw
        fk=self.fk
        fk.qpos[:]=self.d.qpos; fk.qpos[:6]+=r.joint_bias
        mujoco.mj_kinematics(self.m,fk)
        rot=fk.site_xmat[self.sid].reshape(3,3)
        tip=fk.site_xpos[self.sid]+rot@TOOL
        return tip+np.array([0.,0.,r.height_bias]), pitch_from_rotation(rot), self.jaw+r.jaw_bias

    def camera_detection(self, *, add_noise=True):
        """Top camera at the real pose: visible cube pixels -> OBB corners -> board-plane XY.

        Segmentation gives the visible cube pixels (the robot hides the cube from above
        exactly as in the real image); the same corner-to-XY code runs on the robot.
        """
        m,d=self.m,self.d
        c=self._observation_camera
        if self._observation_renderer is None:
            self._observation_renderer=mujoco.Renderer(m, height=RENDER_HEIGHT, width=RENDER_WIDTH)
            self._observation_renderer.enable_segmentation_rendering()
            self._observation_option=mujoco.MjvOption()
            self._observation_option.geomgroup[3]=0  # collision debug meshes
            self._observation_option.sitegroup[:]=0  # no privileged goal/tip overlays
        if self._top_homography is None:
            self._top_homography=board_homography(d.cam_xpos[c], d.cam_xmat[c].reshape(3,3), float(m.cam_fovy[c]))
        self._observation_renderer.update_scene(d, camera="top_view", scene_option=self._observation_option)
        seg=self._observation_renderer.render()
        mask=(seg[:,:,0]==self.cg)&(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
        # Unoccluded image area of the cube: convex hull of its projected corners.
        pts=top_project(world_corners(self.cube,d.xmat[self.body].reshape(3,3)), d.cam_xpos[c], d.cam_xmat[c].reshape(3,3), float(m.cam_fovy[c]))
        if not np.isfinite(pts).all(): return None
        pts[:,1]*=RENDER_HEIGHT/IMAGE_HEIGHT
        full_area=float(cv2.contourArea(cv2.convexHull(pts.astype(np.float32))))
        # Share of the cube's top-camera footprint not hidden by the arm (reward and analysis).
        self.visible_fraction=float(np.clip(mask.sum()/max(full_area,1.),0.,1.))
        corners=corners_from_mask(mask, full_area)
        if corners is None: return None
        detection=detection_from_corners(corners, self._top_homography)
        r=self.realism
        if detection is not None and r.enabled and add_noise:
            detection=dataclasses.replace(detection,xy=np.asarray(detection.xy)+r.camera_bias+r.camera_jitter())
        return detection

    def close(self):
        if self._observation_renderer is not None:
            self._observation_renderer.close()
            self._observation_renderer=None

    def _capture(self):
        # Store misses too. The tracker sees them at delivery, not at exposure.
        detection=self.camera_detection()
        if self.camera_history and self.camera_history[-1][0]==self.n:
            self.camera_history.pop()
        self.camera_history.append((self.n, detection))

    def obs(self):
        # n counts 2 ms physics ticks. Reset at normal, ready, restored and custom starts.
        if self.n==0:
            self.camera_history.clear()
            self.cube_tracker.reset()
            self.camera_delay_ticks=round(self.realism.camera_delay_ms/(1000*DT))
            self.camera_phase=(-self.camera_delay_ticks) % SUBSTEPS
        if self.n==0 or self.n % SUBSTEPS==self.camera_phase:
            self._capture()
        else:
            # Current visibility is used for reward only, never sent to the actor here.
            self.camera_detection(add_noise=False)
        target=self.n-self.camera_delay_ticks
        while len(self.camera_history)>1 and self.camera_history[1][0]<=target:
            self.camera_history.popleft()
        # The ready pose is stationary before t=0. Hold its first frame during warm-up.
        self.camera_frame_tick,detection=self.camera_history[0]
        tip,pitch,jaw=self.measured_frame()
        # Jaw command in measured units, as policy_node compares its command with the encoder.
        jaw_command=float(self.d.ctrl[5]+self.realism.joint_bias[5])
        xy,self.cube_source=self.cube_tracker.update(self.n*DT, detection, tip[:2], jaw, jaw_command)
        override=None if self.cube_source in ('detected','missing') else xy
        return encode_observation(tip, jaw, GOAL, detection,
                                  self.motion_history.previous_action, self.motion_history.displacement,
                                  cube_xy_override=override, pitch=pitch,
                                  previous_pitch_action=self.motion_history.previous_pitch_action,
                                  pitch_delta=self.motion_history.pitch_delta,
                                  previous_jaw_action=self.previous_jaw_action)

    def step(self,action,frame=None):
        a=np.clip(np.asarray(action),-1,1)
        old=self.phase
        before=snapshot(self)
        self.reward_state.start_step()
        tip_before=self.tip.copy(); pitch_before=self.pitch
        jaw_board=False; link_board=False
        initial_substep=self.n
        self.contact_substep=-1
        start=self.d.qpos[:6].copy(); start[5]=self.d.ctrl[5]; goal=self.motor_target(a)
        goal[5]=min(goal[5],self.realism.jaw_max)
        r=self.realism
        load_every=int(round(DRIVER_DT/DT))
        if r.enabled:
            # arm_driver path: ramp from the last command to the new target over ramp_s at
            # 100 Hz, speed limited, then the bus/servo delay.
            ramp_start=self.arm_command.copy()
            delay_steps=int(round(r.delay_s/DT)); driver_every=int(round(1./DRIVER_HZ/DT))
        for k in range(5):
            self.d.ctrl[:]=start+(goal-start)*((k+1)/5)
            for i in range(10):
                if r.enabled:
                    sub=k*10+i
                    if sub%driver_every==0:
                        frac=min(1.,(sub+driver_every)*DT/max(r.ramp_s,1e-6))
                        want=ramp_start+(goal[:5]-ramp_start)*frac
                        limit=r.max_velocity*driver_every*DT
                        self.arm_command=self.arm_command+np.clip(want-self.arm_command,-limit,limit)
                    self.command_queue.append(self.arm_command.copy())
                    queue=self.command_queue
                    self.d.ctrl[:5]=queue[-1-delay_steps] if len(queue)>delay_steps else queue[0]
                previous_h=self.h
                mujoco.mj_step(self.m,self.d)
                self.n+=1
                if self.n%load_every==0:
                    self.gripper_load.update(goal[5],float(self.d.qpos[5]),float(self.d.qvel[5]),self.finger_contact())
                self.measure()
                if self.camera_phase and self.n % SUBSTEPS==self.camera_phase:
                    # A 150 ms sensor samples at 50, 150, 250 ... ms for a 10 Hz policy.
                    visibility=self.visible_fraction
                    self._capture()
                    self.visible_fraction=visibility
                # Actual board contacts; cube contact alone is never penalised.
                for contact in self.d.contact:
                    if contact.dist>0: continue
                    g1,g2=int(contact.geom1),int(contact.geom2)
                    if self.floor not in (g1,g2): continue
                    other=g2 if g1==self.floor else g1
                    jaw_board |= other in self.gripper_geoms
                    link_board |= other in self.link_geoms
                if self.touch and self.contact_substep<0:
                    self.contact_substep=self.n-initial_substep
                air=self.h>.002 and not self.support
                dist=self.contact_history.update(self.cube[:2],air and self.dual)
                # Lift/carry statistics only; success is the reward's place-and-retreat check.
                self.tracker.update(DT,inside=self.inside,supported=self.support,
                  released=self.opened,bilateral=self.dual,airborne=air,air_xy=dist)
                self.grasp|=self.dual
                self.reward_state.sample(self,DT,previous_h)
                self.success=self.reward_state.success
                if self.success or self.n>=15000:break
            if self.success or self.n>=15000:break
        self.reward_state.terms["blocked_motion"]=self.motion_history.update(
            a[:3],tip_before,self.tip,full_step=self.n-initial_substep==SUBSTEPS)
        self.motion_history.update_pitch(a[4],pitch_before,self.pitch)
        self.reward_state.terms['gripper_board']=-.5 if jaw_board else 0.
        self.reward_state.terms['link_board']=-1. if link_board else 0.
        reward=transition_reward(self,old,a,before,PHASES)
        self.previous_jaw_action=float(a[3])
        if frame:frame(self)
        return self.obs(),float(reward),bool(self.reason)

    def result(self,seed):
        return dict(seed=seed,start_x=self.spawn[0],start_y=self.spawn[1],start_yaw=self.yaw,
            success=bool(self.success),reason=self.reason,seconds=round(self.n*DT,3),grasp=bool(self.grasp),
            lifted=bool(self.tracker.lifted),carried=bool(self.tracker.carried),height_mm=round(1000*self.peak,2),
            final_x=self.cube[0],final_y=self.cube[1],inside=self.inside,supported=self.support,
            released=bool(self.reward_state.released),hold_s=round(self.reward_state.stable_time,3),
            grasp_quality=round(self.reward_state.quality,3),stages=sorted(self.reward_state.milestones))




def project_directory():
    return ROOT

class MovingJawContactEnv(gym.Env):
    metadata = {'render_modes':['rgb_array'], 'render_fps':10}
    environment_version = ENVIRONMENT_VERSION
    scenario_names = ('straight','diagonal_left','diagonal_right')
    uses_shared_object_region = True

    def __init__(self, render_mode=None):
        self.physics = Env()
        self.model, self.data = self.physics.m, self.physics.d
        self.observation_space=spaces.Box(-np.inf,np.inf,shape=(OBSERVATION_SIZE,),dtype=np.float32)
        self.action_space=spaces.Box(-1.,1.,shape=(ACTION_SIZE,),dtype=np.float32)
        self.render_mode=render_mode
        self._renderer=None
        self._camera_id=self.model.camera('top_view').id
        self._moving_tip_site_id=self.model.site('moving_fingertip').id

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        requested=(options or {}).get('scenario')
        if requested is not None and requested not in self.scenario_names:
            raise ValueError(f'Unknown scenario: {requested}')
        trial=seed if seed is not None else int(self.np_random.integers(2**31))
        for _ in range(200):
            obs=self.physics.reset(trial)
            delta=GOAL[1]-self.physics.cube[1]
            self._scenario_name='straight' if abs(delta)<=.025 else ('diagonal_left' if delta>0 else 'diagonal_right')
            if requested is None or self._scenario_name==requested: break
            trial=int(self.np_random.integers(2**31))
        else: raise RuntimeError('Could not sample the requested scenario')
        self.physics.contact_substep=-1
        self.physics.reward_terms={}
        self._elapsed_steps=0
        return obs,self.info(0.)

    def step(self, action):
        if np.shape(action)!=(ACTION_SIZE,) or not np.isfinite(action).all():
            raise ValueError('Expected 5 finite XYZ, gripper, pitch controls')
        obs,reward,done=self.physics.step(action)
        self._elapsed_steps+=1
        return obs,reward,self.physics.success,done and not self.physics.success,self.info(reward)

    def info(self,reward):
        e=self.physics
        return dict(camera_delay_ms=e.realism.camera_delay_ms,
              camera_frame_age_ms=round((e.n-e.camera_frame_tick)*DT*1000),
              object_position=e.cube.copy(),target_position=self.cube_position(True),
            eef_position=e.tip.copy(),distance_between_cubes=float(np.linalg.norm(e.cube[:2]-GOAL)),
            phase=int(e.phase),is_success=bool(e.success),is_failure=False,failure_reason='' if e.success else e.reason,
            scenario=self._scenario_name,elapsed_steps=self._elapsed_steps,
            contact_latched=e.contact_substep>=0,contact_substep=e.contact_substep,
            target_robot_contact=False,ik_rejected=e.ik_scale==0.,ik_scale=e.ik_scale,pitch=e.pitch,reward_terms=dict(e.reward_terms),
            blocked_steps=e.motion_history.blocked_steps, motion_progress_ratio=e.motion_history.progress_ratio)

    def cube_position(self,target=False):
        return np.r_[GOAL,SURFACE] if target else self.physics.cube.copy()

    def eef_pixel(self):
        return self._project_pixel(self.physics.tip)

    def cube_pixel(self,target=False):
        return self._project_pixel(self.cube_position(target))

    def cube_bbox_pixels(self,target=False):
        if target: pts=self.spawn_region_pixels(target=True)
        else:
            e=self.physics
            pts=np.array([self._project_pixel(p) for p in world_corners(e.cube,e.d.xmat[e.body].reshape(3,3))])
        return pts.min(axis=0),pts.max(axis=0)

    def spawn_region_pixels(self,*,target=False,scenario=None):
        x,y=(GOAL if target else [.300,0])
        dx,dy=(.025,.025) if target else (.030,.060)
        return np.array([self._project_pixel(np.array([x+i*dx,y+j*dy,SURFACE])) for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]])


    def _project_pixel(self, point_world: np.ndarray) -> np.ndarray:
        # Same camera model as the observation (16:9 field in a 640x480 image).
        return top_project(point_world, self.data.cam_xpos[self._camera_id],
                           self.data.cam_xmat[self._camera_id].reshape(3, 3),
                           float(self.model.cam_fovy[self._camera_id]))[0]
    def moving_tip_pixel(self) -> np.ndarray:
        return self._project_pixel(
            self.data.site_xpos[self._moving_tip_site_id]
        )
    def render_camera(self, camera_name: str = "top_view") -> Optional[np.ndarray]:
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH
            )
        option = mujoco.MjvOption()
        option.geomgroup[4] = 1
        if camera_name == "top_view":
            # Real top image: 16:9 capture resized to 640x480. The cosmetic workstation
            # mesh (group 4) is hidden, as in the observation render.
            option.geomgroup[4] = 0
            if getattr(self, "_top_renderer", None) is None:
                self._top_renderer = mujoco.Renderer(self.model, height=RENDER_HEIGHT, width=RENDER_WIDTH)
            self._top_renderer.update_scene(self.data, camera=camera_name, scene_option=option)
            return cv2.resize(self._top_renderer.render(), (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_LINEAR)
        self._renderer.update_scene(self.data, camera=camera_name, scene_option=option)
        return self._renderer.render().copy()
    def render(self) -> Optional[np.ndarray]:
        return self.render_camera("top_view")
    def close(self) -> None:
        self.physics.close()
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if getattr(self, "_top_renderer", None) is not None:
            self._top_renderer.close()
            self._top_renderer = None


PushEnv = MovingJawContactEnv
