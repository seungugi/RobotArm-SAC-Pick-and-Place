"""Convert a 640x480 OBB to the same fixed-plane geometry as training."""
from pathlib import Path
import cv2
import numpy as np
import yaml
from .observation import CubeDetection,pixels_to_plane,SURFACE,CUBE_SIDE,IMAGE_WIDTH,IMAGE_HEIGHT
from .runtime_profiles import METHOD, project, validated_matrix
from .top_camera import detection_from_corners
from .runtime_profiles import CAMERA_FILE, fingerprint, load_profile, fit_camera, corrected_xy

class Camera:
    def __init__(self,path,allow_unconfirmed=False,*,field=True):
        cfg=yaml.safe_load(Path(path).read_text())
        if not cfg.get('confirmed',False) and not allow_unconfirmed: raise ValueError('camera calibration is not confirmed')
        if cfg['image_size']!=[IMAGE_WIDTH,IMAGE_HEIGHT]: raise ValueError('calibrate at 640x480 resized image')
        self.H=None
        self.cube_H=None
        profile=Path(path).with_name(CAMERA_FILE)
        if field and profile.exists() and cfg.get('method') != METHOD:
            raise ValueError('cube_grid9 requires the matching board homography')
        # Optional translation in the board plane.
        self.offset=np.array(cfg.get('xy_offset_m',[0.,0.]),dtype=float).reshape(2)
        if not np.isfinite(self.offset).all() or np.linalg.norm(self.offset)>.05: raise ValueError('xy_offset_m must be finite and under 5 cm')
        if cfg.get('method') == METHOD:
            self.H=validated_matrix(cfg, require_confirmed=not allow_unconfirmed)
            if field and profile.exists():
                data=load_profile(profile,'cube_grid9_v1',fingerprint(cfg))
                errors=np.asarray(data['check_mm'],float)
                if (errors.shape!=(4,) or not np.isfinite(errors).all() or np.min(errors)<0
                        or np.max(errors)>5. or np.mean(errors**2)>9.):
                    raise ValueError('cube_grid9 requires passing independent checks')
                self.cube_H,_=fit_camera(data['pixels'], self.H)
                self.offset=np.zeros(2)  # calibrated from raw pixels, no second static XY shift
            return
        if cfg.get('method') not in (None, 'pinhole_v1'):
            raise ValueError('unknown calibration method')
        self.K=np.array(cfg['camera_matrix'],dtype=float).reshape(3,3)
        self.dist=np.array(cfg['distortion'],dtype=float).reshape(-1)
        self.position=np.array(cfg['camera_position_base'],dtype=float).reshape(3)
        self.rotation=np.array(cfg['camera_rotation_mujoco_to_base'],dtype=float).reshape(3,3)
        if not all(np.isfinite(a).all() for a in (self.K,self.dist,self.position,self.rotation)): raise ValueError('nonfinite calibration')
        if min(self.K[0,0],self.K[1,1])<=0 or not np.allclose(self.rotation.T@self.rotation,np.eye(3),atol=1e-4) or np.linalg.det(self.rotation)<.99: raise ValueError('invalid camera matrix/rotation')
        if self.position[2]<=SURFACE+CUBE_SIDE: raise ValueError('camera must be above reference plane')
    def detection(self,corners):
        p=np.asarray(corners,dtype=float).reshape(-1,2)
        if len(p)==0: return None
        if p.shape!=(4,2) or not np.isfinite(p).all(): return None
        if np.any(p<0) or np.any(p>np.array([IMAGE_WIDTH-1,IMAGE_HEIGHT-1])): return None
        if self.H is not None:
            # Same corner-to-XY code as the training camera (top_camera.py), plus the measured offset.
            d=detection_from_corners(p,self.H)
            if d is not None and self.cube_H is not None:
                xy=corrected_xy(p.mean(axis=0),self.cube_H,d.xy)
                return None if xy is None else CubeDetection(xy+self.offset,d.yaw,d.apparent_size)
            if d is None or not self.offset.any(): return d
            return CubeDetection(d.xy+self.offset,d.yaw,d.apparent_size)
        else:
            p=cv2.undistortPoints(p.reshape(-1,1,2),self.K,self.dist,P=self.K).reshape(-1,2)
            xy=pixels_to_plane(p,self.position,self.rotation,(self.K[0,0],self.K[1,1],self.K[0,2],self.K[1,2]),SURFACE+CUBE_SIDE)
        if xy is None: return None
        center,(a,b),angle=cv2.minAreaRect(xy.astype(np.float32))
        size=float(np.sqrt(a*b)/CUBE_SIDE)
        if not .25<=size<=4. or min(a,b)<=0 or max(a,b)/min(a,b)>2.5: return None
        return CubeDetection(np.array(center)+self.offset,float(np.deg2rad(angle)),size)

def mock_detection(seed):
    rng=np.random.default_rng(seed)
    return CubeDetection(np.array([rng.uniform(.270,.330),rng.uniform(-.060,.060)]),rng.uniform(-np.pi,np.pi),1.)
