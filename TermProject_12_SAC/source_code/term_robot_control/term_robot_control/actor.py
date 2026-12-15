"""Deterministic SAC actor: Linear-ReLU-Linear-ReLU-Linear-tanh."""
import hashlib
import numpy as np
from .observation import OBSERVATION_SIZE
class Actor:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as data:
            self.layers=[(data[f'w{i}'].copy(),data[f'b{i}'].copy()) for i in range(3)]
        expected=[(128,OBSERVATION_SIZE),(128,128),(5,128)]
        for (w,b),s in zip(self.layers,expected):
            if w.shape!=s or b.shape!=(s[0],) or not np.isfinite(w).all() or not np.isfinite(b).all(): raise ValueError('Invalid actor weights')
    def predict(self,obs):
        x=np.asarray(obs,dtype=np.float32)
        if x.shape!=(OBSERVATION_SIZE,) or not np.isfinite(x).all(): raise ValueError('Invalid observation')
        for i,(w,b) in enumerate(self.layers):
            x=w@x+b
            x=np.maximum(x,0.) if i<2 else np.tanh(x)
        if not np.isfinite(x).all(): raise ValueError('Invalid action')
        return x

def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
