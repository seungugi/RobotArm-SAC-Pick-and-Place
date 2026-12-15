"""Run on Jetson with PyTorch; no cloudpickle execution. Only supplied SAC MLP architecture supported."""
import argparse,io,json,re,zipfile,hashlib
from pathlib import Path
import numpy as np
import torch
# Single source of truth: the training task contract.
_CONTRACT = Path(__file__).resolve().parents[1] / 'sac_lab' / 'week12_sac' / 'task_contract.py'
ENVIRONMENT_VERSION = re.search(r"^ENVIRONMENT_VERSION = '([^']+)'", _CONTRACT.read_text(), re.M).group(1)

def export(path,out):
    with zipfile.ZipFile(path) as z:
        d=json.loads(z.read('data'))
        if d.get('environment_version') != ENVIRONMENT_VERSION or d['observation_space']['_shape'] != [20] or d['action_space']['_shape'] != [5]:
            raise ValueError(f'Policy environment {d.get("environment_version")!r} is not {ENVIRONMENT_VERSION!r}; train with the current sac_lab first')
        assert d['policy_kwargs'].get('net_arch')==[128,128] and not d['policy_kwargs'].get('use_sde',False)
        assert d['action_space']['low']=='[-1. -1. -1. -1. -1.]' and d['action_space']['high']=='[1. 1. 1. 1. 1.]'
        sd=torch.load(io.BytesIO(z.read('policy.pth')),map_location='cpu',weights_only=True)
    arrays={}; keys=['actor.latent_pi.0','actor.latent_pi.2','actor.mu']
    for i,k in enumerate(keys):
        arrays[f'w{i}']=sd[k+'.weight'].detach().numpy().astype(np.float32)
        arrays[f'b{i}']=sd[k+'.bias'].detach().numpy().astype(np.float32)
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    np.savez(out,**arrays)
    rng=np.random.default_rng(42); x=rng.normal(size=(1024,20)).astype(np.float32)
    y=x.copy(); t=torch.from_numpy(x)
    for i,k in enumerate(keys):
        y=y@arrays[f'w{i}'].T+arrays[f'b{i}']; t=torch.nn.functional.linear(t,sd[k+'.weight'],sd[k+'.bias'])
        if i<2: y=np.maximum(y,0); t=torch.relu(t)
        else: y=np.tanh(y); t=torch.tanh(t)
    error=float(np.max(np.abs(y-t.detach().numpy()))); assert error<2e-5, error
    meta={'source':Path(path).name,'source_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'actor_sha256':hashlib.sha256(Path(out).read_bytes()).hexdigest(),'steps':d['num_timesteps'],'max_numpy_torch_error':error,'test_samples':len(x),'architecture':'20-128-ReLU-128-ReLU-5-tanh','environment_version':ENVIRONMENT_VERSION}
    Path(out).with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n'); print(meta)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('policy'); p.add_argument('output'); a=p.parse_args(); export(a.policy,a.output)
