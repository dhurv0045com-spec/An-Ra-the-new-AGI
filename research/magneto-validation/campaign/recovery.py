"""Palantiri exact state for in-flight fits. Publish only complete generations."""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
import torch
from anra_v5.planthir.checkpoint_intelligence import (
    save_exact_checkpoint_with_providers, restore_exact_checkpoint_with_providers)
from anra_v5.planthir.incremental import verify_recovery_next_step_parity


class Recovery:
    def __init__(self,job,device,folder):
        super().__init__(job,device,folder)
        self.directory=folder/'restart'
        self.extra={}
        self.cursor=0
        self.interval=int(os.environ.get('MAGNETO_INTERVAL','128'))

    def checkpoint(self,step,model,opt,rng=None,extra=None):
        if step % self.interval:
            return
        root=self.directory
        root.mkdir(exist_ok=True)
        target=root/str(step)
        if target.exists():
            raise RuntimeError('duplicate optimizer checkpoint')
        temp=Path(tempfile.mkdtemp(dir=root,prefix='.pending-'))
        stream=rng.getstate() if rng is not None else None
        providers={'mechanism':dict(extra=extra or {},stream=stream,curve=self.logs,
                                    reached=sorted(getattr(self,'reached',())))}
        save_exact_checkpoint_with_providers(temp,model_state=model.state_dict(),
            optimizer_state=opt.state_dict(),stream_cursor=step,
            rng_state=dict(cpu=torch.get_rng_state(),python=random.getstate(),
                gpu=torch.cuda.get_rng_state(self.device) if self.device.startswith('cuda') else None),
            metadata=dict(job=self.job['job_id'],device=self.device,initial=self.initial),
            state_providers=providers)
        temp.replace(target)
        for prev in root.iterdir():
            if prev.name.isdigit() and prev!=target:
                shutil.rmtree(prev)
        print('Checkpoint',self.job['job_id'],step,flush=True)

    def restore(self,model,opt,rng=None):
        folders=[p for p in self.directory.glob('*') if p.name.isdigit()]
        if not folders:
            return 0
        folder=max(folders,key=lambda p:int(p.name))
        # Reject unsafe or redirected paths before the provider loads tensors.
        manifest=json.loads((folder/'CHECKPOINT_PROVIDERS_MANIFEST.json').read_bytes())
        if (manifest['core_file']!='exact_core_state.pt' or set(manifest['providers'])!={'mechanism'}
            or manifest['providers']['mechanism']['file']!='providers/mechanism.pt'):
            raise ValueError('Unexpected checkpoint path')
        for name in ['exact_core_state.pt','providers/mechanism.pt']:
            torch.load(folder/name,map_location='cpu',weights_only=True)
        data=restore_exact_checkpoint_with_providers(folder,require_all_providers=False)
        state=data['core_state']
        if state['metadata']['job']!=self.job['job_id'] or state['metadata']['initial']!=self.initial:
            raise ValueError('Checkpoint identity mismatch')
        model.load_state_dict(state['model_state'],strict=True)
        opt.load_state_dict(state['optimizer_state'])
        random.setstate(state['rng_state']['python'])
        torch.set_rng_state(state['rng_state']['cpu'])
        if self.device.startswith('cuda'):
            torch.cuda.set_rng_state(state['rng_state']['gpu'],self.device)
        other=data['provider_states']['mechanism']
        if rng is not None:
            rng.setstate(other['stream'])
        self.logs=other['curve']
        if hasattr(self,'reached'):
            self.reached.update(other['reached'])
        self.extra=other['extra']
        self.cursor=int(state['stream_cursor'])
        if self.cursor!=int(folder.name):
            raise ValueError('Checkpoint cursor mismatch')
        print('Restored',self.job['job_id'],self.cursor,flush=True)
        return self.cursor


def parity():
    """Test actual provider save/load with a real AdamW step and private stream."""
    class Probe(Recovery):
        def __init__(self,path):
            self.directory=path
            self.job={'job_id':'parity'}
            self.interval=1
            self.device='cpu'
            self.initial='parity'
            self.logs=[]
    def build():
        torch.manual_seed(87)
        model=torch.nn.Linear(4,2)
        opt=torch.optim.AdamW(model.parameters(),lr=.002)
        rng=random.Random(718)
        state=[model,opt,rng,0]
        step(state)
        return state
    def sha(tensors):
        h=hashlib.sha256()
        for v in tensors:
            h.update(v.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    def step(state):
        m,opt,rng,i=state
        x=torch.randn(8,4)*rng.random()
        loss=m(x).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        state[3]=i+1
        return dict(weight_sha256=sha(m.parameters()),loss=float(loss.detach()),stream_cursor=i+1,
                    scaler_state_digest='FP32',rng_state_digest=sha([torch.get_rng_state()])+str(rng.getstate()),
                    optimizer_state_digest=sha([v for s in opt.state.values() for v in s.values()]))
    def save(state,path):
        Probe(path).checkpoint(state[3],*state[:3])
    def load(path):
        state=build()
        torch.rand(20)
        state[3]=Probe(path).restore(*state[:3])
        return state
    with tempfile.TemporaryDirectory() as d:
        result=verify_recovery_next_step_parity(build,step,save,load,d,loss_atol=0.)
    if not result['passed']:
        raise RuntimeError(result['mismatches'])
    return result['schema']
