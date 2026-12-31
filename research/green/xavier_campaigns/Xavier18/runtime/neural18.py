"""Learn the prior from revealed demonstrations without future-query supervision."""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from belief18 import N, GROUPS, BINS, RATES, tables, structural, history_partitions, encode

@lru_cache(None)
def training_schedules():
    # No history equivalent to the three held-out transfer partitions can occur.
    exclude={(1,(14,)), (1,(2,12)), (5,(10,))}
    schedules=[]
    for current,others,_ in history_partitions():
        if (current,tuple(sorted(others))) in exclude:continue
        schedules.append([0 if (1<<i)&current else next(j+1 for j,g in enumerate(others)
                                                         if (1<<i)&g) for i in range(4)])
    assert len(schedules)==49
    return torch.tensor(schedules,dtype=torch.long)

def demonstrations(seed,n,device):
    """Return only the transcript. No future inputs, clean test labels or task IDs."""
    gen=torch.Generator().manual_seed(seed)
    def rand(*shape):return torch.rand(shape,generator=gen)
    ids=rand(n,127).topk(8,dim=1).indices+1
    bits=torch.arange(8)
    x=((ids[...,None]>>bits)&1)^(rand(n,8,1)<.5).long()
    rules=rand(n,5,8).argsort(-1)
    schedule=training_schedules()[torch.randint(49,(n,),generator=gen)]
    order=torch.cat([schedule,torch.zeros(n,4,dtype=torch.long)],dim=-1)
    emitted=x.gather(-1,rules[torch.arange(n)[:,None],order])
    words=(torch.arange(256)[:,None]>>bits)&1
    mask=words.sum(1)==x[:,4].sum(1,keepdim=True)
    guesses=words[rand(n,256).masked_fill(~mask,-1).topk(6).indices]
    feedback=(guesses==emitted[:,4:5]).all(-1)
    h=torch.zeros(n,13,20)
    h[:,:4,:8]=x[:,:4]*2-1
    h[:,:4,8:16]=emitted[:,:4]*2-1
    h[:,:4,17]=1
    h[:,4:10,:8]=x[:,4:5]*2-1
    h[:,4:10,8:16]=guesses*2-1
    h[:,4:10,18]=feedback.float()*2-1
    h[:,10:,:8]=x[:,5:]*2-1
    rate=(rand(n,1,1)*.44-.055).clamp_min(0.)
    corrupted=emitted[:,5:]^(rand(n,3,8)<rate).long()
    h[:,10:,8:16]=2*corrupted-1
    h[:,10:,17]=1
    return h.to(device)

def descriptors(ev):
    """Only statistics available BEFORE the three replies. No purchased output features."""
    h=ev.public
    n=len(h)
    device=h.device
    count=ev.histogram.sum(-1)
    norm=(ev.prior+(count/N).log()).logsumexp(1,keepdim=True)
    prior=(ev.prior-norm).clamp(-20,20)
    sim=tables(device)[2]
    masks=torch.arange(16,device=device)
    member=((masks[:,None]>>torch.arange(4,device=device))&1).float()
    k=member.sum(-1)
    recency=(member*torch.arange(1,5,device=device)).amax(1)
    pairs=(member[:,:-1]*member[:,1:]).sum(-1)
    single=ev.subset_count[:,[1,2,4,8]]
    both=ev.subset_count[:,(1<<torch.arange(4,device=device))[:,None]|(1<<torch.arange(4,device=device))]
    pair_ok=(both>0).float().mean(-1)
    valid=(ev.subset_count>0).float()
    hint=count@sim
    hint_rel=hint/ev.subset_count.clamp_min(1)
    cnt=(count>0).float()
    index=masks^15
    base=(ev.subset_count/N).clamp_min(1e-8).log()/10
    freq=(count/N).clamp_min(1e-8).log()/10
    logmass=(prior+freq*10).clamp(-20,0)/10
    known_sign=(h[:,4:10,18]>0).float().sum(-1)
    fixed=torch.cat([member,k[:,None]/4,recency[:,None]/4,pairs[:,None]/3,
                     (k==0).float()[:,None]],1)[None].expand(n,-1,-1)
    global_features=torch.cat([pair_ok,(single/N).clamp_min(1e-8).log()/5,
                               known_sign[:,None],valid.mean(1,keepdim=True),
                               cnt.mean(1,keepdim=True),norm.clamp(-20,0)/10],1)
    dynamic=torch.stack([freq,base,prior/10,logmass,cnt,valid,hint_rel,
                         valid[:,index],base[:,index],(hint>0).float(),
                         pair_ok@member.T/4, (pair_ok@(1-member).T)/4],-1)
    desc=torch.cat([fixed,dynamic,global_features[:,None,:].expand(-1,16,-1)],-1)
    if desc.size(-1)!=32:raise ValueError(desc.shape)
    return desc

class ContextModel(nn.Module):
    """Bounded learned adjustment to the generative prior and reply-noise mixture.

    The inherited encoder can provide a frozen representation. All updates are
    isolated from the original model. A matched model can disable its contribution.
    """
    def __init__(self,base,arm="shared"):
        super().__init__()
        if arm not in ("shared","features"):raise ValueError(arm)
        self.arm=arm
        self.base=base.requires_grad_(False).eval()
        self.input=nn.Sequential(nn.Linear(32,96),nn.SiLU(),nn.Linear(96,96))
        self.project=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,96))
        if arm=="features":self.project.requires_grad_(False)
        self.mix=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,96),nn.SiLU(),nn.Linear(96,96))
        self.location=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,1,bias=False))
        self.reliability=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,len(RATES)))
        nn.init.normal_(self.location[-1].weight,std=.002)
        nn.init.normal_(self.reliability[-1].weight,std=.002)
        nn.init.zeros_(self.reliability[-1].bias)
    def train(self,mode=True):
        super().train(mode)
        self.base.eval()
        return self
    def deltas(self,features,disable_backbone=False):
        z=self.input(features)
        if self.arm=="shared" and not disable_backbone:
            with torch.no_grad():
                raw=self.base.context(self.base.project(features))
                hidden=raw+self.base.mix(raw)+self.base.transfer(raw)
            z=z+self.project(hidden)
        mean=z.mean(1,keepdim=True)
        z=z+self.mix(torch.cat([z,mean.expand_as(z)],dim=-1))
        prior=4*torch.tanh(self.location(z).squeeze(-1)/4)
        rate=self.reliability(z.mean(1)).log_softmax(-1)
        return prior,rate
    def weights(self,ev,disable_backbone=False):
        prior,rate=self.deltas(descriptors(ev),disable_backbone)
        return ev.prior+prior,rate
    def forward(self,ev,disable_backbone=False):
        prior,rate=self.weights(ev,disable_backbone)
        noise=(ev.log_noise+rate[:,None]).logsumexp(-1)
        return prior[:,:,None]+noise[:,None,:]
    def loss(self,ev):
        """Exact negative log probability of the observed public replies.

        Normalize BEFORE any purchases. Never compare the selected mapping with a
        private target. The unknown permutation and latent noise are integrated.
        """
        prior,rate=self.weights(ev)
        available=ev.histogram.sum(-1)
        log_z=(prior+available.log()).logsumexp(1)
        likelihood=(ev.log_noise+rate[:,None]).logsumexp(-1)
        log_y=(prior[:,:,None]+ev.histogram.log()+likelihood[:,None,:]).flatten(1).logsumexp(1)
        return (log_z-log_y).mean()/24

def export_model(net):
    return {"arm":net.arm,"prior":{k:v.cpu() for k,v in net.state_dict().items()
                                  if not k.startswith("base.")}}

def restore_model(base,state,device):
    net=ContextModel(base,state["arm"])
    missing,unexpected=net.load_state_dict(state["prior"],strict=False)
    if unexpected or any(not k.startswith("base.") for k in missing):
        raise ValueError("Incomplete prior")
    return net.to(device).eval()
