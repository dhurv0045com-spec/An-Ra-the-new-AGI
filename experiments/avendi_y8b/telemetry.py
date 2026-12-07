"""Preregistered numerical measurements taken before clipping and after the actual update."""
import torch
from collections import defaultdict

MILESTONES = (1,8,32,64,128,256,512,1024,2048)


@torch.no_grad()
def begin(model):
    snap={}
    groups=defaultdict(lambda:dict(scalars=0,nonzero_gradient=0,weight_squared=0.,gradient_squared=0.))
    for name,p in model.named_parameters():
        if not p.requires_grad:
            continue
        snap[name]=p.detach().clone()
        g=groups[name.split('.')[0]]
        g['scalars']+=p.numel()
        g['weight_squared']+=float(p.float().square().sum())
        if p.grad is not None:
            g['nonzero_gradient']+=int(torch.count_nonzero(p.grad))
            g['gradient_squared']+=float(p.grad.float().square().sum())
    return snap,dict(groups)


@torch.no_grad()
def finish(model,measurement):
    snap,groups=measurement
    for name,p in model.named_parameters():
        if name not in snap:
            continue
        delta=p-snap[name]
        g=groups[name.split('.')[0]]
        g['update_squared']=g.get('update_squared',0.)+float(delta.float().square().sum())
        g['changed_scalars']=g.get('changed_scalars',0)+int(torch.count_nonzero(delta))
    for g in groups.values():
        g['update_to_weight']=(g['update_squared']/max(1e-30,g['weight_squared']))**.5
        g['gradient_l2']=g['gradient_squared']**.5
    return groups
