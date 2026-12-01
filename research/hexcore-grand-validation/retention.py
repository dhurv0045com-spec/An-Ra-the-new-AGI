"""Consolidation and optimizer-state migration for independently forked retention children."""
import torch

@torch.no_grad()
def consolidate(layer, features):
    return layer.consolidate_subspace(features)

@torch.no_grad()
def expand(layer, optimizer, extra_units=4, min_nullity=2):
    old=(layer.w1, layer.w2)
    for parameter in old:
        for name,value in optimizer.state.get(parameter,{}).items():
            if torch.is_tensor(value) and value.numel()>1 and value.shape!=parameter.shape:
                raise ValueError(f"no certified migration for {name}")
    if not layer.expand_if_exhausted(extra_units=extra_units,min_nullity=min_nullity):
        return False
    for before,after in zip(old,(layer.w1,layer.w2)):
        for group in optimizer.param_groups:
            group["params"]=[after if p is before else p for p in group["params"]]
        prior=optimizer.state.pop(before,{})
        new={}
        for name,value in prior.items():
            if torch.is_tensor(value) and value.shape==before.shape:
                dest=value.new_zeros(after.shape)
                dest[tuple(slice(0,d) for d in value.shape)].copy_(value)
                new[name]=dest
            elif torch.is_tensor(value) and value.numel()>1:
                raise ValueError(f"no certified migration for {name}")
            else:
                new[name]=value
        optimizer.state[after]=new
    return True
