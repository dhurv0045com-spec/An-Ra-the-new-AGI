"""Joint belief over the unknown bit assignment, stale examples and reply errors.

The hypothesis space is the benchmark's known operation family (8! assignments).
The order in which contexts recur and which answers are wrong remain hidden.
No query target, source reliability flag or schedule is used by the predictor.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
import math
import numpy as np
import torch

WORDS = 256
N = math.factorial(8)
BINS = 25
GROUPS = 16
RATES = (0., .035, .11, .21, .32, .42)

def byte(x):
    """Pack a {-1,1} or {0,1} tensor, least significant coordinate first."""
    return ((x > 0).long() << torch.arange(8,device=x.device)).sum(-1)

def unpack(x):
    return (x[...,None] >> torch.arange(8,device=x.device)) & 1

@lru_cache(maxsize=3)
def tables(device):
    ix=np.asarray(list(permutations(range(8))),np.uint8)
    values=np.arange(WORDS,dtype=np.uint8)[:,None]
    table=np.zeros((WORDS,N),np.uint8)
    for i in range(8):
        table |= ((values >> ix[None,:,i]) & 1) << i
    count=np.array([v.bit_count() for v in range(WORDS)],np.uint8)
    masks=torch.arange(GROUPS,device=device)
    subsets=(masks[:,None].bitwise_and(masks[None,:])==masks[None,:]).float()
    return torch.as_tensor(table,device=device),torch.as_tensor(count,device=device),subsets

def history_partitions():
    """All possible assignments of four past examples plus the present to contexts."""
    rows=[]
    def extend(prefix,prob):
        if len(prefix)==5:
            current=prefix[-1]
            masks=[sum((1<<i) for i,k in enumerate(prefix[:4]) if k==j) for j in range(max(prefix)+1)]
            rows.append((masks.pop(current),masks,prob))
            return
        # Earlier contexts can recur. Favor a recent context but permit a new one.
        weights=[sum(.25+.45**(len(prefix)-1-i) for i,x in enumerate(prefix) if x==k)
                 for k in range(max(prefix)+1)]+[.75]
        for k,w in enumerate(weights):
            extend(prefix+[k],prob*w/sum(weights))
    extend([0],1.)
    assert len(rows)==52 and abs(sum(row[2] for row in rows)-1)<1e-10
    return rows

@lru_cache(maxsize=3)
def structural(device):
    parts=history_partitions()
    masks=torch.tensor([p[0] for p in parts],device=device)
    old=torch.tensor([p[1]+[0]*(4-len(p[1])) for p in parts],device=device)
    prob=torch.tensor([p[2] for p in parts],device=device)
    m=torch.arange(16,device=device)
    valid=(m[:,None]&masks)==masks
    rate=torch.tensor(RATES,device=device)
    d=torch.arange(BINS,device=device)
    return masks,old,prob,valid,rate,d

@dataclass
class Evidence:
    index:torch.Tensor
    allowed:torch.Tensor
    histogram:torch.Tensor
    prior:torch.Tensor
    log_noise:torch.Tensor
    subset_count:torch.Tensor
    paid:torch.Tensor
    public:torch.Tensor

    def scores(self,policy="context"):
        # Each cell is a log weight *per assignment*, never the total cell mass.
        noise=self.log_noise.logsumexp(-1)
        if policy=="recent":
            return noise[:,None,:].expand(-1,GROUPS,-1)
        if policy=="fixed":
            d=torch.arange(BINS,device=noise.device)
            noise=d[None,:]*math.log(.15/.85)
        if policy not in ("context","fixed"):
            raise ValueError(policy)
        return self.prior[:,:,None]+noise[:,None,:]

    def likelihood(self,score):
        active=self.histogram>0
        score=score.masked_fill(~active,-torch.inf)
        relative=score-score.amax((1,2),keepdim=True)
        weights=relative.exp().flatten(1).gather(1,self.index.long())
        return weights.masked_fill(~self.allowed,0)

def histogram(ids,mask):
    b=ids.shape[0]
    counts=torch.zeros((b,GROUPS*BINS),device=ids.device,dtype=torch.int32)
    counts.scatter_add_(1,ids.long(),mask.int())
    return counts.view(b,GROUPS,BINS).float()

def encode(h):
    """Summarize the public transcript. Accept only the current four-plus-three format."""
    if h.ndim!=3 or h.shape[1:]!=(13,20):
        raise ValueError("Expected a batch of 13 public rows with 20 fields")
    device=h.device
    table,count,subsets=tables(device)
    masks,others,prior,valid,rate,d=structural(device)
    source,target=byte(h[:,:,:8]),byte(h[:,:,8:16])
    batch=h.shape[0]
    old=torch.zeros(batch,N,device=device,dtype=torch.uint8)
    for i in range(4):
        ok=(table[source[:,i]]==target[:,i,None].byte()) | (h[:,i,17:18]==0)
        old.bitwise_or_(ok.byte()<<i)
    # Positive and negative guesses for the same current input are mutually exclusive.
    proposed=table[source[:,4]]
    compatible=torch.ones_like(old,dtype=torch.bool)
    for i in range(4,10):
        same=proposed==target[:,i,None].byte()
        flag=h[:,i,18:19]
        compatible&=torch.where(flag>0,same,~same|(flag==0))
    if not compatible.any(1).all():
        raise ValueError("Contradictory explicit accept/reject feedback")
    cost=torch.zeros_like(old)
    for i in range(10,13):
        wrong=(table[source[:,i]]^target[:,i,None].byte())
        cost.add_(count[wrong.long()]*(h[:,i,17:18]>0).byte())
    paid=(h[:,10:,17]>0).sum(1)
    index=old.short()*BINS+cost.short()
    hist=histogram(index,compatible)
    base=torch.zeros((batch,GROUPS),device=device,dtype=torch.int32)
    base.scatter_add_(1,old.long(),torch.ones_like(old,dtype=torch.int32))
    subset_count=base.float()@subsets
    # Integrate all assignments for each noncurrent context under a uniform prior.
    # Each set partition has one independent mapping per context.
    log_support=(subset_count/N).log()
    part=log_support[:,others].sum(-1)+prior.log()
    logs=part[:,None,:].masked_fill(~valid[None],-torch.inf).logsumexp(-1)
    supported=(torch.isfinite(logs) & (hist.sum(-1)>0)).any(1,keepdim=True)
    logs=torch.where(supported,logs,torch.zeros_like(logs))
    # Mixture over the latent bit error rate, shared within one transcript.
    good=(8*paid[:,None]-d[None]).clamp_min(0)
    log_noise=good[:,:,None]*torch.log1p(-rate)+torch.xlogy(d[:,None].float(),rate)
    log_noise=log_noise.masked_fill(d[None,:,None]>8*paid[:,None,None],-1e6)
    return Evidence(index,compatible,hist,logs,log_noise,subset_count,paid,h)

def distribution(weights,x):
    """Aggregate posterior probability over all joint output words for each query.

    Quantize relative weights before addition so the result is invariant to the
    execution order of scatter operations. The largest weight should be one.
    """
    table=tables(weights.device)[0]
    inputs=byte(x)
    b,q=inputs.shape
    scaled=(weights.double()*2**34).round().long()
    rows=[]
    for i in range(q):
        outputs=table[inputs[:,i]].long()
        total=torch.zeros((b,WORDS),device=x.device,dtype=torch.int64)
        total.scatter_add_(1,outputs,scaled)
        rows.append(total)
    mass=torch.stack(rows,dim=1).double()
    return (mass/mass.sum(-1,keepdim=True).clamp_min(1)).float()

def prediction(ev,x,scores=None):
    if scores is None:scores=ev.scores()
    return distribution(ev.likelihood(scores),x)

def choose(probs,used):
    """Maximize the chance that two posterior draws disagree on the true reply."""
    value=1-probs.square().sum(-1)
    if used.all(-1).any():raise ValueError("No unasked questions")
    return value.masked_fill(used,-torch.inf).argmax(-1)

def bit_decision(probs):
    bits=unpack(torch.arange(256,device=probs.device)).float()
    return byte((probs@bits)>.5)

def truth_counts(ev,x,y):
    """Training targets only. Predictors never receive the true output words."""
    table=tables(x.device)[0]
    a,b=byte(x),byte(y)
    return torch.stack([histogram(ev.index,ev.allowed&(table[a[:,i]]==b[:,i,None].byte()))
                        for i in range(a.shape[1])],dim=1)
