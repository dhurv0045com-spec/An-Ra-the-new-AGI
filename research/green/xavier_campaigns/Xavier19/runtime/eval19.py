"""Shared questions, hidden outcomes, held-out programs and budget-matched controls."""
import torch
from tasks19 import *
from model19 import metrics
from belief18 import encode,prediction,byte
from check19 import save

@torch.inference_mode()
def infer(net,x,disable=False):
    return torch.cat([net.predict(a,disable) for a in x.split(64)])

def scores(logits,y):
    if not torch.isfinite(logits).all():raise ArithmeticError("Nonfinite evaluation")
    loss,hit,p=metrics(logits,y)
    keep=p>=.8
    return dict(n=len(hit),correct=int(hit.sum()),exact=hit.float().mean().item(),
        accepted=int(keep.sum()),accepted_correct=int((keep&hit).sum()),
        brier=float(((p-hit.float())**2).mean()),hits=hit.byte().cpu().tolist())

@torch.inference_mode()
def skills(net,n):
    net.eval()
    out={}
    for i,k in enumerate(DOMAINS):
        a,y=batch(k,770000000+i,n,"cuda")
        out[k]=scores(infer(net,a),y)
        out[k+"_no_relation"]=scores(infer(net,a,True),y)
    for i,k in enumerate(["logic","shift","binding","causal","language","tools","strings","trust"]):
        a,y=world(k,773001234+i,n,"cuda",True,depth=3,width=16)
        out[k+"_stress"]=scores(infer(net,a),y)
        if k=="trust":
            prior=a.clone()
            prior[:,12:16]=0
            out["trust_stale"]=scores(infer(net,prior),y)
        if k=="causal":
            a2,y2=world("causal",773001234+i,n,"cuda")
            assert torch.equal(y2,y)
            out["causal_intervene"]=scores(infer(net,a2),y)
            # Flip both intervention answers and the held-out consequence.
            u=infer(net,a2)[:,0]>0
            a2[:,10:12,16]*=-1
            v=infer(net,a2)[:,0]>0
            out["causal_paired"]=dict(n=n,correct=int(((u==y[:,0].bool())&(v!=u)).sum()))
        if k=="tools":
            remain=a.clone()
            solved=torch.zeros(n,dtype=torch.bool,device="cuda")
            rows=torch.arange(n,device="cuda")
            for step in range(3):
                solved|=(remain[:,-1,:8]==remain[:,-1,16:24]).all(1)
                remain[:,-1,44]=(3-step)/4
                idx=infer(net,remain)[:,:16].argmax(1)
                change=remain[rows,idx.clamp_max(3),:8]*remain[rows,idx.clamp_max(3),16:24]
                remain[:,-1,:8]*=torch.where((idx<4)[:,None],change,1.)
            solved|=(remain[:,-1,:8]==remain[:,-1,16:24]).all(1)
            out["tools_reach"]=dict(n=n,correct=int(solved.sum()),exact=solved.float().mean().item())
    for d in (1,3,8,12):
        x,y=world("graph",779301121,n,"cuda",depth=d)
        out[f"direct_{d}"]=scores(infer(net,x),y)
        x[:,-1,44]=1/12
        for step in range(d):
            z=infer(net,x)
            x[:,-1,:16]=F.one_hot(z[:,:16].argmax(1),16).float()
        out[f"loop_{d}"]=scores(z,y)
    return out

def choose(net,h,pool,asked):
    n=len(h)
    public=native(h.repeat_interleave(8,0),pool.flatten(0,1))
    logits=infer(net,public)[:,:8]
    p=logits.sigmoid()
    gain=(p*(1-p)).sum(-1).view(n,8)
    return gain.masked_fill(asked,-torch.inf).argmax(1)

@torch.inference_mode()
def native_suite(net,n,solver=False):
    if net is not None:net.eval()
    out={}
    for i,panel in enumerate(("rare","third","alternating","stay","switch","independent")):
        seed=820000000+31817*100+i
        h,pool,truth,q,y=(t.cuda() for t in episode(seed,n,panel))
        gen=torch.Generator().manual_seed(seed+100000)
        noise=torch.cat([torch.rand(n,m,8,generator=gen) for m in [3,5]],1).cuda()
        order=torch.rand(n,8,generator=gen).argsort(1).cuda()
        rows=torch.arange(n,device="cuda")
        for rate in (0,15,30):
            for policy in (["fixed"] if solver else ["fixed","random","active"]):
                x=h.clone()
                picks=[]
                used=torch.zeros(n,8,dtype=torch.bool,device="cuda")
                for turn in range(3):
                    idx=rows*0+turn if policy=="fixed" else order[:,turn] if policy=="random" else choose(net,x,pool,used)
                    if used[rows,idx].any():raise ValueError("Question repeated")
                    used[rows,idx]=True
                    picks.append(idx)
                    reply=torch.where(noise[rows,idx]<rate/100,-truth[rows,idx],truth[rows,idx])
                    teach(x,turn,pool[rows,idx],reply)
                if solver:
                    p=torch.cat([prediction(encode(a),b) for a,b in zip(x.split(24),q.split(24))])
                    correct=p.argmax(-1)==byte(y)
                    conf=p.amax(-1)
                else:
                    z=infer(net,native(x.repeat_interleave(8,0),q.flatten(0,1)))
                    if not torch.isfinite(z).all():raise ArithmeticError("Invalid logits")
                    correct=((z[:,:8]>0)==y.flatten(0,1).bool()).all(1).view(n,8)
                    conf=z[:,16].sigmoid().view(n,8)
                out[f"{panel}/{rate}/{policy}"]=dict(n=n*8,correct=int(correct.sum()),
                     history=correct.sum(1).tolist(),words=byte(correct).tolist(),
                     confidence=float(conf.mean()),brier=float((conf-correct.float()).square().mean()),
                     purchases=torch.stack(picks,1).tolist())
    return out
