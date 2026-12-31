"""Janus Nova expert, independent confirmation and grounded conditional execution."""
from pathlib import Path
import math
import numpy as np
import torch
from experiments.nova.neuro_bma import (NovaScoutV2, build_wide_world, WIDE_FAMILIES,
    compute_walsh_features, extract_system2_support, weighted_support_loss,
    neuro_bma_predict, save_scout, load_scout, WideSkillBank)
from check20 import save
from tasks19 import world
from eval19 import infer


def train_scout(path, mode):
    # Distill causal bit perturbations without wire identities. Balance noise with structure.
    torch.manual_seed(202701)
    data=[]
    count=dict(smoke=6,pilot=24,full=360)[mode]
    for i in range(count):
        seed=951000000+i
        x,y,*_=build_wide_world(seed,WIDE_FAMILIES[i%6],16,.15,96,16)
        if i%2==1:
            y=np.random.default_rng(seed+100000).integers(0,2,len(y))
        target,null=extract_system2_support(x,y,probe_seed=seed+300000)
        data.append((x,y,target,null))
        if i%48==0: print("Janus support corpus",i,count,flush=True)
    x,y,target,null=[torch.as_tensor(np.stack(a),device="cuda",dtype=torch.float32) for a in zip(*data)]
    features=torch.cat([compute_walsh_features(a,b) for a,b in zip(x.split(32),y.split(32))])
    scout=NovaScoutV2().cuda()
    optimizer=torch.optim.AdamW(scout.parameters(),lr=.001)
    epochs=dict(smoke=2,pilot=12,full=35)[mode]
    for _ in range(epochs):
        for batch in torch.randperm(count,device="cuda").split(24):
            optimizer.zero_grad(set_to_none=True)
            loss=weighted_support_loss(*scout.forward_features(features[batch]),target[batch],null[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scout.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
    tmp=path.with_suffix(".tmp")
    save_scout(scout,tmp,dict(worlds=count,epochs=epochs))
    tmp.replace(path)


def confirm(scout,x,y,q):
    # Fit with 64, then score the *frozen* prediction on 32 untouched noisy replies.
    # Never choose a candidate or change the threshold after reading these replies.
    result=neuro_bma_predict(scout,x[:64],y[:64],np.vstack([x[64:],q]),device="cuda")
    p=result["p"]
    wins=int(((p[:32]>=.5)==y[64:]).sum())
    return p[32:], wins, result["cols"]


@torch.no_grad()
def evaluate(scout, net, seed, width, i):
    kind=WIDE_FAMILIES[(i//2)%6]
    x,y,q,t,oracle,_=build_wide_world(seed,kind,width,.15,96,64)
    if i%2:
        rng=np.random.default_rng(seed+987654)
        y=rng.integers(0,2,96)
        t=rng.integers(0,2,64)
        kind="null"
    full=neuro_bma_predict(scout,x,y,q,device="cuda")
    p,wins,cols=confirm(scout,x,y,q)
    accept=wins>=22
    extra_wins=None
    if not accept:
        # Ask the environment for a fresh validation set. No selection on those labels.
        rng=np.random.default_rng(seed+53140000)
        seen={tuple(r) for r in np.vstack((x,q))}
        extra=[]
        while len(extra)<64:
            row=tuple(rng.integers(0,2,width))
            if row not in seen:
                extra.append(row)
                seen.add(row)
        extra=np.array(extra)
        replies=rng.integers(0,2,64) if kind=="null" else (
            np.array([oracle(u) for u in extra])^(rng.random(64)<.15))
        frozen=neuro_bma_predict(scout,x,y,extra,device="cuda")
        extra_wins=int(((frozen["p"]>=.5)==replies).sum())
    second=accept or extra_wins>=40
    # A passed certificate permits a refit with all 96. Otherwise return uncertainty.
    verified=full["p"] if accept else np.full(64,.5)
    # Frozen expert also has an end-to-end test. Each decision selects increase
    # versus decrease; the trained X20 backbone executes the selected command.
    a,_=world("language",seed+1000000,64,"cuda")
    start=a[:,0,:16].argmax(1)
    a[:,1,16:20]=0
    choose=torch.tensor(full["p"]>=.5,device="cuda")
    a[:,1,16]=choose.float()
    a[:,1,17]=(~choose).float()
    target=(start+2*torch.as_tensor(t,device="cuda")-1)%16
    pred=infer(net,a)[:,:16].argmax(1)
    info=dict(seed=seed,width=width,kind=kind,confirm_count=wins,accept=accept,
              second=second,extra_wins=extra_wins,labels=96 if accept else 160,
              second_brier=float(np.mean((full["p"]-t)**2)) if second else .25,
              original_accept=bool(full["w_null"]<=.5),columns=list(map(int,cols)),
              accuracy=float(((full["p"]>=.5)==t).mean()),
              frozen_accuracy=float(((p>=.5)==t).mean()),
              brier=float(np.mean((full["p"]-t)**2)),
              verified_brier=float(np.mean((verified-t)**2)),
              command_if_executed=float((pred==target).float().mean()))
    if kind!="null" and width==64:
        bank=WideSkillBank(max_slots=4)
        bank.archive(x[:64],y[:64],cols,label="A",max_rows=64)
        for returning in (False,True):
            if returning:
                u,v,r,z=x[64:],y[64:],q,t
            else:
                u,v,r,z,*_=build_wide_world(seed+2000000,kind,64,.15,32,64)
            fresh=neuro_bma_predict(scout,u,v,r,device="cuda")
            got=bank.query_recall(u,v,r,scout=scout,device="cuda")
            info["returning" if returning else "novel"]=dict(
                recalled=bool(got["recalled"]),fresh=float(((fresh["p"]>=.5)==z).mean()),
                bank=float(((got["pred"]["p"]>=.5)==z).mean()))
    return info


def run_discovery(root,mode):
    from train20 import load_checkpoint
    path=root/"janus.pt"
    if not path.exists():train_scout(path,mode)
    scout=load_scout(path,"cuda")
    net=load_checkpoint(root/"x20-20-2003"/"uniform.pt")
    rows=[]
    for width in (32,64):
        for i in range(dict(smoke=2,pilot=12,full=144)[mode]):
            rows.append(evaluate(scout,net,953000000+width*10000+i,width,i))
            if i%12==0:
                print("Janus verification",width,i,flush=True)
                save(root/"janus_partial.json",rows)
    summary={}
    for width in (32,64):
        for null in (True,False):
            sub=[r for r in rows if r["width"]==width and (r["kind"]=="null")==null]
            summary[f"{width}/{'null' if null else 'structured'}"]={
                k:float(np.mean([r[k] for r in sub])) for k in
                ("original_accept","accept","second","second_brier","labels","accuracy","frozen_accuracy","brier","verified_brier","command_if_executed")}
    save(root/"janus.json",dict(rows=rows,summary=summary,
         null_false_accept_bound=sum(math.comb(32,k) for k in range(22,33))/2**32,
         second_chance_union_bound=sum(math.comb(32,k) for k in range(22,33))/2**32+
            sum(math.comb(64,k) for k in range(40,65))/2**64,
         scout_parameters=sum(p.numel() for p in scout.parameters())))
