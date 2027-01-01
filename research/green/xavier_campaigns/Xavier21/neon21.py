"""Identical worlds and observations for the DIA-79 and DIA-80 controls."""
import torch
import numpy as np
from experiments.nova.calibrated_wide import width_prior_predict
from experiments.nova.neural_audit import LinearWalshScout, weighted_sup_only_loss
from experiments.nova.neuro_bma import (compute_walsh_features,build_wide_world,
    WIDE_FAMILIES,extract_system2_support,neuro_bma_predict,load_scout,select_top_k)
from discovery20 import evaluate, train_scout
from train21 import load_checkpoint, atomic
from check20 import save


def linear_fit(mode):
    count = dict(smoke=6,pilot=24,full=360)[mode]
    torch.manual_seed(80001)
    data = []
    for i in range(count):
        seed = 951000000+i
        x,y,*_ = build_wide_world(seed,WIDE_FAMILIES[i%6],16,.15,96,16)
        if i%2:
            y = np.random.default_rng(seed+100000).integers(0,2,len(y))
        target,_ = extract_system2_support(x,y,probe_seed=seed+300000)
        data.append((x,y,target))
    x,y,target = [torch.as_tensor(np.stack(u),device="cuda",dtype=torch.float32) for u in zip(*data)]
    features = torch.cat([compute_walsh_features(a,b) for a,b in zip(x.split(32),y.split(32))])
    model = LinearWalshScout().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.02)
    for _ in range(45):
        for ix in torch.randperm(count,device="cuda").split(24):
            opt.zero_grad()
            loss = weighted_sup_only_loss(model.forward_features(features[ix]),target[ix])
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def compare(scout,linear,width,seed,i):
    row = WIDE_FAMILIES[(i//2)%6]
    x,y,q,t,*_ = build_wide_world(seed,row,width,.15,96,64)
    if i%2:
        rng = np.random.default_rng(seed+987654)
        y,t = rng.integers(0,2,96),rng.integers(0,2,64)
    result = {}
    for n in (64,96):
        u,v = x[:n],y[:n]
        test = np.vstack((x[n:],q))
        lin = linear(torch.tensor(u,device="cuda").float()[None],
                     torch.tensor(v,device="cuda").float()[None])
        cols = select_top_k(lin[0].sigmoid().cpu().numpy(),16)
        for name,selected in (("scout",None),("linear",cols)):
            for prior,fn in (("default",neuro_bma_predict),("width",width_prior_predict)):
                row = fn(scout,u,v,test,device="cuda",cols=selected)
                p = row["p"]
                out = dict(brier=float(np.mean((p[-64:]-t)**2)),
                           correct=int(((p[-64:]>=.5)==t).sum()),
                           accepted=bool(row["w_null"]<=.5),n=64)
                if n==64:
                    out["wins"] = int(((p[:32]>=.5)==y[64:]).sum())
                    out["confirmed"] = out["wins"]>=22
                result[f"{name}/{prior}/{n}"] = out
    return result


def run(root,mode):
    path = root/"janus.pt"
    if not path.exists():
        train_scout(path,mode)
    scout = load_scout(path,"cuda")
    linear = linear_fit(mode)
    atomic(root/"linear.pt",linear.state_dict())
    net = load_checkpoint(root/"x21-20-2003/x21/last.pt")
    rows = []
    for width in (32,64):
        for i in range(dict(smoke=2,pilot=12,full=144)[mode]):
            seed = 975000000+width*10000+i
            r = evaluate(scout,net,seed,width,i)
            r["matched"] = compare(scout,linear,width,seed,i)
            if abs(r["matched"]["scout/default/96"]["brier"]-r["brier"])>1.e-6:
                raise RuntimeError("Unpaired Janus cases")
            rows.append(r)
            if i%12==0:
                print("Janus",width,i,flush=True)
                save(root/"janus_partial.json",rows)
    save(root/"janus.json",dict(rows=rows,scout=sum(p.numel() for p in scout.parameters()),
                                linear=sum(p.numel() for p in linear.parameters())))
