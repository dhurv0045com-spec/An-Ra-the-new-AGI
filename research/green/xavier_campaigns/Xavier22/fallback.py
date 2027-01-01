"""Optional no-evidence readout. Never changes the main network or the tool head."""
import torch
from torch.nn import functional as F
from pathlib import Path
from model21 import DOMAINS,examples,metrics,world
from train22 import load_checkpoint,stamp,atomic
from check20 import read,save


@torch.no_grad()
def features(net,x):
    # Capture the state after final normalization, before the existing answer projection.
    states = []
    h = net.out[-1].register_forward_pre_hook(lambda m,args: states.append(args[0]))
    try:
        z = net(x)
    finally:
        h.remove()
    if len(states)!=1:
        raise RuntimeError("Missing final representation")
    return z,torch.cat((states[0],z),1)


def fit(x,y,cat):
    x,y = x.double().cpu(),y.double().cpu()
    mu = x.mean(0)
    scale = x.std(0).clamp_min(.03)
    h = (x-mu)/scale
    target = y-2 if cat else 2*y.clamp(0,1)-1
    bias = target.mean(0)
    gram = h.T@h
    gram.diagonal().add_(.04*len(h))
    w = torch.linalg.solve(gram,h.T@(target-bias))/scale[:,None]
    return w.float(),(bias-mu@w).float()


def apply(z,h,weights):
    w,b = weights
    # This readout has no trained confidence channel. Explicitly abstain on confidence.
    return torch.cat((h@w.to(h)+b.to(h),z.new_full((len(z),1),-20)),1)


@torch.no_grad()
def predict_plain(net,x,task,heads):
    z,h = features(net,x)
    return z if task not in heads else apply(z,h,heads[task])


def load_fallback(path,patch):
    net = load_checkpoint(path)
    state = torch.load(patch,map_location="cpu",weights_only=True)
    if stamp(net)!=state["parent"]:
        raise ValueError("Wrong fallback parent")
    net.structured = False
    net.plain = True
    return net,state["heads"]


@torch.no_grad()
def run_one(root,size,seed,mode):
    dest = root/f"x22-{size}-{seed}/x22"
    info = read(dest/"complete.json")
    model = load_checkpoint(dest/"last.pt")
    model.structured = False
    model.plain = True
    parent = stamp(model)
    heads,report = {},{}
    n = 32 if mode=="smoke" else 512
    for i,task in enumerate(DOMAINS):
        records = []
        for phase in (0,1):
            count = info["counts"].get(f"{phase}/{task}",0)
            for visit in range(min(count,2 if mode=="smoke" else 48)):
                x,y = examples(task,visit,seed,bool(phase),"x22")
                _,h = features(model,x)
                records.append((h,y))
        data,labels = [torch.cat(a) for a in zip(*records)]
        weights = fit(data,labels,bool(labels[0,0]>=2))
        def assess(key):
            x,y = world(task,key+i,n,"cuda",depth=2 if task in ("language","graph","tools") else 1)
            z,h = features(model,x)
            old = metrics(z,y)[1]
            new = metrics(apply(z,h,weights),y)[1]
            return dict(base=int(old.sum()),candidate=int(new.sum()),n=n,
                        lost=int((old&~new).sum()),gained=int((~old&new).sum()))
        validation = [assess(a) for a in (914000000,914100000,914200000)]
        adopted = all(r["candidate"]>r["base"] for r in validation)
        if adopted:
            heads[task] = weights
        test = assess(998210000)
        report[task] = dict(adopted=adopted,validation=validation,training=len(data),test=test,
                            selected=test["candidate"] if adopted else test["base"])
    if stamp(model)!=parent:
        raise RuntimeError("Frozen backbone changed")
    patch = dest/"fallback.pt"
    atomic(patch,dict(parent=parent,heads=heads))
    del model
    net,restored = load_fallback(dest/"last.pt",patch)
    for i,task in enumerate(DOMAINS):
        x,y = world(task,998210000+i,n,"cuda",depth=2 if task in ("language","graph","tools") else 1)
        z = predict_plain(net,x,task,restored)
        if int(metrics(z,y)[1].sum())!=report[task]["selected"]:
            raise RuntimeError("Fallback changed after reload")
    save(dest/"fallback.json",dict(parent=parent,tasks=report,n=n,
         parameters=sum(w.numel()+b.numel() for w,b in heads.values())))
    print("Fallback",size,seed,"accepted",list(heads),flush=True)
