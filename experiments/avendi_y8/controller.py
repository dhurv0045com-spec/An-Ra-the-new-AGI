"""Frozen executor × source-of-state experiment with a public four-action controller."""
import random
import torch
from torch import nn
from experiments.avendi_y4.models import ENT_TO_IDX, IDX_TO_ENT
from experiments.avendi_y7.tasks import build_latent_graph
from .diagnostics import restore

ACTIONS=("CONTINUE","ANSWER","QUERY","ABSTAIN")
ARMS=("teacher_linear","rollout_linear","rollout_confidence","rollout_mlp","rollout_sham")


def make(seed,index,split):
    rng=random.Random(str((seed,index,split)))
    w=build_latent_graph(seed,2+index%2 if split=="train" else 4+index%5,split=split,family_index=index,rng=rng)
    path=w["latent"]["trajectory"]
    mode=("terminal","gap","disabled","cycle","conflict")[index%5]
    rows=list(w["rows"])
    gap=max(1,len(path)//2-1)
    if mode!="terminal":
        rows.remove((path[gap],path[gap+1]))
    if mode=="cycle":
        rows.append((path[gap],path[0]))
    if mode=="conflict":
        rows.extend([(path[gap],path[gap+1]),(path[gap],w["rival"])])
    return rows,path,w["terminal_nodes"],mode


def label(rows,terminals,seen,ent,tool):
    links={v for k,v in rows if k==ent}
    if ent in seen or len(links)>1:return 3
    if links:return 0
    if ent in terminals:return 1
    return 2 if tool else 3


def features(state,rows,terminals,seen,tool):
    vals,idx=state.topk(2); ent=IDX_TO_ENT[int(idx[0])]
    keys={k for k,v in rows};conflicts={k for k in keys if len({v for a,v in rows if a==k})>1}
    def mass(names):return sum(float(state[ENT_TO_IDX[x]]) for x in set(names))
    return [mass(keys),mass(terminals),mass(conflicts),mass(seen),float(tool),
            float(vals[0]),float(vals[0]-vals[1]),float(-(state*state.clamp_min(1e-9).log()).sum())],ent


@torch.no_grad()
def panel(model,seed,split,n,device,teacher):
    data=[]
    for idx in range(n):
        rows,path,term,mode=make(seed,idx,split)
        tool=mode=="gap"
        roll=model.forward_rollout([rows],[path[0]],model.memory.blank_state(1,torch.device(device)),
                   [0.],[tool],max_steps=12,halt_mode="never",terminal_nodes=[term])
        seen=set();steps=[]; ent=path[0]
        for state in roll["native_states"]:
            current=state[0]
            if teacher:
                current=torch.zeros_like(current);current[ENT_TO_IDX[ent]]=1
            x,ent=features(current,rows,term,seen,tool)
            y=label(rows,term,seen,ent,tool)
            steps.append(dict(x=x,y=y,entity=ent))
            if y:break
            seen.add(ent)
            if teacher:ent=next(v for k,v in rows if k==ent)
        expected=1 if mode=="terminal" else 2 if mode=="gap" else 3
        data.append(dict(id=idx,mode=mode,steps=steps,expected=expected,answer=path[-1]))
    return data


def run(arm,seed,archive,device,canary,output):
    executor,parent=restore(archive,seed,"crossed",device)
    torch.manual_seed(seed)
    training=panel(executor,seed+55491,"train",10 if canary else 160,device,arm=="teacher_linear")
    evaluation=panel(executor,seed+65491,"dev",10 if canary else 640,device,False)
    def convert(steps):
        x=torch.tensor([r["x"] for r in steps],device=device)
        return x if arm=="rollout_confidence" or arm=="rollout_mlp" else x[:,:5]
    tr=[r for e in training for r in e["steps"]]
    x=convert(tr); y=torch.tensor([r["y"] for r in tr],device=device)
    if arm=="rollout_sham":
        y=y[torch.randperm(len(y),device=device)]
    model=(nn.Sequential(nn.Linear(x.shape[1],24),nn.ReLU(),nn.Linear(24,4)) if arm=="rollout_mlp"
           else nn.Linear(x.shape[1],4)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.012)
    if y.unique().numel()!=4:raise ValueError("training action absent")
    buckets=[torch.where(y==i)[0] for i in range(4)]
    grads=[]
    for _ in range(2 if canary else 512):
        ids=torch.cat([b[torch.randint(len(b),(8,),device=device)] for b in buckets])
        loss=nn.functional.cross_entropy(model(x[ids]),y[ids])
        opt.zero_grad();loss.backward()
        grads.append(float(nn.utils.clip_grad_norm_(model.parameters(),2.)))
        opt.step()
    results=[]
    with torch.no_grad():
        for e in evaluation:
            ps=model(convert(e["steps"])).softmax(-1)
            pred=ps.argmax(-1).tolist()
            first=next((i for i,a in enumerate(pred) if a!=0),None)
            chosen=pred[first] if first is not None else 0
            answer=e["steps"][first]["entity"] if first is not None and chosen==1 else None
            results.append({**e,"probabilities":ps.tolist(),"predicted":chosen,"predicted_answer":answer})
    torch.save(model.state_dict(),output)
    return {"rows":results,"actions":ACTIONS,"parent":parent,"gradient_norms":grads,
            "feature_mean_train":x.mean(0).tolist(),"labels":torch.bincount(y,minlength=4).tolist(),
            "scope":"controller terminal decision; QUERY denotes a request, not paid observation consumption"}
