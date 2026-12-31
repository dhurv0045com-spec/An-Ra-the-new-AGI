"""Paired, equal-question evaluation for the inherited Janus interface."""
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from experiments.janus_unified.lessons import episode,teach
from belief18 import byte,unpack,encode,prediction,choose,bit_decision
from xavier17 import load_model

PANELS=("rare","third","alternating","stay","switch","independent")
TRANSFER=PANELS[:3]
RATES=(0,15,30)

@dataclass
class Trial:
    public:torch.Tensor
    pool:torch.Tensor
    replies:torch.Tensor
    query:torch.Tensor
    target:torch.Tensor
    random_order:torch.Tensor

    def subset(self,start,stop):
        return Trial(*(v[start:stop] for v in self.__dict__.values()))

def trial(seed,n,panel,rate,device,kind="bit"):
    """The first three fixed answers reproduce BALAH's bit-flip generator exactly.

    A noise realization is attached to a pool input, independent of purchase order.
    The label array stays with the simulator.
    """
    h,pool,answers,q,y=episode(seed,n,panel)
    rng=torch.Generator().manual_seed(seed+100000)
    extra=torch.Generator().manual_seed(seed+300000)
    if kind=="bit":
        draw=torch.cat([torch.rand((n,m,8),generator=rng) for m in (3,5)],dim=1)
        mask=draw<rate/100.
    elif kind=="stuck":
        mask=(torch.rand((n,1,8),generator=rng)<rate/100.).expand_as(answers)
    elif kind=="burst":
        mask=(torch.rand((n,8,1),generator=rng)<rate/100.).expand_as(answers)
    elif kind=="paired":
        draw=torch.rand((n,8,4),generator=rng)
        mask=(draw<rate/100.).repeat_interleave(2,-1)
    else:
        raise ValueError(kind)
    observed=torch.where(mask,-answers,answers)
    order=torch.rand((n,8),generator=extra).argsort(-1)
    return Trial(*(t.to(device) for t in (h,pool,observed,q,y,order)))

def ask(t,policy="fixed",scorer=None,budget=3):
    """The policy sees only the transcript, candidate input pool and previous picks."""
    if not (0<=budget<=3):raise ValueError(budget)
    h=t.public.clone()
    n=len(h)
    asked=torch.zeros((n,t.pool.size(1)),dtype=torch.bool,device=h.device)
    rows=torch.arange(n,device=h.device)
    picks=[]
    for step in range(budget):
        if policy=="fixed":
            pick=torch.full_like(rows,step)
        elif policy=="random":
            pick=t.random_order[:,step]
        elif policy=="active":
            current=encode(h)
            scores=scorer(current) if scorer is not None else current.scores()
            pick=choose(prediction(current,t.pool,scores),asked)
        elif callable(policy):
            pick=policy(h.clone(),t.pool.clone(),asked.clone())
        else:
            raise ValueError(policy)
        if asked[rows,pick].any():raise ValueError("Question reused")
        asked[rows,pick]=True
        teach(h,step,t.pool[rows,pick],t.replies[rows,pick])
        picks.append(pick)
    return h,torch.stack(picks,1) if picks else rows[:,None][:,:0]

def measures(t,yhat,probs=None):
    actual=byte(t.target)
    correct=(yhat==actual)
    hits=correct.sum(1)
    invalid=(unpack(yhat).sum(-1)!=unpack(byte(t.query)).sum(-1)).sum(1)
    data={"hits":hits,"invalid":invalid,"correct":correct}
    if probs is not None:
        chosen=probs.gather(-1,yhat[...,None]).squeeze(-1)
        truth=probs.gather(-1,actual[...,None]).squeeze(-1)
        data.update(logloss=-truth.clamp_min(1e-12).log().mean(-1),
                    confidence=chosen.mean(-1),brier=(probs.square().sum(-1)-2*truth+1).mean(-1))
    return data

def summarize(blocks):
    all_stats={}
    for name,parts in blocks.items():
        combined={k:torch.cat([p[k] for p in parts]).cpu() for k in parts[0]}
        summary={k:float(v.float().mean()) for k,v in combined.items() if k not in ("hits","correct","invalid")}
        summary.update(correct=int(combined["hits"].sum()),invalid=int(combined["invalid"].sum()),
                       n=combined["correct"].numel(),hits=combined["hits"].tolist(),word_mask=byte(combined["correct"]).tolist())
        all_stats[name]=summary
    return all_stats

@torch.inference_mode()
def assess(t,models=None,learners=None,batch=32,active=True,ablate=True):
    """Fingerprints are saved separately by the campaign. No learner receives targets."""
    models=models or {}
    learners=learners or {}
    collected=defaultdict(list)
    actions=defaultdict(list)
    for start in range(0,len(t.public),batch):
        sub=t.subset(start,start+batch)
        for policy in (["fixed","random","active"] if active else ["fixed"]):
            h,picks=ask(sub,policy)
            actions[policy].extend(picks.cpu().tolist())
            def add(name,decisions,probs=None):
                collected[name+"/"+policy].append(measures(sub,decisions,probs))
            for name,net in models.items():
                decision=byte(net(h,sub.query)[0]>.5)
                add(name,decision)
            ev=encode(h)
            probs=prediction(ev,sub.query)
            add("context",probs.argmax(-1),probs)
            if ablate and policy=="fixed":
                add("marginal",bit_decision(probs))
                for label in ("recent","fixed"):
                    other=prediction(ev,sub.query,ev.scores(label))
                    add("recent" if label=="recent" else "constant_rate",other.argmax(-1),other)
                null=byte(sub.query)
                add("identity",null)
            for label,learn in learners.items():
                post=prediction(ev,sub.query,learn(ev))
                add(label,post.argmax(-1),post)
    return dict(results=summarize(collected),actions=dict(actions))

def pooled(data,method,rate,panels=TRANSFER):
    rows=[r["results"][method] for r in data if r["panel"] in panels and r["rate"]==rate]
    return sum(r["correct"] for r in rows)/sum(r["n"] for r in rows)

def print_summary(rows):
    print("Method                           transfer 0/15/30      stay15  switch15 independent15")
    for name in rows[0]["results"]:
        vals=[pooled(rows,name,r) for r in RATES]
        vals.extend(pooled(rows,name,15,[p]) for p in PANELS[3:])
        print(f"{name:30s}"," ".join(f"{100*v:7.2f}" for v in vals),flush=True)

def run_suite(models,learners,device,seed=610100000,n=128,active=True,ablate=True):
    rows=[]
    start=time.monotonic()
    for j,panel in enumerate(PANELS):
        for rate in RATES:
            t=trial(seed+j,n,panel,rate,device)
            stats=assess(t,models,learners,active=active,ablate=ablate)
            rows.append(dict(seed=seed+j,panel=panel,rate=rate,**stats))
        print(panel,round(time.monotonic()-start,2),"s",flush=True)
    print_summary(rows)
    return rows

if __name__=="__main__":
    import sys,json
    torch.set_num_threads(1)
    model=load_model(sys.argv[1])
    output=Path(sys.argv[2])
    rows=run_suite({"pilot":model},{},"cuda")
    output.write_text(json.dumps(rows,allow_nan=False),encoding="utf8")
