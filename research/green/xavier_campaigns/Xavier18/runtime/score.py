"""Paired tests with fixed questions budgets, teacher drift and auditable selections."""
import math
from functools import lru_cache
import numpy as np
import torch
import worlds
from xavier17 import fetch,logits
from experiments.meridian.extension import robustness

def tensors(data,dev):
    return tuple({k:torch.as_tensor(v,device=dev) for k,v in block.items()} for block in data[:2])

def stream(n,seed):
    rng=np.random.default_rng(seed)
    memory=np.zeros((2,2))
    trust=[];errors=[]
    for i in range(n):
        source=i%2
        bad,total=memory[source]
        # Only audits of *past* answers from this teacher inform the prior.
        p=min(.45,(bad+1)/(total+10))
        trust.append(math.log((1-p)/p))
        rate=(.02,.29)[source^int(i>=n//2)]
        flags=rng.random(3)<rate
        errors.append(flags)
        memory[source]=.8*memory[source]+[int(flags.sum()),3]
    return trust,np.stack(errors)

@lru_cache(None)
def interpreted(expr,dom):
    return tuple(worlds.scalar(expr,i,dom) for i in range(256))

@torch.no_grad()
def test(model,domain,per,cohort,examples=1):
    dev=next(model.parameters()).device
    seed=534001+cohort*11+(domain=="logic")
    data=worlds.make(domain,seed,False,per,cohort,examples)
    public,private=tensors(data,dev)
    meta=data[2];n=len(meta["ids"])
    trust,errors=stream(n,seed+350)
    idx=torch.arange(n,device=dev)
    gen=torch.Generator(device=dev).manual_seed(seed)
    def get(weights,policy="active"):
        return fetch(public,private,idx,gen,torch.tensor(weights,device=dev,dtype=torch.float32),
                     torch.tensor(errors,device=dev),policy)
    def evaluate(x,cost):
        scores=torch.cat([logits(model,z,c,8) for z,c in zip(x.split(32),cost.split(32))])
        if not torch.isfinite(scores).all():raise ArithmeticError("Invalid scores")
        return scores
    x,cost,top,q=get(trust)
    assert (q.sort(1).values.diff(dim=1)>0).all()
    score=evaluate(x,cost)
    blind=x.clone();blind[:,:,18:31]=0
    random_x,rc,rt,rq=get(trust,"random")
    cold_x,cc,ct,cq=get([math.log(9)]*n)
    assert (rq.sort(1).values.diff(dim=1)>0).all() and (cq.sort(1).values.diff(dim=1)>0).all()
    def pick(t,s):
        return t[idx,s.argmax(1)].cpu().numpy()
    choice=dict(committee=pick(top,-cost),neural=pick(top,score),no_syntax=pick(top,evaluate(blind,cost)),
        random=pick(rt,evaluate(random_x,rc)),no_history=pick(ct,evaluate(cold_x,cc)),
        bounded=pick(top,(score+cost).clamp(-1,1)-cost))
    names,fams,table,_=worlds.library(domain)
    post=score.softmax(1).amax(1).cpu().tolist()
    q,rq,cq,top=[v.cpu().numpy() for v in (q,rq,cq,top)]
    rows=[]
    for j,key in enumerate(meta["ids"]):
        target=names[key]
        ids=meta["candidates"][j]
        chosen={k:names[ids[a[j]]] for k,a in choice.items()}
        success={k:v==target for k,v in chosen.items()}
        for k,expr in chosen.items():
            if (interpreted(expr,domain)==interpreted(target,domain))!=success[k]:
                raise RuntimeError("Judge mismatch")
        def queries(arr):
            return meta["orders"][j,32+arr[j]].tolist()
        rows.append(dict(case=f"{domain}/{cohort}/{key}",domain=domain,cohort=cohort,family=str(fams[key]),
            target=target,chosen=chosen,hit=success,narrow=meta["restricted"][j],top32=int(key in ids),
            top8=int(key in ids[top[j]]),trust=trust[j],errors=errors[j].tolist(),source=j%2,
            questions=queries(q),random_questions=queries(rq),fixed_prior_questions=queries(cq),
            confidence=post[j],accepted=post[j]>=.8 and chosen["committee"]==chosen["neural"]))
    return rows

def counts(rows):
    return dict(n=len(rows),**{k:sum(r["hit"][k] for r in rows) for k in rows[0]["hit"]},
        **{k:sum(r[k] for r in rows) for k in ("top32","top8","narrow","accepted")},
        verified=sum(r["accepted"] and r["hit"]["neural"] for r in rows),
        wins=sum(r["hit"]["neural"] and not r["hit"]["committee"] for r in rows),
        losses=sum(not r["hit"]["neural"] and r["hit"]["committee"] for r in rows))

def report(model,per):
    model.eval()
    rows=[r for c in range(2) for d in ["logic","text"] for r in test(model,d,per,c)]
    assert len(set(r["case"] for r in rows))==len(rows)
    easy=counts([r for c in range(2) for r in test(model,"text",per,c,4)])
    native=robustness(model,31817,16 if per<=4 else 128)
    native_exact={rate:sum(panel[rate]["correct"] for panel in native.values())/
        sum(panel[rate]["n"] for panel in native.values()) for rate in ("0","15","30")}
    groups={f:counts([r for r in rows if f in (r["domain"],r["family"])])
        for f in sorted({r["family"] for r in rows}|{"logic","text"})}
    print("Native",native_exact,"Logic",groups["logic"]["neural"],"Text",groups["text"]["neural"],flush=True)
    return dict(text_four_examples=easy,groups=groups,native=native,native_exact=native_exact,rows=rows)
