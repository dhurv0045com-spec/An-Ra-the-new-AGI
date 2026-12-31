"""Offline candidate libraries and an independent judge. Family names and targets never enter learned inputs."""
import itertools,random,hashlib
from collections import Counter
import numpy as np
import torch
from functools import lru_cache

OPS="&|^"
STR="ulrtdhspfx" # last two are withheld operators
def text(x):
    parts=(" a","SuN","7","_","b ","MiX.","#A","z ")
    return "".join(s for i,s in enumerate(parts) if (x>>i)&1)
def change(s,c):
    if c=="u":return s.upper()
    if c=="l":return s.lower()
    if c=="r":return s[::-1]
    if c=="t":return s.strip()
    if c=="d":return s.translate(str.maketrans("","","0123456789"))
    return s.replace(*{"h":(" ","-"),"s":("_"," "),"p":(".","_"),"f":("#",""),"x":(".","-")}[c])

def scalar(expr,x,domain):
    if domain=="text":
        a=text(x)
        for c in expr:a=change(a,c)
        return a
    items=[]
    for c in expr:
        if c.isdigit():items.append(x>>int(c)&1)
        elif c=="?":
            z,b,a=items.pop(),items.pop(),items.pop()
            items.append(b if a else z)
        else:
            b,a=items.pop(),items.pop()
            items.append({"&":a&b,"|":a|b,"^":a^b}[c])
    assert len(items)==1
    return items[0]

def descriptor(p,domain):
    chars=STR if domain=="text" else OPS+"?"
    size=len(p) if domain=="text" else sum(c.isdigit() for c in p)
    # No function ID, generator family, solution position or source ID.
    return [float(size==i) for i in (2,3,4,5)]+[p.count(c)/5 for c in chars[:4]]+[
        float(p[-1]==c) for c in chars[:3]]+[size/6,len(set(p))/10,float(domain=="text")]

def propose(r,fam):
    a,b,c,d,e=r.sample("01234567",5)
    op=lambda:r.choice(OPS)
    if fam=="chain":return a+b+op()+c+op()+d+op()+e+op()
    if fam=="branch":return a+b+op()+c+d+op()+op()
    if fam=="reuse":return a+b+op()+a+c+op()+op()
    if fam=="deep":return a+b+op()+c+d+op()+op()+a+op()
    return a+b+c+op()+d+e+op()+"?"

@lru_cache(maxsize=2)
def library(domain):
    names=[];labels=[];seen=set();data=[]
    if domain=="logic":
        rng=random.Random(271828)
        columns=[(np.arange(256,dtype=np.uint16)>>i&1).astype(np.uint8) for i in range(8)]
        for fam,n in [("chain",1900),("branch",1100),("switch",1000),("reuse",500),("deep",1100)]:
            added=0
            for _ in range(n*120):
                p=propose(rng,fam)
                if fam=="reuse" and p.count(p[0])!=2:raise ValueError(p)
                stack=[]
                for c in p:
                    if c.isdigit():stack.append(columns[int(c)])
                    elif c=="?":
                        off,on,k=stack.pop(),stack.pop(),stack.pop()
                        stack.append(np.where(k,on,off))
                    else:
                        b,a=stack.pop(),stack.pop()
                        stack.append({"&":np.bitwise_and,"|":np.bitwise_or,"^":np.bitwise_xor}[c](a,b))
                y=stack.pop()
                key=y.tobytes()
                if key in seen or y.min()==y.max():continue
                # Reuse challenges require at least three influential inputs.
                if fam in ("reuse","deep") and sum(np.any(y!=y[np.arange(256)^(1<<k)]) for k in range(8))<(3 if fam=="reuse" else 4):continue
                seen.add(key);data.append(y);names.append(p);labels.append(fam);added+=1
                if added==n:break
            if added<n:raise RuntimeError((fam,added,n))
    else:
        # Enumerate distinct compositions by breadth. Equal observable tables collapse.
        original=tuple(map(text,range(256)))
        vocab={}
        def code(row):return np.array([vocab.setdefault(val,len(vocab)) for val in row],dtype=np.int32)
        frontier=[("",original)]
        seen.add(code(original).tobytes())
        # Training library built first, then allow the withheld operators.
        for alphabet,fam in [(STR[:-2],"known"),(STR,"novel")]:
            frontier=[("",original)]
            for depth in range(1,5):
                nxt=[]
                for p,row in frontier:
                    for c in alphabet:
                        if p and p[-1]==c:continue
                        val=tuple(change(v,c) for v in row)
                        y=code(val)
                        key=y.tobytes()
                        if key in seen:continue
                        seen.add(key);names.append(p+c);labels.append(fam);data.append(y);nxt.append((p+c,val))
                frontier=nxt
                if fam=="known":continue
                # Extend clean prefixes as well as prefixes already using novel tools.
                if depth<4:
                    for p,f in zip(names,labels):
                        if f=="known" and len(p)==depth:
                            frontier.append((p,tuple(scalar(p,i,"text") for i in range(256))))
    table=np.stack(data)
    assert len(set(names))==len(names)
    return names,np.array(labels),table,np.asarray([descriptor(p,domain) for p in names],np.float32)

def split(domain):
    names,labels,_,_=library(domain)
    r=random.Random(38101)
    train=[];test={}
    for f in sorted(set(labels.tolist())):
        ids=np.flatnonzero(labels==f).tolist();r.shuffle(ids)
        n=0 if f in ("deep","novel") else int(.65*len(ids))
        train+=ids[:n];test[f]=ids[n:]
    return train,test

def make(domain,seed,training=False,per=32,cohort=0,examples=1):
    names,labels,t,d=library(domain)
    train,groups=split(domain)
    # The generator is public. No injection of the correct candidate.
    regular=np.flatnonzero(~np.isin(labels,["novel","deep","reuse"]))
    pool=np.asarray(train) if training else np.arange(len(t))
    rng=np.random.default_rng(seed)
    if training:
        if per<=8:ids=rng.choice(train,min(len(train),96),replace=False).tolist()
        else:ids=rng.permutation(train).tolist()
    else:
        ids=[]
        for group,v in groups.items():
            if len(v)<(cohort+1)*per:raise ValueError((group,len(v),per))
            ids+=v[cohort*per:(cohort+1)*per]
        rng.shuffle(ids)
    candidate=[];orders=[];evidence=[];hits=[];restricted=[]
    nobs=24 if domain=="logic" else examples
    for target in ids:
        order=rng.permutation(256)
        public=order[:nobs]
        observed=t[target,public].copy()
        if domain=="logic":
            flips=rng.random(nobs)<.055
            observed[flips]^=1
        cost=(t[:,public]!=observed).sum(1)
        tie=rng.random(len(t))
        def shortlist(choices):
            scores=cost[choices]+tie[choices]*.95
            ix=np.argpartition(scores,31)[:32]
            return choices[ix[np.argsort(scores[ix])]]
        chosen=shortlist(pool)
        restricted.append(int(target in shortlist(regular)))
        candidate.append(chosen);orders.append(order);evidence.append(observed);hits.append(chosen==target)
    ids=np.asarray(ids)
    candidate=np.stack(candidate)
    orders=np.stack(orders)
    obs=np.stack(evidence)
    matches=np.stack(hits)
    # Public transcript, predictions on the purchasable pool, and a private simulator kept separate.
    mismatches=t[candidate[:,:,None],orders[:,None,:nobs]]!=obs[:,None,:]
    pad=np.zeros((len(ids),32,32),bool);pad[:,:,:nobs]=mismatches
    queries=orders[:,32:96]
    public=dict(miss=pad,pred=t[candidate[:,:,None],queries[:,None,:]].astype(np.int32),desc=d[candidate])
    private=dict(answer=t[ids[:,None],queries].astype(np.int32),hits=matches)
    meta=dict(ids=ids,candidates=candidate,orders=orders,restricted=restricted,domain=domain)
    assert not training or not set(ids)&set(sum(groups.values(),[]))
    return public,private,meta

if __name__=="__main__":
    for dom in ("logic","text"):
        a,b,c,d=library(dom)
        print(dom,Counter(b.tolist()),len(split(dom)[0]),c.shape)
        _,p,_=make(dom,311,False,8)
        print(p["hits"].any(1).mean())
