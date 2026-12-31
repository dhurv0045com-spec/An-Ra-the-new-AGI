"""Run the study invariants locally without training or any external services."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent/"runtime"))
import worlds,score
from xavier17 import fetch
torch.set_num_threads(1)
stats={}
assert len(set(map(worlds.text,range(256))))==256
for domain in ("logic","text"):
    names,labels,table,desc=worlds.library(domain)
    assert len({row.tobytes() for row in table})==len(names)
    symbols={}
    for expr,row in zip(names,table):
        values=tuple(worlds.scalar(expr,i,domain) for i in range(256))
        if domain=="logic":
            assert np.array_equal(values,row)
        else:
            for i,v in zip(row,values):
                assert symbols.setdefault(i,v)==v
    assert len(set(symbols.values()))==len(symbols)
    train,groups=worlds.split(domain)
    assert set(train).isdisjoint(sum(groups.values(),[]))
    assert len(train)+len(sum(groups.values(),[]))==len(names)
    if domain=="text":
        assert not any(set(names[i])&set("fx") for i in train)
    else:
        assert all(labels[i]!="deep" for i in train)
    train_data=worlds.make(domain,71,True,8)
    assert set(train_data[2]["candidates"].ravel())<=set(train)
    keys=set()
    for cohort in (0,1):
        data=worlds.make(domain,13+cohort,False,32,cohort)
        public,private=score.tensors(data,"cpu")
        current=set(data[2]["ids"])
        assert not current&keys
        keys.update(current)
        n=len(current)
        prior,noise=score.stream(n,911)
        def run(secret):
            return fetch(public,secret,torch.arange(n),torch.Generator().manual_seed(0),
                         torch.tensor(prior),torch.tensor(noise))
        a=run(private)
        # Change the target labels and every unpurchased answer. Public selections must remain identical.
        poison=private["answer"].clone()+99999
        poison.scatter_(1,a[-1],private["answer"].gather(1,a[-1]))
        b=run(dict(answer=poison,hits=~private["hits"]))
        assert all(torch.equal(x,y) for x,y in zip(a,b))
        assert torch.all(a[-1].sort(1).values.diff(dim=1)>0)
    stats[domain]=dict(programs=len(names),scalar_checks=256*len(names),train_targets=len(train),
        heldout_targets=len(keys),unasked_answer_invariance=True)
print(json.dumps(stats,indent=2))
