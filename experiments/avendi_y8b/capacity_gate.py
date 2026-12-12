"""Locked family-level added-capacity test on the typed relation surface."""
from collections import defaultdict
from pathlib import Path
import tempfile
import shutil
import numpy as np
import torch
from anra_v5.palantiri import bootstrap_paired_families
from experiments.avendi_y8.campaign import write
from .surface import TypedExecutor,family,tensor_batch


def choose_tier(rows,ev):
    pools=defaultdict(list)
    for k,r in rows.items():
        if r['worker']=='surface' and 'route' not in r and r['width']==96:
            for f in ev.json(k,'surface.json'):
                tier=(f['entities'],f['relations'],f['depth'])
                pools[tier].append(f['answers']==f['predictions'])
    for tier in ((16,2,2),(64,2,2),(128,2,2),(16,8,2),(16,2,8),(64,4,8)):
        values=pools[tier]
        if values and .2<=np.mean(values)<=.8:
            return tier
    return None


def evaluate(tier,rows,ev,device,folder):
    if tier is None:
        write(folder/'capacity.json',{'status':'NO_DEVELOPMENT_TIER_IN_RANGE','qualified':False})
        return
    outcomes={}
    raw=[]
    n,k,d=tier
    for key,row in rows.items():
        if row['worker']!='surface' or 'route' in row or row['width'] not in (96,3091):
            continue
        size,seed=row['width'],row['seed']
        model=TypedExecutor(size).to(device)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'surface.pt'
            with ev.member(key,'surface.pt') as src,path.open('wb') as dst:
                shutil.copyfileobj(src,dst)
            model.load_state_dict(torch.load(path,map_location=device,weights_only=True)['model'])
        wins=[]
        with torch.no_grad():
            for i in range(128):
                cases=family(np.random.default_rng([seed,i,103371,n,k,d]),n,k,d)
                e,q,o,y=tensor_batch(cases,device)
                pred=model(e,q,o).argmax(-1)
                wins.append(bool((pred==y).all()))
                raw.append(dict(width=size,seed=seed,family=i,query=q.tolist(),program=o[0].tolist(),
                                predictions=pred.tolist(),answers=y.tolist()))
        outcomes[size,seed]=wins
    pairs={}
    qualifies=True
    for seed in (7,19,41):
        a,b=outcomes[96,seed],outcomes[3091,seed]
        rng=np.random.default_rng(107+seed)
        diff=np.asarray(b,dtype=float)-np.asarray(a,dtype=float)
        lo,hi=np.quantile(diff[rng.integers(0,128,(4000,128))].mean(1),[.025,.975])
        qualifies &= bool(diff.mean()>=.10 and lo>0)
        pairs[seed]=dict(small=sum(a),large=sum(b),delta=float(diff.mean()),ci95=[float(lo),float(hi)])
    write(folder/'capacity_predictions.json',raw)
    write(folder/'capacity.json',dict(tier=tier,per_seed=pairs,qualified=qualifies,
                                      scope='typed conditional graph executor, locked capacity tier'))
