"""Capacity versus complexity on typed graph programs with matched public interventions."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from experiments.avendi_y8.campaign import write
from pathlib import Path


def jobs():
    return [dict(id=f'S6-typed-w{width}-s{seed}',seed=seed,width=width,updates=512,stage='I6_capacity')
            for width in (96,384,1536,3091) for seed in (7,19,41)] + [
        dict(id=f'S6-{route}-w{width}-s{seed}',seed=seed,width=width,updates=512,stage='I6_capacity',route=route)
        for width in (96,3091) for seed in (7,19,41) for route in ('factorized','shuffled','curriculum')]


def family(rng,n,relations,depth):
    # Each operation induces a permutation; multiple outgoing relations at a node and shared destinations.
    tables = np.stack([rng.permutation(n) for _ in range(relations)])
    program = rng.integers(relations,size=depth)
    start = int(rng.integers(n))
    alternate = (start+1)%n
    def follow(tab, query):
        for op in program:
            query = tab[op,query]
        return int(query)
    # A global conjugation is an independent semantic cross-check and renaming sibling.
    rename = rng.permutation(n)
    renamed = np.empty_like(tables)
    renamed[:,rename] = rename[tables]
    cases = []
    for tab,perm in ((tables,np.arange(n)),(renamed,rename)):
        for query in (start,alternate):
            answer = follow(tab,int(perm[query]))
            assert answer == perm[follow(tables,query)]
            r,s = np.indices(tab.shape)
            edges = np.stack((s.flatten(),r.flatten(),tab.flatten()),axis=1)
            order = rng.permutation(len(edges))
            for ix in (order,order[::-1]):
                cases.append((edges[ix].copy(),int(perm[query]),program.copy(),answer))
    return cases


class TypedExecutor(nn.Module):
    def __init__(self,width,route="joint"):
        self.route=route
        super().__init__()
        self.entities = nn.Embedding(128,width)
        self.relations = nn.Embedding(8,width)
        self.q = nn.Linear(width,width,bias=False)
        self.k = nn.Linear(width,width,bias=False)
        self.scale = nn.Parameter(torch.tensor(2.0))

    def forward(self,edges,query,ops):
        # Project each public identity once so width costs do not scale with duplicate rows.
        eq,ek = self.q(self.entities.weight),self.k(self.entities.weight)
        rq,rk = self.q(self.relations.weight),self.k(self.relations.weight)
        src,relation,dst = edges.unbind(-1)
        joint = self.route=="joint"
        keys = F.normalize(ek[src]+rk[relation] if joint else ek[src],dim=-1)
        roles = F.normalize(rk,dim=-1)
        gain = self.scale.clamp(max=4.6).exp()
        state = F.one_hot(query,128).float()
        for op in ops.unbind(1):
            q = F.normalize(state@eq+rq[op] if joint else state@eq,dim=-1)
            logits = (keys*q[:,None,:]).sum(-1)
            if not joint:
                # Two compulsory learned factors. No oracle relation mask.
                role = (F.normalize(rq[op],dim=-1) @ roles.T).gather(1,relation)
                if self.route=="shuffled":
                    role=role.roll(1,1)
                logits=(logits+role)*2**-.5
            mass = (logits*gain).softmax(-1)
            state = torch.zeros_like(state).scatter_add(1,dst,mass)
        return state


def tensor_batch(cases,device):
    return tuple(torch.as_tensor(np.stack(a),device=device) for a in zip(*cases))


def run(job,output:Path,device):
    output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(job['seed'])
    route=job.get('route','joint')
    model = TypedExecutor(job['width'],route).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=.0003)
    checkpoint = output/'surface.pt'
    start = 0
    if checkpoint.exists():
        cp = torch.load(checkpoint,map_location=device,weights_only=True)
        if cp.get('route','joint')!=route or cp['width']!=job['width'] or cp['seed']!=job['seed']:
            raise ValueError('foreign surface checkpoint')
        model.load_state_dict(cp['model'])
        opt.load_state_dict(cp['optimizer'])
        start = cp['update']
    for step in range(start,job['updates']):
        rng = np.random.default_rng([job['seed'],step,431])
        n,k,d = int(rng.choice([8,16,32])),int(rng.choice([2,4])),int(rng.choice([1,2,4]))
        if route=="curriculum":
            # Increase composition and semantic diversity, not just table size.
            level=min(3,4*step//job['updates'])
            n,k,d=((8,2,1),(16,2,2),(32,4,4),(64,8,6))[level]
        batch = [family(rng,n,k,d)[int(rng.integers(8))] for _ in range(16)]
        e,q,o,y = tensor_batch(batch,device)
        mass = model(e,q,o)
        loss = F.nll_loss(mass.clamp_min(1e-30).log(),y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (step+1)%64==0 or step+1==job['updates']:
            tmp = checkpoint.with_suffix('.tmp')
            torch.save(dict(seed=job['seed'],route=route,width=job['width'],update=step+1,model=model.state_dict(),
                            optimizer=opt.state_dict()),tmp)
            tmp.replace(checkpoint)
    tiers = [(16,2,2),(64,2,2),(128,2,2),(16,8,2),(16,2,8),(64,4,8)]
    rows = []
    with torch.no_grad():
        for n,k,d in tiers:
            for i in range(job.get('families',128)):
                cases = family(np.random.default_rng([job['seed'],i,817,n,k,d]),n,k,d)
                e,q,o,y = tensor_batch(cases,device)
                pred = model(e,q,o).argmax(-1).cpu().tolist()
                rows.append(dict(family=i,entities=n,relations=k,depth=d,
                                 edges=e[0].cpu().tolist(),program=o[0].tolist(),query=q.tolist(),
                                 answers=y.tolist(),predictions=pred))
    write(output/'surface.json',rows)
    return dict(route=route,parameters=sum(p.numel() for p in model.parameters()),families=len(rows),
                complete=sum(r['answers']==r['predictions'] for r in rows),split='development',
                scope='public operation sequence, learned addressing, supplied number of operations')
