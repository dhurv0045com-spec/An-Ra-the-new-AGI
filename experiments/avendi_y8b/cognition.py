"""Calibrated acquisition and frozen memory interventions on paired public worlds."""
from pathlib import Path
import io
import zipfile
import numpy as np
import torch
from torch import nn
from experiments.avendi_y8.campaign import write

SEEDS = (7, 19, 41)


def jobs():
    return [dict(id=f"C-{task}-{seed}", task=task, seed=seed)
            for seed in SEEDS for task in ("acquire", "memory")]


def channels(reliability):
    return np.stack([np.eye(4)*r + (1-np.eye(4))*((1-r)/3) for r in reliability])


def action_values(p, mats, costs, available, depth):
    """Finite horizon DP with at most one draw per channel and a MAP terminal decision."""
    values = np.full(4, -np.inf)
    values[0] = p.max()
    if depth:
        for i in np.flatnonzero(available):
            joint = p[:, None]*mats[i]
            probs = joint.sum(0)
            remaining = available.copy()
            remaining[i] = False
            values[i+1] = -costs[i] + sum(
                mass * action_values(joint[:, o]/mass, mats, costs, remaining, depth-1).max()
                for o, mass in enumerate(probs) if mass)
    return values


def scenario(rng):
    prior = rng.dirichlet(np.ones(4))
    reliability = rng.beta(3, 2, 3)
    trials = rng.integers(1, 20, 3)
    hits = rng.binomial(trials, reliability)
    # Beta-binomial predictive likelihood; one use per independent channel.
    estimate = (3+hits)/(5+trials)
    costs = rng.uniform(.005, .28, 3)
    state = int(rng.choice(4, p=prior))
    observations = [int(rng.choice(4, p=m[state])) for m in channels(reliability)]
    return prior, estimate, costs, state, observations, hits, trials


def features(p, r, c, available, depth):
    return np.concatenate((p, r, c, available, [depth/2])).astype('float32')


def acquisition(job, output, device):
    seed = job['seed']
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed+272211)
    model = nn.Sequential(nn.Linear(14, 64), nn.Tanh(), nn.Linear(64, 4)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    for step in range(job.get('updates', 256)):
        x, labels, masks = [], [], []
        for _ in range(16):
            p,r,c,_,obs,_,_ = scenario(rng)
            available = np.ones(3, dtype=bool)
            mats = channels(r)
            depth = 2
            if rng.random() < .5:
                k = rng.integers(3)
                p = p*mats[k,:,obs[k]]
                p /= p.sum()
                available[k] = False
                depth -= 1
            mask = np.r_[True,available]
            q = action_values(p,mats,c,available,depth)
            x.append(features(p,r,c,available,depth))
            labels.append(int(q.argmax()))
            masks.append(mask)
        logits = model(torch.tensor(np.stack(x),device=device))
        loss = nn.functional.cross_entropy(logits.masked_fill(~torch.tensor(np.stack(masks),device=device), -1e9),
                                           torch.tensor(labels, device=device))
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), updates=step+1),output/'policy.pt')
    rows = []
    rng = np.random.default_rng(seed+770144)
    with torch.no_grad():
        for family in range(job.get('families',128)):
            prior,r,c,state,obs,hits,trials = scenario(rng)
            mats = channels(r)
            for arm in ('exact','learned','never_buy'):
                p = prior.copy()
                available = np.ones(3,dtype=bool)
                paid, regret, trace = 0., 0., []
                for depth in (2,1):
                    q = action_values(p,mats,c,available,depth)
                    if arm == 'exact':
                        a = int(q.argmax())
                    elif arm == 'learned':
                        scores = model(torch.tensor(features(p,r,c,available,depth),device=device)).cpu().numpy()
                        a = int(np.where(np.r_[True,available],scores,-np.inf).argmax())
                    else:
                        a = 0
                    trace.append(a)
                    regret += float(q.max()-q[a])
                    if a == 0:
                        break
                    k = a-1
                    paid += c[k]
                    available[k] = False
                    p *= mats[k,:,obs[k]]
                    p /= p.sum()
                answer = int(p.argmax())
                rows.append(dict(family=family,arm=arm,prior=prior.tolist(),hits=hits.tolist(),
                                 trials=trials.tolist(),costs=c.tolist(),observations=obs,state=state,
                                 trace=trace,answer=answer,paid=paid,reward=float(answer==state)-paid,
                                 summed_conditional_regret=regret))
    write(output/'predictions.json',rows)
    return dict(families=len(rows)//3,updates=step+1,scope='learned acquisition with exact posterior updates')


def frozen_memory(job, output, device):
    seed = job['seed']
    member = f'jobs/mechanism-y8.memory.learned_retrieval-{seed}/weights.pt'
    if job.get('origin')=='fresh':
        from experiments.avendi_y8.mechanisms import run_job
        member='fresh_memory.pt'
        run_job('y8.memory.learned_retrieval',seed,device,canary=False,
                output_path=str(output/member),steps=job['updates'],evaluate=False)
        state=torch.load(output/member,map_location=device,weights_only=True)
    else:
        with zipfile.ZipFile(job['archive']) as z:
            state = torch.load(io.BytesIO(z.read(member)), map_location=device, weights_only=True)
    if state['seed'] != seed or state['arm'] != 'y8.memory.learned_retrieval':
        raise ValueError('memory checkpoint identity mismatch')
    state = state['state_dict']
    generator = np.random.default_rng(seed+924431)
    rows = []
    for n in (4,8,16,32):
        for family in range(job.get('families',128)):
            keys = generator.choice(64,n,replace=False)
            vals = generator.choice(64,n,replace=False)
            alternative = next(i for i in range(64) if i not in vals)
            for op in ('retain','overwrite','erase_irrelevant','erase_relevant','conflict_last_write'):
                k,v = keys.copy(),vals.copy()
                if op == 'overwrite':
                    v[0] = alternative
                elif op == 'erase_irrelevant':
                    k,v = k[:-1],v[:-1]
                elif op == 'erase_relevant':
                    k,v = k[1:],v[1:]
                elif op == 'conflict_last_write':
                    k,v = np.r_[k,k[0]],np.r_[v,alternative]
                target = dict(zip(k,v)).get(keys[0],-1)
                kv = torch.as_tensor(k,device=device)
                vv = torch.as_tensor(v,device=device)
                scores = state['key.weight'][kv] @ state['query.weight'][keys[0]] / (32**.5)
                value = scores.softmax(0) @ state['value.weight'][vv]
                pred = int(nn.functional.linear(value,state['out.weight'],state['out.bias']).argmax())
                rows.append(dict(family=family,capacity=n,operation=op,keys=k.tolist(),values=v.tolist(),
                                 query=int(keys[0]),reference=int(target),predicted=pred))
    write(output/'predictions.json',rows)
    return dict(rows=len(rows),parent=member,scope='frozen binding readout; absent answer scored as failure')


def run(job, output: Path, device: str):
    output.mkdir(parents=True,exist_ok=True)
    if job['task']=='acquire':
        return acquisition(job,output,device)
    if job['task']=='memory':
        return frozen_memory(job,output,device)
    raise ValueError(job['task'])
