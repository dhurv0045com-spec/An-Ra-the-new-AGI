"""Selection and reporting are disjoint. Scores are exact whole-task answers."""
import torch
from statistics import mean
from torch.nn import functional as F
from model21 import execute, OLD, NEW, DOMAINS
from tasks19 import world
from eval19 import infer,scores
from eval20 import tool_episode


def averages(data):
    def avg(keys):
        return mean(data[k]["exact"] for k in keys)
    return dict(old=avg(OLD),new=avg(NEW),balanced=avg(DOMAINS),
                worst=min(data[k]["exact"] for k in DOMAINS))


@torch.inference_mode()
def panel(net,n,seed):
    net.eval()
    out = {}
    for i,k in enumerate(DOMAINS):
        depth = 2 if k in ("tools","graph","language") else 1
        x,y = world(k,seed+i,n,"cuda",depth=depth,width=8)
        out[k] = scores(infer(net,x),y)
    for d in (4,8,16):
        x,y = world("language",seed+100+d,n,"cuda",depth=d)
        out[f"program_{d}"] = scores(infer(net,x),y)
    x,y = world("tools",seed+200,n,"cuda",depth=3)
    out["complete"] = tool_episode(net,x,"direct")
    return out


def criterion(data):
    a = averages(data)
    hard = mean(data[k]["exact"] for k in ("program_4","program_8","program_16","complete"))
    error = mean(data[k]["brier"] for k in DOMAINS)
    return dict(**a,challenge=hard,brier=error,
                utility=.70*a["balanced"]+.20*hard+.10*a["worst"]-.05*error)


def improves(now,best):
    if best is None:
        return True
    return (now["utility"]>best["utility"] and
            all(now[k]>=best[k]-.01 for k in ("old","new","challenge")))


@torch.inference_mode()
def counterfactual(net,n):
    results = {}
    for d in (2,4,6,8,12,16):
        x,y = world("language",921400000+d,n,"cuda",depth=d)
        start = x[:,0,:16].argmax(1)
        ops = x[:,1:d+1,16:20].argmax(-1)
        z = infer(net,x)
        def compare(a,b):
            return a[:,:16].argmax(1)==b[:,:16].argmax(1)
        alt = x.clone()
        alt[:,d] = 0
        deleted = infer(net,alt)
        prefix = execute(start,ops[:,:-1])
        ops[:,-1] = (ops[:,-1]+1)%4
        alt[:,d,32] = 1
        alt[:,d,16:20] = F.one_hot(ops[:,-1],4).float()
        changed = infer(net,alt)
        truth = execute(start,ops)
        different = ~compare(y,truth)
        stat = scores(z,y)
        stat.update(prefix_match=int(compare(z,prefix).sum()),
                    delete_invariant=int(compare(z,deleted).sum()),
                    changed_target=int(different.sum()),
                    changed_invariant=int((different&compare(z,changed)).sum()),
                    both_correct=int((different&compare(z,y)&compare(changed,truth)).sum()))
        # Jointly held out initial state and operation bigram.
        ops[:,-2:] = ops.new_tensor([3,2])
        start.fill_(15)
        alt[:,0,:16] = F.one_hot(start,16).float()
        alt[:,1:d+1,16:20] = F.one_hot(ops,4).float()
        stat["held_out"] = scores(infer(net,alt),execute(start,ops))
        results[str(d)] = stat
    return results
