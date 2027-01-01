"""Additional held-out diagnostics on final weights. Selection is already frozen."""
import math
import torch
from train22 import load_checkpoint,stamp
from check20 import save
from eval21 import panel,criterion
from eval19 import infer,scores
from tasks19 import world,DOMAINS
from eval20 import tool_episode
from paired_stats import estimates


@torch.inference_mode()
def measure(model,n,seed):
    data = panel(model,n,seed)
    x,y = world("language",seed+2102,n,"cuda",depth=4)
    commands = scores(infer(model,x),y)
    x,_ = world("tools",seed+2103,n,"cuda",depth=3)
    exact = tool_episode(model,x,"direct")
    return dict(domains={k:data[k] for k in DOMAINS},summary=criterion(data),
                command4=commands,goal=exact["correct"],n=n)


def threshold(p,correct):
    # Fixed grid. Control empirical risk with a one-sided Wilson lower bound.
    z = 2.58
    for t in (.50,.60,.70,.80,.90,.95,.99):
        subset = correct[p>=t]
        n = len(subset)
        if n<32:
            continue
        r = float(subset.float().mean())
        lower = (r+z*z/(2*n)-z*math.sqrt(r*(1-r)/n+z*z/(4*n*n)))/(1+z*z/n)
        if lower>=.90:
            return t
    return 1.01


@torch.inference_mode()
def selective(model,n):
    from model19 import metrics
    guard = {}
    for i,k in enumerate(DOMAINS):
        def get(seed,hard):
            x,y = world(k,seed+i,n,"cuda",hard=hard,
                        depth=(4 if k=="language" else 2 if k in ("graph","tools") else 1),
                        width=12 if hard else 8)
            _,hit,p = metrics(infer(model,x),y)
            return hit,p
        c,p = get(955210000,False)
        cut = threshold(p,c)
        data = dict(cut=cut)
        for split,key,hard in (("fresh",955220000,False),("stress",955230000,True)):
            hit,prob = get(key,hard)
            def stats(level):
                ok = prob>=level
                return dict(accepted=int(ok.sum()),wrong=int((ok&~hit).sum()))
            data[split] = dict(n=n,total_correct=int(hit.sum()),fixed=stats(.8),calibrated=stats(cut))
        guard[k] = data
    return guard


def compare_one(dest,n):
    records = {}
    model = load_checkpoint(dest/"last.pt")
    fp = stamp(model)
    records["fingerprint"] = fp
    records["last"] = measure(model,n,998210000)
    records["guard"] = selective(model,n)
    model.structured = False
    records["backbone"] = measure(model,n,998210000)
    if hasattr(model,"plain"):
        model.plain = True
        records["plain"] = measure(model,n,998210000)
        model.plain = False
    else:
        records["plain"] = records["backbone"]
    model.structured = True
    if stamp(model)!=fp:
        raise RuntimeError("Weights changed")
    # Additional stream untouched by X21 development. No model selection on this sample.
    records["replication"] = measure(model,n,987654000)
    del model
    protected = load_checkpoint(dest/"protected.pt")
    records["protected"] = records["last"] if stamp(protected)==fp else measure(protected,n,998210000)
    return records


def evaluate(root,plan):
    n = 16 if plan["mode"]=="smoke" else 512
    for seed,key in sorted({(i,k) for s,i,k in plan["jobs"]}):
        data = {str(s):compare_one(root/f"x22-{s}-{seed}"/key,n) for s in (20,50)}
        paired = {name:estimates(data,name) for name in ("last","protected","backbone","plain","replication")}
        print("Fresh cases",seed,key,n,"per domain",paired["last"]["delta"],paired["last"]["case_interval_95"])
        save(root/f"extra-{seed}-{key}.json",dict(n=n,metrics=paired,receipts=data))
