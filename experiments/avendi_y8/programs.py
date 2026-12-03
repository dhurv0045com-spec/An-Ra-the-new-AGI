"""Public conditional updates. Two interpreters and a split key invariant to renaming."""
import hashlib
import random
from collections import defaultdict

OPS = ("copy", "swap", "if")
SPLITS = ("train","dev","confirm","transfer")


def family_key(ops, query):
    mapping = {}
    def slot(x):
        if x not in mapping:
            mapping[x] = len(mapping)
        return mapping[x]
    # Canonical first use; operands are ordered and the queried register is a semantic role.
    payload = ([(op, *(slot(v) for v in args)) for op, *args in ops], slot(query))
    return hashlib.sha256(repr(payload).encode("ascii")).hexdigest()


def solve(regs, ops, query):
    state = dict(regs)
    for op, *args in ops:
        a,b = args[:2]
        if op == "copy":
            state[a] = state[b]
        elif op == "swap":
            state[a],state[b] = state[b],state[a]
        elif op == "if":
            flag, alt = args[2:]
            state[a] = state[b] if state[flag] else state[alt]
        else:
            raise ValueError(op)
    return state[query]


def expression(regs, ops, query):
    # Backwards slicing independently resolves each operand at its last write.
    def value(k,t):
        for i in range(t-1,-1,-1):
            op, *args = ops[i]
            a,b = args[:2]
            if k==a:
                source = b if op != "if" or value(args[2],i) else args[3]
                return value(source,i)
            if op=="swap" and k==b:
                return value(a,i)
        return regs[k]
    return value(query,len(ops))


def generate(seed, split, count):
    if split not in SPLITS:
        raise ValueError(split)
    rng = random.Random(seed)
    seen, rows = set(), []
    while len(seen)<count:
        names=list("abcdef")
        ops=[]
        for _ in range(rng.randint(3,7)):
            op=rng.choice(OPS)
            ops.append((op,*rng.sample(names,4 if op=="if" else 2)))
        query=rng.choice(names)
        key=family_key(ops,query)
        if int(key[:8],16)%4!=SPLITS.index(split) or key in seen:
            continue
        regs={k:rng.randrange(2) for k in names}
        ans=solve(regs,ops,query)
        eligible=[]
        for k in names:
            alt={**regs,k:1-regs[k]}
            if solve(alt,ops,query)!=ans:
                eligible.append(alt)
        if not eligible:
            continue
        seen.add(key)
        for idx,r in enumerate([regs,rng.choice(eligible)]):
            y=solve(r,ops,query)
            if expression(r,ops,query)!=y:
                raise ValueError("independent solver disagreement")
            rows.append(dict(family=key,variant=idx,registers=r,operations=ops,query=query,expected=y))
    return rows


def tokens(row):
    vocab=["<pad>","<ask>",*list("abcdef"),"0","1",*OPS]
    seq=[v for k,b in sorted(row["registers"].items()) for v in (k,str(b))]
    seq.extend(v for op in row["operations"] for v in op)
    seq.extend(["<ask>",row["query"]])
    return [vocab.index(v) for v in seq]


DATA_ARMS=("fixed","fresh","paired","adaptive","curriculum","short_fixed","more_unique")


def run(seed,device,canary=False,output=None,arm="fixed"):
    if arm not in DATA_ARMS:
        raise ValueError(arm)
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pad_sequence
    torch.manual_seed(seed)
    model=nn.ModuleDict({"emb":nn.Embedding(13,48), "state":nn.GRU(48,64,batch_first=True),"read":nn.Linear(64,2)}).to(device)
    def pred(rows):
        ids=[torch.tensor(tokens(r),device=device) for r in rows]
        x=pad_sequence(ids,batch_first=True)
        h,_=model["state"](model["emb"](x))
        return model["read"](h[torch.arange(len(ids),device=device),[len(i)-1 for i in ids]])
    train=generate(seed,"train",8 if canary else (1024 if arm=="more_unique" else 128))
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    rng=random.Random(seed)
    updates=2 if canary else (256 if arm=="short_fixed" else 512)
    errors=defaultdict(lambda:1.)
    seen=set()
    curve=[]
    for step in range(updates):
        if arm=="fresh" and step%8==0:
            train=generate(seed+81099*step,"train",8 if canary else 64)
        if arm=="paired":
            ids=rng.choices(range(len(train)//2),k=8)
            batch=[train[2*i+j] for i in ids for j in (0,1)]
        elif arm=="adaptive":
            batch=rng.choices(train,weights=[.1+errors[r["family"]] for r in train],k=16)
        elif arm=="curriculum":
            cap=3+min(4,5*step//updates)
            batch=rng.choices([r for r in train if len(r["operations"])<=cap] or train,k=16)
        else:
            batch=rng.choices(train,k=16)
        seen.update(r["family"] for r in batch)
        opt.zero_grad()
        logits=pred(batch)
        target=torch.tensor([r["expected"] for r in batch],device=device)
        losses=nn.functional.cross_entropy(logits,target,reduction="none")
        for r,err in zip(batch,losses.detach().tolist()):
            errors[r["family"]]=.8*errors[r["family"]]+.2*err
        losses.mean().backward()
        if step%max(1,updates//4)==0:
            curve.append({"step":step,"loss":float(losses.detach().mean()),"unique_families":len(seen)})
        opt.step()
    rows=generate(seed+12001,"dev",4 if canary else 128)
    with torch.no_grad():
        for start in range(0,len(rows),32):
            part=rows[start:start+32]
            for r,y in zip(part,pred(part).argmax(-1).tolist()):
                r["predicted"]=y
    if output:
        torch.save(model.state_dict(),output)
    return {"rows":rows,"split":"dev","status":"COMPLETE","last_pool_families":len(train)//2,"unique_presented":len(seen),"updates":updates,"presentations":updates*16,"arm":arm,"curve":curve}
