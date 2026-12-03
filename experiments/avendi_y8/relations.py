"""Direct mention-to-mention reader over public UTF-8 bytes and lexical entity candidates."""
import random
import re
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F
from experiments.avendi_y7 import tasks


class RelationReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(257,32)
        self.enc=nn.GRU(32,40,bidirectional=True,batch_first=True)
        self.role=nn.Linear(80,4)
        self.q=nn.Linear(80,32)
        self.k=nn.Linear(80,32)
        self.distance=nn.Embedding(65,1)

    def forward(self,text):
        raw=text.encode("utf-8")
        matches=list(re.finditer(rb"[A-H][0-7]",raw))
        if not matches:raise ValueError("empty lexical panel")
        dev=self.emb.weight.device
        ids=torch.tensor(list(raw),device=dev)
        h=self.enc(self.emb(ids)[None])[0][0]
        starts=torch.tensor([m.start() for m in matches],device=dev)
        v=(h[starts]+h[starts+1])/2
        delta=(starts[:,None]-starts[None,:]).clamp(-32,32)+32
        links=self.q(v)@self.k(v).T/(32**.5)+self.distance(delta).squeeze(-1)
        return self.role(v),links,matches


def targets(item,matches):
    prompt=item["public_prompt"]
    def bytepos(span):return tuple(len(prompt[:p].encode("utf-8")) for p in span)
    index={m.span():i for i,m in enumerate(matches)}
    labels=[0]*len(index)
    edges=[]
    for k,v in item["links"]:
        a,b=index[bytepos(k)],index[bytepos(v)]
        labels[a],labels[b]=1,2
        edges.append((a,b))
    query=index[bytepos(item["query_span"])]
    labels[query]=3
    return labels,edges,query


def decode(roles,links,matches,truth,oracle_roles,oracle_links):
    labels,edges,q=truth
    pred=(labels if oracle_roles else roles.argmax(-1).tolist())
    keys=[i for i,v in enumerate(pred) if v==1]
    vals=[i for i,v in enumerate(pred) if v==2]
    queries=[i for i,v in enumerate(pred) if v==3]
    if oracle_links:
        pairs=[(a,b) for a,b in edges if a in keys and b in vals]
    elif keys and vals:
        ki,vi=linear_sum_assignment(-links[keys][:,vals].detach().cpu().numpy())
        pairs=[(keys[a],vals[b]) for a,b in zip(ki,vi)]
    else:pairs=[]
    name=lambda i:matches[i].group().decode()
    rows=[(name(i),name(j)) for i,j in pairs]
    query=name(queries[0]) if len(queries)==1 else None
    return {"mention_edges":pairs,"query_mention":queries[0] if len(queries)==1 else None,
            "rows":rows,"query":query,"answer":tasks.walk_functional_graph(rows,query)["answer"] if query else None}


def run(arm,seed,device,canary,path):
    torch.manual_seed(seed)
    model=RelationReader().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    rng=random.Random(seed)
    pool=tasks.build_reader_items(seed,1 if canary else (8 if arm=="overfit" else 128),"procedural","train")
    for step in range(1 if canary else 512):
        batch=rng.sample(pool,min(4 if canary else 8,len(pool)))
        losses=[]
        for row in batch:
            roles,links,matches=model(row["public_prompt"])
            labels,edges,_=targets(row,matches)
            keys,vals=zip(*edges)
            order=list(vals)
            if arm=="link_sham":rng.shuffle(order)
            losses.append(F.cross_entropy(roles,torch.tensor(labels,device=device))+
                          F.cross_entropy(links[list(keys)],torch.tensor(order,device=device)))
        opt.zero_grad();torch.stack(losses).mean().backward();opt.step()
    n=1 if canary else 128
    panels={"train_memorization":pool[:8 if canary else 64]}
    for size,split in (("short","train"),("long","dev")):
        for syntax,grammar in (("familiar","train"),("unseen","transfer")):
            panels[size+"_"+syntax]=tasks.build_reader_items(seed+812551,n,"procedural",split,grammar_split=grammar)
    raw=[]
    with torch.no_grad():
        for cell,items in panels.items():
            for row in items:
                role,link,matches=model(row["public_prompt"])
                truth=targets(row,matches)
                preds={f"{a}{b}":decode(role,link,matches,truth,a,b) for a in (0,1) for b in (0,1)}
                if preds["11"]["answer"]!=row["gold"]:raise ValueError("oracle substitution failed")
                raw.append(dict(cell=cell,family=row["family_id"],case=row["world_id"],text=row["public_prompt"],
                            expected=row["gold"],expected_edges=truth[1],expected_query=truth[2],role_targets=truth[0],
                            role_predictions=role.argmax(-1).tolist(),byte_spans=[m.span() for m in matches],forks=preds))
    torch.save(model.state_dict(),path)
    return {"rows":raw,"span_contract":"public lexical candidates as exact UTF-8 [begin,end) mentions; learned role selection",
            "steps":step+1,"parameters":sum(p.numel() for p in model.parameters())}
