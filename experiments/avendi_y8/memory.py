"""A persistent finite slot store. Learned addressing and explicit storage are tested separately."""
import random
import torch
from torch import nn
from experiments.avendi_y4.models import ENT_TO_IDX


class Slots:
    def __init__(self,capacity):
        self.capacity=capacity
        self.values={}
    def write(self,k,v):
        self.values.pop(k,None)
        self.values[k]=v
        if len(self.values)>self.capacity:self.values.pop(next(iter(self.values)))
    def erase(self,k):
        self.values.pop(k,None)


class Address(nn.Module):
    def __init__(self):
        super().__init__()
        self.query=nn.Embedding(64,48)
        self.key=nn.Embedding(64,48)
        self.empty=nn.Parameter(torch.tensor(0.))
    def forward(self,q,keys):
        sim=torch.einsum("bd,bkd->bk",self.query(q),self.key(keys))/(48**.5)
        return torch.cat((sim,self.empty.expand(len(q),1)),1)


def train(seed,device,canary):
    torch.manual_seed(seed)
    g=torch.Generator().manual_seed(seed+11153)
    model=Address().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.03)
    for _ in range(2 if canary else 512):
        ids=torch.rand(32,64,generator=g).argsort(-1)[:,:5].to(device)
        labels=torch.randint(5,(32,),generator=g).to(device)
        logits=model(ids[torch.arange(32,device=device),labels],ids[:,:4])
        opt.zero_grad();nn.functional.cross_entropy(logits,labels).backward();opt.step()
    return model.eval()


def read(store,key,model,device):
    if not store.values:return None
    if model is None:return store.values.get(key)
    keys=list(store.values)
    with torch.no_grad():
        logits=model(torch.tensor([ENT_TO_IDX[key]],device=device),
                     torch.tensor([[ENT_TO_IDX[k] for k in keys]],device=device))
    idx=int(logits.argmax(-1))
    return store.values[keys[idx]] if idx<len(keys) else None


def run(seed,archive,device,canary,output):
    from .diagnostics import restore
    from experiments.avendi_y7 import models,tasks
    learned=train(seed,device,canary)
    torch.save(learned.state_dict(),output)
    fc,_=restore(archive,seed,"crossed",device);fc.halt_head=None;fc.halt_mode="engineered"
    lc,identity=restore(archive,seed,"learned",device)
    rows=[]
    for idx in range(2 if canary else 128):
        w=tasks.build_latent_graph(seed+110993,3+idx%4,split="dev",family_index=idx)
        path=w["latent"]["trajectory"]; k,target=path[1:3];alt=w["rival"]
        live=[(a,b) for a,b in w["rows"] if a!=k]
        unused=[e for e in ENT_TO_IDX if e not in {v for pair in w["rows"] for v in pair}]
        for capacity in (1,2,4):
            for op in ("keep","erase_relevant","erase_irrelevant","edit","overwrite","overload"):
                store=Slots(capacity)
                store.write(unused[0],unused[1]);store.write(k,alt if op=="overwrite" else target)
                if op=="erase_relevant":store.erase(k)
                if op=="erase_irrelevant":store.erase(unused[0])
                if op in ("edit","overwrite"):store.write(k,alt if op=="edit" else target)
                if op=="overload":
                    for a in unused[:capacity]:store.write(a,unused[-1])
                gold=store.values.get(k)
                for method,addr in (("reference",None),("learned",learned)):
                    # The public traversal itself locates the gap after resetting the writing context.
                    node=tasks.walk_functional_graph(live,path[0])["path"][-1]
                    if node!=k:raise ValueError("memory intervention failed to hide required edge")
                    got=read(store,node,addr,device)
                    for name,executor in (("engineered",fc),("learned",lc)):
                        with torch.no_grad():
                            state=executor.memory.blank_state(1,torch.device(device))
                            if got:state=executor.memory.write_facts(state,[[(node,got)]])
                            res=executor.forward_rollout([live],[path[0]],state,[0.],[False],max_steps=13,
                                    terminal_nodes=[w["terminal_nodes"]],allow_tool_exec=False)
                        rows.append(dict(family=idx,operation=op,capacity=capacity,address=method,halt=name,
                               query=node,stored=list(store.values.items()),returned=got,expected_value=gold,
                               expected_op="ANSWER" if gold else "ABSTAIN",expected_answer=(alt if gold==alt else path[-1]) if gold else None,
                               predicted_op=["ANSWER","QUERY","ABSTAIN"][int(res["final_op"][0])],
                               predicted_answer=models.IDX_TO_ENT[int(res["final_logits"][0].argmax())]))
    return {"rows":rows,"stopping_parent":identity,"scope":"engineered store/update and gap localization, learned or exact retrieval, frozen traversal and two halt modes"}
