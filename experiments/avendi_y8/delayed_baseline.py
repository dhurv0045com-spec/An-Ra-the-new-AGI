"""End-to-end byte GRU for the delayed-edge task with the same tool and response feedback."""
import random
import torch
from torch import nn
from experiments.avendi_y7 import tasks
from experiments.avendi_y4.models import ENT_TO_IDX,IDX_TO_ENT


def fixture(seed,family,split):
    world=tasks.build_latent_graph(seed,3+family%3,split=split,family_index=family)
    path=world["latent"]["trajectory"]
    key,original=path[-2:];rival=world["rival"]
    unused=next(e for e in ENT_TO_IDX if e not in {v for pair in world["rows"] for v in pair})
    book=[original,rival,unused]
    live=[(a,b) for a,b in world["rows"] if a!=key]
    terminals=sorted(set(world["terminal_nodes"])|set(book))
    text=tasks.render_graph(live,path[0],"G0_arrow",terminal_nodes=terminals,cost=.05,
                            reliability=1.,tool_available=True)["public_prompt"]
    return text,key,original,rival,book


class BytePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(257,32)
        self.rnn=nn.GRU(32,80,batch_first=True)
        self.ask=nn.Linear(80,65)
        self.answer=nn.Linear(80,64)
    def read(self,texts,state=None):
        from torch.nn.utils.rnn import pad_sequence,pack_padded_sequence
        seqs=[torch.tensor(list(t.encode()) or [256],device=self.emb.weight.device) for t in texts]
        x=self.emb(pad_sequence(seqs,batch_first=True,padding_value=256))
        _,h=self.rnn(pack_padded_sequence(x,[len(t) for t in seqs],batch_first=True,enforce_sorted=False),state)
        return h
    def episode(self,texts,keys,answers,teacher):
        hidden=self.read(texts)
        logits=self.ask(hidden[0])
        requests=logits.argmax(-1).tolist()
        valid=[teacher or requests[i]==ENT_TO_IDX[k] for i,k in enumerate(keys)]
        replies=[f"{k}->{a}" if ok else "" for ok,k,a in zip(valid,keys,answers)]
        # Only a vector written while receiving the tool reply survives context reset.
        saved=self.read(replies)
        final=self.answer(self.read(texts,saved)[0])
        return logits,final,valid


def run(seed,device,canary,path):
    torch.manual_seed(seed)
    model=BytePolicy().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    rng=random.Random(seed)
    train=[fixture(seed+77513,i,"train") for i in range(4 if canary else 128)]
    for i in range(2 if canary else 512):
        rows=rng.choices(train,k=4 if canary else 16)
        texts,keys,_,_,_=zip(*rows)
        answers=[row[2+rng.randrange(2)] for row in rows]
        q,a,valid=model.episode(texts,keys,answers,teacher=i%2==0)
        y=torch.tensor([ENT_TO_IDX[k] for k in keys],device=device)
        loss=nn.functional.cross_entropy(q,y)
        if any(valid):
            z=torch.tensor([ENT_TO_IDX[k] for k in answers],device=device)
            loss+=nn.functional.cross_entropy(a[valid],z[valid])
        opt.zero_grad();loss.backward();opt.step()
    torch.save(model.state_dict(),path)
    raw=[]
    for i in range(2 if canary else 64):
        text,k,a,b,book=fixture(seed+78011,i,"dev")
        random.Random(str((seed,i))).shuffle(book)
        perm=list(range(3));random.Random(str((seed,i,"rule"))).shuffle(perm)
        with torch.no_grad():
            query,pred,valid=model.episode([text,text],[k,k],[a,b],teacher=False)
        for j,t in enumerate((a,b)):
            endpoint=IDX_TO_ENT[int(pred[j].argmax())]
            head=nn.Linear(3,3,bias=False,device=device);nn.init.zeros_(head.weight)
            feedback=torch.eye(3,device=device)
            adapt=torch.optim.SGD(head.parameters(),lr=1.)
            adapt.zero_grad();nn.functional.cross_entropy(head(feedback),torch.tensor(perm,device=device)).backward();adapt.step()
            code=int(head(feedback[book.index(endpoint)]).argmax()) if endpoint in book else None
            raw.append(dict(family=i,fork="byte_gru",public_prompt=text,truth_endpoint=t,
                      purchased=valid[j],request=int(query[j].argmax()),paid=.05 if valid[j] else 0.,
                      delayed_answer=endpoint,public_codebook=book,public_rule_examples=perm,
                      predicted=code,expected=perm[book.index(t)],head_delta=float(head.weight.detach().norm())))
    return {"rows":raw,"parameters":sum(p.numel() for p in model.parameters()),"scope":"public bytes, same delayed-edge worlds and learned response-code update; supervised request and endpoint during training"}
