"""Xavier 17. BALAH Janus United plus a shared residual adapter and a bounded set scorer."""
import torch, math
from torch import nn
import torch.nn.functional as F
from experiments.meridian import united

class Xavier17(united.United):
    def __init__(self):
        super().__init__(512,6)
        self.transfer=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,96),nn.SiLU(),nn.Linear(96,512))
        nn.init.normal_(self.transfer[-1].weight,std=.0005)
        nn.init.zeros_(self.transfer[-1].bias)
        # BALAH found this scalar cancels under softmax.
        self.edge[-1].bias.requires_grad_(False)
    def isolate(self):
        import copy
        self.requires_grad_(False)
        self.text_transfer=copy.deepcopy(self.transfer).requires_grad_(True)
    def encode(self,x,ranking=False):
        z=self.context(self.project(x))
        correction=self.transfer(z)
        if ranking and hasattr(self,"text_transfer"):
            correction=torch.where(x[:,:,31:]>.5,self.text_transfer(z),correction)
        return self.readout(z+self.mix(z)+correction)
    def belief(self,h):
        from experiments.janus_unified.mind import Unified
        prior=Unified.belief(self,h)
        c=h[:,:,8:16,None]*h[:,:,None,:8]
        x=torch.cat([prior,c[:,:4].mean(1),c[:,10:].sum(1),(c*h[:,:,18,None,None]).sum(1)],-1)
        return (prior.clamp_min(1e-12).log()+self.encode(x)).softmax(-1)
    def rank(self,x,views=1):
        # Average cyclic candidate orders. No candidate ID, truth table or teacher state.
        n=x.size(1)
        shifts=list(range(0,n,max(1,n//views)))[:views]
        z=self.encode(torch.cat([x.roll(k,1) for k in shifts]),ranking=True).mean(-1)
        return torch.stack([a.roll(-k,1) for a,k in zip(z.chunk(len(shifts)),shifts)]).mean(0).float()

def fetch(public,private,idx,gen,trust,noisy,policy="active"):
    miss,pred,desc=(public[k][idx] for k in ("miss","pred","desc"))
    dev=miss.device
    n=len(idx)
    active=torch.arange(n,device=dev)
    initial=miss.sum(-1).float()
    paid=[]
    picks=[]
    tried=torch.zeros(n,64,dtype=torch.bool,device=dev)
    random_order=torch.rand((n,64),device=dev,generator=gen)
    teacher=private["answer"][idx]
    for turn in range(3):
        costs=initial*2
        if paid:costs=costs+trust[:,None]*torch.stack(paid).sum(0)
        if policy=="random":
            value=random_order
        else:
            cost,top=costs.topk(8,largest=False,sorted=True)
            votes=pred[active[:,None],top]
            mass=(-cost).softmax(1)
            agree=(votes[:,:,None]==votes[:,None,:]).float()
            value=1-(agree*mass[:,None,:,None]*mass[:,:,None,None]).sum((1,2))
        query=value.masked_fill(tried,-2).argmax(1)
        tried[active,query]=True
        observed=teacher[active,query]
        answers=pred.gather(2,query[:,None,None].expand(-1,32,1)).squeeze(-1)
        # A noisy teacher gives a competing answer when possible, otherwise an invalid label.
        rival=answers.masked_fill(answers==observed[:,None],-1).amax(1)
        response=torch.where(noisy[:,turn],rival,observed)
        paid.append((answers!=response[:,None]).float())
        picks.append(query)
    paid=torch.stack(paid,-1)
    total=2*initial+trust[:,None]*paid.sum(2)
    cost,top=total.topk(8,largest=False,sorted=True)
    rows=(active[:,None],top)
    obs=miss[rows].float()
    feedback=paid[rows]
    stats=obs.reshape(n,8,8,4).sum(-1)/2
    extra=torch.stack([obs.sum(-1)/4,feedback.sum(-1)/3,trust[:,None].expand(n,8)/3,cost/8],-1)
    feats=torch.cat([stats,feedback,1-feedback,extra,desc[rows]],-1)
    return feats,cost,top,torch.stack(picks,1)

def logits(model,x,cost,views=1):
    return model.rank(x,views)-cost

def rank_loss(model,data,gen,batch):
    public,private=data
    dev=public["desc"].device
    ids=torch.randint(len(private["hits"]),(batch,),device=dev,generator=gen)
    # The source's reliability estimate is a noisy prior, not the realized error flag.
    estimated=torch.rand(batch,device=dev,generator=gen)*.28+.02
    rate=(estimated+.09*torch.randn(batch,device=dev,generator=gen)).clamp(0,.45)
    trust=torch.logit(1-estimated)
    corrupt=torch.rand((batch,3),device=dev,generator=gen)<rate[:,None]
    x,cost,top,_=fetch(public,private,ids,gen,trust,corrupt)
    target=private["hits"][ids].gather(1,top)
    perm=torch.rand((batch,8),device=dev,generator=gen).argsort(1)
    loc=(torch.arange(batch,device=dev)[:,None],perm)
    score=logits(model,x[loc],cost[loc])
    # A missing answer never becomes a false positive label.
    return -(score.log_softmax(1)*target[loc]).sum()/target.sum().clamp_min(1)



def load_model(path,device="cuda"):
    data=torch.load(path,map_location="cpu",weights_only=True)
    model=Xavier17()
    if "text_transfer.0.weight" in data["model"]:model.isolate()
    model.load_state_dict(data["model"])
    return model.to(device).eval()
