"""Train Y8B independent-head donor on mutable functional graphs."""
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
try:
    from y8_donor import IndependentHeads
except ImportError:
    from research.green.y8_donor import IndependentHeads

ARMS=('tombstone_y8','recency_y8','no_erase_y8','shuffled_y8')
N=6
V=N+1

def worlds(seed,n,hops,device):
    g=torch.Generator().manual_seed(seed)
    vals=torch.randint(N,(n,N),generator=g)
    overwrite=torch.randint(N,(n,),generator=g)
    new=torch.randint(N,(n,),generator=g)
    erase=(overwrite+torch.randint(1,N,(n,),generator=g))%N
    query=torch.randint(N,(n,),generator=g)
    final=vals.clone(); final[torch.arange(n),overwrite]=new; final[torch.arange(n),erase]=N
    state=query.clone()
    for _ in range(hops):
        state=torch.where(state==N,torch.full_like(state,N),final.gather(1,state.clamp_max(N-1)[:,None]).flatten())
    return vals.to(device),overwrite.to(device),new.to(device),erase.to(device),query.to(device),state.to(device)

class MemoryReader(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.reader=IndependentHeads(width,V)
        self.keys=nn.Parameter(torch.eye(V))
        self.sharpness=nn.Parameter(torch.tensor(3.0))
    def forward(self,world,hops,arm):
        vals,overwrite,new,erase,query,_=world
        b=len(query); dev=query.device
        keys=F.normalize(self.keys,dim=-1)
        eye=torch.eye(V,device=dev)
        # An absent edge points to a distinguished UNKNOWN absorbing state.
        memory=eye[N].view(1,V,1).expand(b,V,V).clone()*keys.sum(0).view(1,1,V)
        def write(mat,idx,val,replace=True):
            k=keys[idx]; v=F.one_hot(val,V).float()
            prior=torch.bmm(mat,k[:,:,None]).squeeze(-1)
            if replace: return mat+torch.einsum('bi,bj->bij',v-prior,k)
            return .9*mat+torch.einsum('bi,bj->bij',v,k)
        for i in range(N):
            memory=write(memory,torch.full_like(query,i),vals[:,i],arm!='recency_y8')
        memory=write(memory,overwrite,new,arm!='recency_y8')
        if arm!='no_erase_y8': memory=write(memory,erase,torch.full_like(query,N),arm!='recency_y8')
        rows=torch.einsum('bij,kj->bki',memory,keys)
        rows=F.softmax(rows*self.sharpness.exp().clamp(max=30),dim=-1)
        rows=rows.clone(); rows[:,N,:]=eye[N]
        if arm=='shuffled_y8': rows=rows.roll(1,dims=0)
        edge_keys=eye.expand(b,V,V)
        cur=F.one_hot(query,V).float(); mask=torch.ones((b,V),device=dev,dtype=torch.bool)
        for _ in range(hops): cur,_,_=self.reader._step(cur,edge_keys,rows,mask)
        return cur.clamp_min(1e-7).log()

def run(block,arm,seed,steps,device,scale,log):
    if arm not in ARMS: raise ValueError(arm)
    model=MemoryReader(32 if scale else 16).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.005)
    def predict(prompts):
        outs=[]
        with torch.no_grad():
            for p in prompts:
                s=int(hashlib.sha256(str(p).encode()).hexdigest()[:8],16)
                w=worlds(s,1,2,device); outs.append(float(model(w,2,arm).argmax(-1).item()))
        return outs
    log.bind(model,predict)
    start=log.restore(model,opt)
    for t in range(start,steps):
        h=1+t%2; w=worlds(seed*100000+t,16,h,device)
        logits=model(w,h,arm); loss=F.nll_loss(logits,w[-1])
        opt.zero_grad(set_to_none=True); loss.backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if t%64==0 or t+1==steps: log(t+1,loss=float(loss.detach()),grad=float(grad))
        log.checkpoint(t+1,model,opt,extra={'cursor':t+1})
    model.eval(); cases=[]
    with torch.no_grad():
        for hops in (2,3):
            for i in range(1 if steps<=4 else 8):
                w=worlds(9000000+seed*1000+hops*100+i,16,hops,device)
                pred=model(w,hops,arm).argmax(-1).cpu().tolist()
                for j,(p,y) in enumerate(zip(pred,w[-1].cpu().tolist())):
                    cases.append({'id':f'{hops}-{i}-{j}','hops':hops,'prediction':p,'target':y,'score':int(p==y)})
    return {'primary':sum(c['score'] for c in cases)/len(cases),
            'two_hop_accuracy':sum(c['score'] for c in cases if c['hops']==2)/sum(c['hops']==2 for c in cases),
            'three_hop_accuracy':sum(c['score'] for c in cases if c['hops']==3)/sum(c['hops']==3 for c in cases),
            'parameters':sum(p.numel() for p in model.parameters()),
            'limits':'Synthetic graphs; donor is exact Y8B independent-head step in a minimal scaffold, not full Y8B executor; projective keys are learned and may lose orthogonality; controls are separately trained. Each graph has overwrite and erase; unknown is explicit.'},cases,model.state_dict()
