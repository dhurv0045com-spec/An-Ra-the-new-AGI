"""Train a byte event classifier and differentiable stack/heap over held-out edits."""
import hashlib,random
import torch
from torch import nn
from torch.nn import functional as F


def batch(seed,n,depth,test=False):
    rng=random.Random(seed)
    result=[]
    for i in range(n):
        stack=[]; heap={}; events=[]
        for j in range(depth):
            action=rng.randrange(4)
            if j==0 or (action==1 and not stack): action=0
            k=rng.randrange(4); v=rng.randrange(6)
            if action==0: stack.append(v)
            if action==1: stack.pop()
            if action==2: heap[k]=v
            if action==3: heap.pop(k,None)
            events.append((action,k,v))
        query=rng.randrange(4)
        if i%2==0:
            answer=stack[-1] if stack else 6
        else:
            answer=heap.get(query,6)
        result.append((events,query,i%2,answer))
    return result


def text(rows):
    raw=[]
    for events,_,_,_ in rows:
        raw.append([list(f'{("push","pop ","save","drop")[a]} {k} {v}'.encode()) for a,k,v in events])
    return torch.tensor(raw)


class Store(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(128,12)
        self.read=nn.Sequential(nn.Flatten(2),nn.Linear(96,64),nn.GELU(),nn.Linear(64,14))
        self.gru=nn.GRU(14,64,batch_first=True)
        self.output=nn.Linear(64+5,7)

    def forward(self,b,query,kind,arm):
        code=self.read(self.emb(b))
        actions,keys,values=code.split([4,4,6],-1)
        if arm=='recurrent':
            h=self.gru(code)[1][0]
            return self.output(torch.cat([h,F.one_hot(query,4).float(),kind[:,None].float()],1)),code
        a,k,v=[z.softmax(-1) for z in (actions,keys,values)]
        null=F.one_hot(torch.full_like(query,6),7).float()
        stack=null[:,None].expand(-1,b.size(1)+1,-1)
        heap=null[:,None].expand(-1,4,-1)
        for j in range(b.size(1)):
            push,pop,save,drop=a[:,j].split(1,1)
            val=F.pad(v[:,j],(0,1))
            up=torch.cat([val[:,None],stack[:,:-1]],1)
            down=torch.cat([stack[:,1:],null[:,None]],1)
            if arm=='no_pop':
                pop=pop*0
            stack=stack+push[:,:,None]*(up-stack)+pop[:,:,None]*(down-stack)
            if arm=='no_delete':
                drop=drop*0
            key=k[:,j,:,None]
            if arm=='shuffled':
                key=key.roll(1,0)
            heap=heap+key*(save[:,:,None]*(val[:,None]-heap)+drop[:,:,None]*(null[:,None]-heap))
        read=heap[torch.arange(len(b),device=b.device),query]
        return torch.where(kind[:,None].bool(),read,stack[:,0]).clamp_min(1e-9).log(),code


def run(block,arm,seed,steps,device,scale,log):
    m=Store().to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=.004)
    def infer(rows):
        q,k,y=torch.tensor([r[1:] for r in rows],device=device).T
        scores,code=m(text(rows).to(device),q,k,arm)
        return scores,code,y
    def predict(prompts):
        rows=[batch(int(hashlib.sha256(str(p).encode()).hexdigest()[:8],16),1,4)[0] for p in prompts]
        with torch.no_grad():
            return infer(rows)[0].argmax(1).float().tolist()
    log.bind(m,predict)
    start=log.restore(m,opt)
    for t in range(start,steps):
        rows=batch(seed*100000+t,16,4+t%5)
        z,code,y=infer(rows)
        loss=F.cross_entropy(z,y)
        if arm!='terminal':
            truth=torch.tensor([r[0] for r in rows],device=device)
            for col,res in enumerate(code.split([4,4,6],-1)):
                loss=loss+.2*F.cross_entropy(res.flatten(0,1),truth[:,:,col].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if t%64==0 or t+1==steps:
            log(t+1,loss=loss.item())
        log.checkpoint(t+1,m,opt)
    m.eval()
    cases=[]
    with torch.no_grad():
        for depth in (12,32,64):
            rows=batch(8500000+seed*100+depth,16 if steps<=4 else 128,depth,True)
            # Change the final instruction only. Push a known different value
            # or toggle the queried binding between a live value and absence.
            twins=[]
            for events,k,kind,y in rows:
                tail=(0,k,(y+1)%6) if not kind else ((2,k,3) if y==6 else (3,k,0))
                target=tail[2] if tail[0]!=3 else 6
                twins.append((events[:-1]+[tail],k,kind,target))
            p=infer(rows)[0].argmax(1).tolist()
            e=infer(twins)[0].argmax(1).tolist()
            for i,r in enumerate(rows):
                target=[r[3],twins[i][3]]
                pred=[p[i],e[i]]
                cases.append(dict(id=f'{depth}-{i}',depth=depth,kind=('stack','heap')[r[2]],
                    events=r[0],query=r[1],edit=twins[i][0][-1],target=target,prediction=pred,score=int(pred==target)))
    return dict(primary=sum(c['score'] for c in cases)/len(cases)),cases,m.state_dict()
