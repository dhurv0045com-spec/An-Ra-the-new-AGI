"""Multi-hop information acquisition under changing reliability. No label in text."""
import hashlib
import math
import torch
from torch import nn
from torch.nn import functional as F


def panel(seed,n,shift=False):
    rng=torch.Generator().manual_seed(seed)
    def draw(k):
        return torch.rand(n,k,generator=rng)
    # The sensor returns a binary guess only after purchasing both hops.
    p=.5+.48*draw(1)
    q=.5+.49*draw(1)
    coin=torch.arange(n)%5==0
    q[coin]=.5
    if shift:
        q[1::3]=.95
    previous=1.45-q if shift else q
    ages=torch.arange(64,0,-1)[None,:]
    reliability=q+(previous-q)*(ages/32).clamp(max=1)
    outcomes=draw(64)<reliability
    cost=.02+.52*draw(1)
    truth=(draw(1)<.5).long()
    a=(draw(1)>=p).long()^truth
    b=(draw(1)>=q).long()^truth
    return p.flatten(),q.flatten(),cost.flatten(),outcomes.float(),truth.flatten(),a.flatten(),b.flatten()


def encode(p,cost,history):
    # Fixed-width public character stream. Exposes a base rate, fee and history only.
    texts=['base=%03d fee=%03d history=%s'%(round(100*a),round(100*b),''.join('?' if v<0 else str(v) for v in row))
           for a,b,row in zip(p.tolist(),cost.tolist(),history.int().tolist())]
    return torch.tensor([list(s.encode()) for s in texts]),texts


class Rates(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(128,8)
        self.read=nn.Sequential(nn.Flatten(),nn.Linear(90*8,96),nn.GELU(),nn.Linear(96,3))
    def forward(self,x):
        return self.read(self.emb(F.pad(x,(0,90-x.size(1))))).sigmoid()


def run(block,arm,seed,steps,device,scale,log):
    m=Rates().to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    def predict(prompts):
        x=torch.tensor([list(str(s).encode('ascii','replace')[:90].ljust(90)) for s in prompts])
        with torch.no_grad():
            return m(x.to(device))[:,0].tolist()
    log.bind(m,predict)
    start=log.restore(m,opt)
    for t in range(start,steps):
        p,q,c,h,y,a,b=panel(seed*100000+t,16,bool(t%2))
        h[:,:-(6,16,64)[t%3]]=-1
        x,_=encode(p,c,h)
        # Outcomes supply noisy supervision. Price is a parsing target.
        target=torch.stack([(a==y).float(),(b==y).float(),c],1).to(device)
        pred=m(x.to(device))
        loss=F.binary_cross_entropy(pred[:,:2],target[:,:2])+4*F.mse_loss(pred[:,2],target[:,2])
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
        for shift in (False,True):
            p,q,c,h,y,a,b=panel(7000000+seed*10+int(shift),32 if steps<=4 else 512,shift)
            for n in (6,16,64):
                # A separate finite calibration bank. Only the last n trials are visible.
                hist=h[:,-n:]
                cut=h.clone()
                cut[:,:-n]=-1
                pp,qq,fee=m(encode(p,c,cut)[0].to(device)).cpu().T
                emp=hist.mean(1)
                if arm=='window':
                    estimated=hist[:,-min(n,8):].mean(1)
                elif arm=='lcb':
                    estimated=emp-math.sqrt(math.log(20)/(2*n))
                elif arm=='plugin':
                    estimated=emp
                elif arm=='pooled':
                    estimated=(emp*n+qq*8)/(n+8)
                else:
                    estimated=qq
                # Deliberately compare a one-hop policy to a two-hop plan.
                buy=estimated-pp>fee
                if arm=='myopic':
                    buy=torch.zeros_like(buy)
                elif arm=='blind':
                    buy=torch.ones_like(buy)
                elif arm=='oracle':
                    buy=q-p>c
                optimal=q-p>c
                answer=torch.where(buy,b,a)
                utility=(answer==y).float()-buy.float()*c
                for i in range(len(y)):
                    cases.append(dict(id=f'{int(shift)}-{n}-{i}',world=f'{int(shift)}-{i}',
                        shift=shift,n=n,history=hist[i].int().tolist(),base=float(p[i]),quality=float(q[i]),
                        price=float(c[i]),parsed_price=float(fee[i]),prior_estimate=float(pp[i]),
                        estimate=float(estimated[i]),prediction=int(buy[i]),target=int(optimal[i]),
                        score=int(buy[i]==optimal[i]),first_answer=int(a[i]),observation=int(b[i]) if buy[i] else None,
                        answer=int(answer[i]),gold=int(y[i]),utility=float(utility[i]),
                        regret=float(abs(q[i]-p[i]-c[i]))*int(buy[i]!=optimal[i])))
    metrics={name:sum(z[key] for z in cases)/len(cases) for name,key in
             [('primary','score'),('utility','utility'),('regret','regret')]}
    return metrics,cases,m.state_dict()
