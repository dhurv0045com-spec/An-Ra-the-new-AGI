"""M10/11/18/20. Unknown operator recognition with priced symmetry-breaking probes."""
import hashlib,math
import torch
from torch import nn
from torch.nn import functional as F

# Two transpositions collide spectrally. A Jordan block and identity collide even
# with all power traces, but the rank of T-I distinguishes their minimal polynomials.
OPS=torch.eye(4).repeat(6,1,1)
OPS[1,0,1]=1.
OPS[2]=OPS[2,[1,0,2,3]]
OPS[3]=OPS[3,[0,1,3,2]]
OPS[4]=OPS[4,[1,2,3,0]]
OPS[5]=OPS[5,[0,0,1,1]]
NAMES=('stay','shear','swap-left','swap-right','rotate','fold')


def cases(seed,n,condition,noise,cycle=False):
    g=torch.Generator().manual_seed(seed)
    idx=torch.randint(6,(n,),generator=g)
    q=torch.linalg.qr(torch.randn(n,6,6,generator=g)).Q
    shear=torch.eye(6)
    shear[0,1]=(condition-1)/math.sqrt(condition)
    E=q@shear
    op=torch.zeros(n,6,6)
    op[:,:4,:4]=OPS[idx]
    if cycle:
        op[:,4:,4:]=torch.tensor([[0.,1.],[1.,0.]])
    observed=E@op@torch.linalg.inv(E)+noise*torch.randn(n,6,6,generator=g)
    tr=torch.stack([observed.matrix_power(k).diagonal(dim1=1,dim2=2).sum(1) for k in range(1,5)],1)
    sv=torch.linalg.svdvals(observed-torch.eye(6))
    # The externally named input basis is supplied only for a purchased anchor.
    # Its answer is the public response to that single probe, not a class label.
    answers=OPS[idx]+noise*torch.randn(n,4,4,generator=g)
    return idx,tr,sv,answers,torch.randint(4,(n,),generator=g)


class Identifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(10,64),nn.GELU(),nn.Linear(64,6))
    def forward(self,x):
        return self.net(x)


def choose(model,data,arm,device):
    idx,tr,sv,answers,rand=data
    prior=model(torch.cat([tr,sv if arm!='trace' else torch.zeros_like(sv)],1).to(device))
    if arm in ('trace','zero_anchor'):
        return prior,torch.full_like(idx,-1)
    # Minimize the probability that two plausible operators return the same vector.
    p=prior.detach().cpu().softmax(-1)
    diff=(OPS[:,None]-OPS[None,:]).square().sum(2).gt(.01).float()
    gains=torch.einsum('ni,nj,ijk->nk',p,p,diff)
    probe=rand if arm=='random_anchor' else gains.argmax(1)
    out=answers[torch.arange(len(idx)),:,probe]
    if arm=='sham_anchor':
        out=out.roll(1,0)
    distance=(OPS[:,:,probe].permute(2,0,1)-out[:,None]).square().sum(2)
    return prior-6*distance.to(device),probe


def run(block,arm,seed,steps,device,scale,log):
    model=Identifier().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.005)
    def predict(prompts):
        index=[int(hashlib.sha256(str(p).encode()).hexdigest()[:8],16)%6 for p in prompts]
        a=OPS[index]
        tr=torch.stack([a.matrix_power(k).diagonal(dim1=1,dim2=2).sum(1) for k in range(1,5)],1)
        padded=F.pad(a,(0,2,0,2))
        sv=torch.linalg.svdvals(padded-torch.eye(6))
        with torch.no_grad():
            return model(torch.cat([tr,sv],1).to(device)).argmax(1).float().tolist()
    log.bind(model,predict)
    start=log.restore(model,opt)
    for t in range(start,steps):
        data=cases(seed*100000+t,16,1+t%3,.002)
        logits,_=choose(model,data,'trace' if arm=='trace' else 'zero_anchor',device)
        loss=F.cross_entropy(logits,data[0].to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if t%64==0 or t+1==steps:
            log(t+1,loss=loss.item())
        log.checkpoint(t+1,model,opt)
    model.eval()
    rows=[]
    with torch.no_grad():
        # A fixed development rule learned on independent calibration draws.
        # Bound for paired net gain in [-1,1] with a constant probe fee.
        cal=cases(8100000+seed,256,4,.005)
        before=choose(model,cal,'zero_anchor',device)[0].argmax(1).cpu()
        after=choose(model,cal,'active',device)[0].argmax(1).cpu()
        gain=float(((after==cal[0]).float()-(before==cal[0]).float()).mean())-.025
        bound=gain-math.sqrt(2*math.log(20)/len(before))
        path=('active' if bound>0 else 'zero_anchor') if arm=='gated' else arm
        for k,(condition,noise,cycle) in enumerate([(1,0.,False),(10,.01,False),(10,.01,True)]):
            data=cases(9100000+seed*100+k,24 if steps<=4 else 256,condition,noise,cycle)
            logits,probe=choose(model,data,path,device)
            for i,(p,y,a) in enumerate(zip(logits.argmax(1).tolist(),data[0].tolist(),probe.tolist())):
                rows.append(dict(id=f'{k}-{i}',condition=condition,noise=noise,cycle=cycle,
                    target=y,prediction=p,score=int(p==y),operator=NAMES[y],anchor=a,
                    utility=int(p==y)-.025*(a>=0),trace=data[1][i].tolist()))
    return dict(primary=sum(c['score'] for c in rows)/len(rows),utility=sum(c['utility'] for c in rows)/len(rows),
                calibration_gain=gain,lower_bound=bound,selected=path),rows,model.state_dict()
