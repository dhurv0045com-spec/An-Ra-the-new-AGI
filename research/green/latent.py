"""Autonomous terminal prediction under length and operator edits."""
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from anra.core.hexcore_state import ResidualCompetenceRouter, LatentInternalizedCDCE
from training.hexcore_muon import build_independent_optimizer
from memory_screen import _blocks, _encode


def worlds(seed,n,length):
    g=torch.Generator().manual_seed(seed)
    x=torch.randint(4,(n,length+1),generator=g)
    x[:,0]=torch.randint(6,(n,),generator=g)
    return x


def oracle(x):
    s=x[:,0]
    path=[]
    for op in x[:,1:].T:
        s=torch.stack([(s+1)%6,(s+3)%6,5-s,(2*s+1)%6],1).gather(1,op[:,None]).flatten()
        path.append(s)
    return torch.stack(path,1)


class Learner(nn.Module):
    def __init__(self,scale,steps):
        super().__init__()
        d,self.blocks=_blocks(scale,steps)
        self.tokens=nn.Embedding(10,d)
        self.head=nn.Linear(d,6)
        self.executor=LatentInternalizedCDCE(d,6,4,6)
        self.router=ResidualCompetenceRouter(d)

    def forward(self,x,off=False,shuffle=False,probes=False):
        z=self.tokens(torch.cat([x[:,:1],6+x[:,1:]],1))
        h=_encode(self.blocks,z)
        # Context sees only the start symbol. No step labels reach inference.
        state=self.executor(h[:,0],h[:,1:],return_latent_probes=probes)
        delta=state['terminal_logits']
        if shuffle:
            delta=delta.roll(1,0)
        lang=self.head(h[:,-1])
        logits,alpha=self.router(h[:,-1],lang,delta,disable_state_transport=off)
        return logits,lang,delta,alpha,state


def run(block,arm,seed,steps,device,scale,log):
    m=Learner(scale,steps).to(device)
    opt,receipt=build_independent_optimizer(m,optimizer_kind='muon_v3' if arm=='muon' else 'adamw')
    def predict(prompts):
        x=torch.cat([worlds(int(hashlib.sha256(str(p).encode()).hexdigest()[:8],16),1,4) for p in prompts])
        with torch.no_grad():
            return m(x.to(device),off=arm=='language')[0].argmax(1).float().tolist()
    log.bind(m,predict)
    start=log.restore(m,opt)
    for t in range(start,steps):
        x=worlds(100000*seed+t,16,(3,4,5,6)[t%4])
        path=oracle(x).to(device)
        y=path[:,-1]
        logits,l,d,a,out=m(x.to(device),off=arm=='language',probes=True)
        loss=F.cross_entropy(logits,y)
        if arm!='language':
            aux,_=m.router.residual_competence_loss(l,d,a,y)
            probe,_=m.executor.internalization_loss(out,y,latent_step_targets=path if arm=='trace' else None)
            loss=loss+.25*aux+.5*probe
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if t%64==0 or t+1==steps:
            log(t+1,loss=loss.item(),grad=norm.item(),gate=a.detach().mean().item())
        log.checkpoint(t+1,m,opt)
    m.eval()
    cases=[]
    with torch.no_grad():
        for length in (8,16,32):
            for i in range(1 if steps<=4 else 8):
                x=worlds(9000000+seed*10000+length*100+i,16,length)
                b=x.clone()
                b[:,-1]=(b[:,-1]+1)%4
                both=torch.cat([x,b])
                y=oracle(both)[:,-1].reshape(2,-1).T
                z=both.to(device)
                preds=[]
                for off,sham in ((False,False),(True,False),(False,True)):
                    logits=m(z,off=off or arm=='language',shuffle=sham)[0]
                    assert torch.isfinite(logits).all()
                    preds.append(logits.argmax(-1).cpu().reshape(2,-1).T)
                for k in range(len(x)):
                    target=y[k].tolist()
                    pred,off,sham=[v[k].tolist() for v in preds]
                    cases.append(dict(id=f'{length}-{i}-{k}',tokens=x[k].tolist(),edited=b[k].tolist(),
                        prediction=pred,target=target,off=off,shuffled=sham,score=int(pred==target)))
    metrics={name:sum(c[field]==c['target'] for c in cases)/len(cases)
             for name,field in [('primary','prediction'),('off','off'),('sham','shuffled')]}
    metrics['changed_targets']=sum(c['target'][0]!=c['target'][1] for c in cases)
    metrics['optimizer']=receipt
    return metrics,cases,m.state_dict()
