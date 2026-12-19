"""Joint Magneto P1 through P4. Domain-coded online binding and execution.
Training labels are terminal answers, the retrieved binding, and purchase value.
No operator matrix, correct step trace, or single-step example enters the learner.
"""
import hashlib
import torch
from torch import nn
from torch.nn import functional as F

TABLE = torch.tensor([[1,0,2,3],[0,2,3,1],[0,1,0,1]])
KEYS=6


def sample(seed,n,length,domain,condition,noise):
    g=torch.Generator().manual_seed(seed)
    row=torch.arange(n)
    q=torch.randint(KEYS,(n,),generator=g)
    other=(q+torch.randint(1,KEYS,(n,),generator=g))%KEYS
    values=torch.randint(4,(n,4),generator=g)
    values[:,2]=(values[:,0]+torch.randint(1,4,(n,),generator=g))%4
    # Interleave an independent distractor and an unrelated erasure.
    keys=torch.stack([q,other,q,other],1)
    values[:,3]=4
    erase=row%4==0
    values[erase,2]=4
    start=values[:,2].clone()
    hidden=torch.randint(4,(n,),generator=g)
    start[erase]=hidden[erase]
    inputs=torch.cat([values,hidden[:,None]],1)
    base=torch.eye(5)[inputs]
    shear=torch.eye(5)
    shear[1,0]=(condition-1)/condition**.5
    E=torch.cat([shear,torch.zeros(5,7)],1)
    view=base@E+noise*torch.randn(n,5,12,generator=g)
    decoded=view[:,:,:5]@torch.linalg.inv(shear)
    ops=torch.randint(3,(n,length),generator=g)
    # Keep a reversible stratum at every depth to expose collapse into a constant.
    ops[::2]%=2
    y=start.clone()
    for op in ops.T:
        y=TABLE[op,y]
    cost=torch.tensor([.02,.30,.75,1.05])[torch.randint(4,(n,),generator=g)]
    return dict(original=values[:,0],keys=keys,query=q,decoded=decoded,raw=view[:,:,:5],binding=values[:,2],
                program=(ops+domain)%3,domain=torch.full((n,),domain),cost=cost,
                target=y,start=start,extra=other,erase=erase)


class Kernel(nn.Module):
    def __init__(self,scale,smoke):
        super().__init__()
        width,depth=(32,1) if smoke or scale=='compact' else ((416,10) if scale=='S20' else (640,10))
        self.key=nn.Embedding(KEYS,16)
        self.value=nn.Linear(5,5)
        self.reader=nn.Sequential(nn.Linear(5,32),nn.GELU(),nn.Linear(32,5))
        self.code=nn.Embedding(3,width)
        self.domain=nn.Embedding(4,width)
        self.layers=nn.Sequential(*[nn.TransformerEncoderLayer(width,8,4*width,
            dropout=0.,activation='gelu',batch_first=True,norm_first=True) for _ in range(depth)])
        self.out=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,16))
        self.down=nn.Parameter(torch.randn(4,width,8)*.02)
        self.up=nn.Parameter(torch.zeros(4,8,16))
        self.price=nn.Sequential(nn.Linear(7,32),nn.GELU(),nn.Linear(32,1))
        self.register_buffer('active',torch.zeros(4))
        self.register_buffer('seen',torch.zeros(4))

    def forward(self,x,arm,force=None):
        b=len(x['query'])
        values=self.value(x['raw' if arm=='no_whitening' else 'decoded'])
        k=F.normalize(self.key(x['keys']),dim=-1)
        memory=values.new_zeros(b,16,5)
        for i in range(4):
            key=k[:,i:i+1]
            old=key@memory
            val=values[:,i:i+1]
            if arm=='ignore_erase':
                val=torch.where((x['decoded'][:,i:i+1,4:5]>.5),old,val)
            memory=memory+key.transpose(1,2)@(val if arm=='additive' else val-old)
        q=F.normalize(self.key(x['query']),dim=-1)
        if arm=='wrong_key' or force=='wrong_key':
            q=F.normalize(self.key(x['extra']),dim=-1)
        binding=self.reader((q[:,None]@memory).squeeze(1))
        obs=self.reader(values[:,4])
        d=x['domain']
        # Execute a learned domain dictionary. No operation identity labels.
        h=self.layers(self.code.weight[None]+self.domain.weight[:,None])
        raw=self.out(h)
        if arm!='fixed':
            raw=raw+self.active[:,None,None]*((h@self.down)@self.up)
        bank=raw.reshape(4,3,4,4).softmax(-1)
        if arm=='snap' and not self.training:
            bank=F.one_hot(bank.argmax(-1),4).float()
        program=x['program']
        if arm=='scramble' or force=='scramble':
            program=(program+1)%3
        mat=bank[d[:,None],program]
        while mat.shape[1]>1:
            mat=mat[:,::2]@mat[:,1::2]
        a=binding[:,:4].softmax(-1)
        p=(a[:,None]@mat[:,0]).squeeze(1)
        r=(obs[:,:4].softmax(-1)[:,None]@mat[:,0]).squeeze(1)
        feat=torch.cat([binding.detach().softmax(-1),p.detach().amax(1,keepdim=True),
                        x['cost'][:,None]],1)
        gain=self.price(feat).flatten()
        buy=gain>x['cost']
        if arm=='never_buy' or force=='never_buy':
            buy=torch.zeros_like(buy)
        if arm=='always_buy':
            buy=torch.ones_like(buy)
        # The purchased observation is never an input to the policy.
        decision=torch.where(buy[:,None],r,p)
        return decision,binding,p,r,gain,buy,bank


def move(x,device):
    return {k:v.to(device) for k,v in x.items()}


def run(block,arm,seed,steps,device,scale,log):
    smoke=steps<=4
    m=Kernel(scale,smoke).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=.002 if scale=='compact' or smoke else .0003,weight_decay=0.)
    def predict(prompts):
        examples=[sample(int(hashlib.sha256(str(p).encode()).hexdigest()[:8],16),2,4,0,1,0) for p in prompts]
        with torch.no_grad():
            x={k:torch.cat([e[k][1:] for e in examples]) for k in examples[0]}
            return m(move(x,device),arm)[0].argmax(1).float().tolist()
    log.bind(m,predict)
    start=log.restore(m,opt)
    for t in range(start,steps):
        stage=min(3,t*4//steps)
        d=stage if smoke or t%4!=3 or stage==0 or arm=='no_replay' else (t//4)%stage
        if t%(steps//4)==0 and arm!='fixed':
            with torch.no_grad():
                m.active[stage]=1
        x=move(sample(seed*100000+t,16,(2,4,8)[t%3],d,
                      (1,2,5,10)[(t//3)%4],.01 if t%2 else .0),device)
        m.seen[d]+=16
        _,bind,p,r,gain,_,_=m(x,arm)
        y=x['target']
        idx=torch.arange(len(y),device=device)
        advantage=((r.argmax(1)==y).float()-(p.argmax(1)==y).float()).detach()
        train=torch.where(x['erase'],r[idx,y],p[idx,y])
        loss=-train.clamp_min(1e-10).log().mean()+F.cross_entropy(bind,x['binding'])
        loss=loss+F.mse_loss(gain,advantage)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if t%64==0 or t+1==steps:
            log(t+1,loss=loss.item(),grad=norm.item(),domain=d,active=int(m.active.sum()))
        log.checkpoint(t+1,m,opt)
    cases=[]
    m.eval()
    with torch.no_grad():
        for domain in range(4):
            for length in (2,16,64):
                for condition,noise in ((1,0.),(10,.025)):
                    n=8 if smoke else 64
                    s=60000000+seed*10000+domain*100+length
                    x=sample(s,n,length,domain,condition,noise)
                    w=move(x,device)
                    z,bind,p,r,gain,buy,bank=m(w,arm)
                    assert torch.isfinite(z).all()
                    pred=z.argmax(1).tolist()
                    own=bind.argmax(1).tolist()
                    controls=[m(w,arm,c)[0].argmax(1).tolist() for c in ('wrong_key','scramble','never_buy')]
                    cheap=m(dict(w,cost=torch.full_like(w['cost'],.02)),arm)[5].tolist()
                    dear=m(dict(w,cost=torch.full_like(w['cost'],1.05)),arm)[5].tolist()
                    # Same holdings and query, only the last relevant write changes.
                    cf={k:v.clone() for k,v in x.items()}
                    cf['decoded'][:,2]=cf['decoded'][:,0]
                    cf['raw'][:,2]=cf['raw'][:,0]
                    changed=m(move(cf,device),arm)[0].argmax(1).tolist()
                    target2=x['original'].clone()
                    for op in ((x['program']-domain)%3).T:
                        target2=TABLE[op,target2]
                    paid=buy.tolist()
                    for i in range(n):
                        target=int(x['target'][i])
                        cost=float(x['cost'][i])
                        ok=int(pred[i]==target)
                        cases.append(dict(id=f'{domain}/{length}/{condition}/{i}',domain=domain,reversible=i%2==0,
                            length=length,condition=condition,noise=noise,world=f'{s}-{i}',program=x['program'][i].tolist(),
                            start=int(x['start'][i]),original=int(x['original'][i]),target=target,prediction=pred[i],score=ok,
                            observed_binding=own[i],binding=int(x['binding'][i]),erase=bool(x['erase'][i]),
                            paid=paid[i],cost=cost,utility=ok-paid[i]*cost,cheap=cheap[i],expensive=dear[i],
                            forced_observation=int(r[i].argmax()),wrong_key=controls[0][i],
                            scrambled=controls[1][i],no_purchase=controls[2][i],edited=changed[i],
                            edited_target=int(target2[i])))
    def mean(fn,subset=cases):
        return sum(fn(c) for c in subset)/len(subset)
    metrics=dict(primary=mean(lambda c:c['score']),utility=mean(lambda c:c['utility']),
        joint_edit=mean(lambda c:c['score'] and c['edited']==c['edited_target']),
        price_flip=mean(lambda c:c['cheap']!=c['expensive']),
        domain_examples=m.seen.tolist(),active_adapters=int(m.active.sum()),
        parameter_bits=sum(p.numel()*p.element_size()*8 for p in m.parameters()),
        working_memory_bits=16*5*32,program_bits_at_64=128)
    for k in ('wrong_key','scrambled','no_purchase','forced_observation'):
        metrics[k]=mean(lambda c:c[k]==c['target'])
    for erase in (True,False):
        metrics['erasure' if erase else 'overwrite']=mean(lambda c:c['binding']==c['observed_binding'],
                                                        [c for c in cases if c['erase']==erase])
    return metrics,cases,m.state_dict()
