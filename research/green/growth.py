"""Learned sequential adapters under matched capacity and replay budgets.

Synthetic supervised tasks; oracle task IDs and a regenerable fixed replay bank.
"""
import hashlib
import math
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ('finetune','replay','protected','growth','growth_replay','waterfill','random_growth','gated_growth')
D=8
TASKS=8

class Learner(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.trunk=nn.Linear(D,width)
        self.head=nn.Parameter(torch.zeros(TASKS,width))
        self.bias=nn.Parameter(torch.zeros(TASKS))
        mask=torch.zeros(TASKS,width); mask[:,:2]=1
        self.register_buffer('mask',mask)
        self.register_buffer('active',torch.tensor(2,dtype=torch.long))
    def forward(self,x,task):
        h=torch.tanh(self.trunk(x))
        return (h*self.head[task]*self.mask[task]).sum(-1)+self.bias[task]

def batch(seed,task,n,split,device):
    g=torch.Generator().manual_seed(seed*1000003+task*10007+split)
    x=torch.randn(n,D,generator=g)
    # Six tasks share two directions, last two introduce distinct directions.
    w=torch.zeros(D); w[task%2 if task<6 else task-4]=1
    if split>=900000: x=x*1.3+0.25
    y=((x@w)>0).long()
    return x.to(device),y.to(device)

def run(block,arm,seed,steps,device,scale,log):
    if arm not in ARMS: raise ValueError('unknown growth arm: '+str(arm))
    width=8 if scale else 6
    m=Learner(width).to(device)
    opt=torch.optim.Adam(m.parameters(),lr=.01)
    def predict(prompts):
        values=[]
        with torch.no_grad():
            for p in prompts:
                s=int(hashlib.sha256(str(p).encode()).hexdigest()[:8],16)
                x,_=batch(s,0,1,999,device)
                values.append(float((m(x,torch.zeros(1,dtype=torch.long,device=device))>0).item()))
        return values
    log.bind(m,predict)
    start=log.restore(m,opt)
    extra=getattr(log,'extra',{}) or {}
    expansions=int(extra.get('expansions',0)); max_jump=float(extra.get('max_jump',0.0))
    current=int(extra.get('current',-1))
    boundary_acc=dict(extra.get('boundary_acc',{}))
    max_pre=float(extra.get('max_pre',0.0)); max_post=float(extra.get('max_post',0.0))
    protected=arm in ('protected','growth','growth_replay','waterfill','random_growth','gated_growth')
    expanding=arm in ('growth','growth_replay','waterfill','random_growth','gated_growth')
    for t in range(start,steps):
        task=min(TASKS-1,t*TASKS//max(1,steps))
        if task!=current:
            if current>=0:
                bx,by=batch(seed,current,32,850000+current,device)
                bi=torch.full((32,),current,device=device,dtype=torch.long)
                with torch.no_grad(): boundary_acc[str(current)]=float(((m(bx,bi)>0).long()==by).float().mean())
            current=task
            # All arms see the same task boundary. Growth activates preallocated,
            # zero-readout channels, preserving old outputs at the boundary.
            if expanding and task>0 and int(m.active)<width:
                grow=(task in (2,4,6))
                if arm=='random_growth': grow=task in (1,3,5)
                if arm=='waterfill': grow=task in (4,6,7)
                if arm=='gated_growth':
                    # Fresh validation loss triggers growth above a conservative threshold;
                    # this is not a candidate-versus-control promotion test.
                    vx,vy=batch(seed,task,64,700000+task,device)
                    with torch.no_grad(): err=float(((m(vx,torch.full((64,),task,device=device,dtype=torch.long))>0).long()!=vy).float().mean())
                    grow=err > 0.5+math.sqrt(2*math.log(40)/64)
                if grow:
                    idx=int(m.active)
                    vx,_=batch(seed,0,16,800001,device)
                    ids=torch.zeros(16,dtype=torch.long,device=device)
                    with torch.no_grad():
                        before=m(vx,ids).clone(); m.active.add_(1); m.mask[task:,idx]=1
                        max_jump=max(max_jump,float((before-m(vx,ids)).abs().max()))
                    expansions+=1
        x,y=batch(seed,task,16,1000+t,device)
        ids=torch.full((len(x),),task,device=device,dtype=torch.long)
        if arm in ('replay','growth_replay','waterfill') and task:
            # Fixed bank of 16 per prior task; waterfill selects the currently
            # worst old task on its separate validation batch.
            if arm=='waterfill':
                losses=[]
                with torch.no_grad():
                    for old in range(task):
                        xx,yy=batch(seed,old,16,500000+old,device)
                        ii=torch.full((16,),old,device=device,dtype=torch.long)
                        losses.append(float(F.binary_cross_entropy_with_logits(m(xx,ii),yy.float())))
                old=max(range(task),key=losses.__getitem__)
            else: old=t%task
            rx,ry=batch(seed,old,16,400000+old,device)
            x=torch.cat((x,rx)); y=torch.cat((y,ry)); ids=torch.cat((ids,torch.full((16,),old,device=device,dtype=torch.long)))
        if len(x)>16:
            x,y,ids=[torch.cat([z[:12],z[16:20]]) for z in (x,y,ids)]
        loss=F.binary_cross_entropy_with_logits(m(x,ids),y.float())
        opt.zero_grad(set_to_none=True); loss.backward()
        if protected and task>0:
            # Protect already-active trunk channels after Adam preconditioning
            # by restoring their weights after the update, including weight decay.
            frozen=min(2,int(m.active))
            oldw=m.trunk.weight[:frozen].detach().clone(); oldb=m.trunk.bias[:frozen].detach().clone()
        norm=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if protected and task>0:
            with torch.no_grad():
                max_pre=max(max_pre,float((m.trunk.weight[:frozen]-oldw).abs().max()),float((m.trunk.bias[:frozen]-oldb).abs().max()))
                m.trunk.weight[:frozen].copy_(oldw); m.trunk.bias[:frozen].copy_(oldb)
                max_post=max(max_post,float((m.trunk.weight[:frozen]-oldw).abs().max()),float((m.trunk.bias[:frozen]-oldb).abs().max()))
        if t%64==0 or t+1==steps: log(t+1,loss=float(loss.detach()),grad=float(norm),active=int(m.active))
        log.checkpoint(t+1,m,opt,extra={'expansions':expansions,'max_jump':max_jump,'current':current,'boundary_acc':boundary_acc,'max_pre':max_pre,'max_post':max_post})
    m.eval(); cases=[]
    with torch.no_grad():
        for task in range(TASKS):
            x,y=batch(seed,task,16 if steps<=4 else 64,900000+task,device)
            ids=torch.full((len(x),),task,device=device,dtype=torch.long)
            pred=(m(x,ids)>0).long().cpu().tolist()
            for i,(p,v) in enumerate(zip(pred,y.cpu().tolist())):
                cases.append({'id':f'{task}-{i}','task':task,'prediction':p,'target':v,'score':int(p==v)})
    acc=lambda cs: sum(c['score'] for c in cs)/len(cs)
    forgetting={}
    with torch.no_grad():
        for key,base in boundary_acc.items():
            tid=int(key); xx,yy=batch(seed,tid,32,850000+tid,device)
            ii=torch.full((32,),tid,device=device,dtype=torch.long)
            forgetting[key]=base-float(((m(xx,ii)>0).long()==yy).float().mean())
    metrics={'primary':acc(cases),'old_accuracy':acc([c for c in cases if c['task']<6]),
             'novel_accuracy':acc([c for c in cases if c['task']>=6]),'expansions':expansions,
             'active_channels':int(m.active),'max_growth_jump':max_jump,
             'boundary_accuracy':boundary_acc,'boundary_forgetting':forgetting,
             'protected_trunk_max_pre_restore_drift':max_pre,'protected_trunk_max_post_restore_drift':max_post,
             'parameters_allocated':sum(p.numel() for p in m.parameters()),
             'replay_bank_samples':16*7 if arm in ('replay','growth_replay','waterfill') else 0,
             'training_examples':steps*16,
             'limits':'One shared trunk layer, not a multilayer transformer; only its first two channels are protected, heads remain trainable. Oracle task IDs; preallocated width, not physical expansion; regenerated synthetic replay bank; finite shifted held-out samples. Waterfill is validation-loss prioritization, not an optimal allocation proof; the growth trigger is not a candidate-versus-control promotion gate.'}
    return metrics,cases,m.state_dict()
