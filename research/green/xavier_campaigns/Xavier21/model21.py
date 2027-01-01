"""Structured readouts for tagged synthetic worlds. No oracle labels used at inference."""
import torch
from torch import nn
from torch.nn import functional as F
from tasks19 import DOMAINS, category, OLD, NEW, world
from model20 import Xavier20, actions, sample, schedule, metrics

BATCH = 48
BUDGET = {"full": (23000,11500,11000), "pilot": (400,320,160), "smoke": (20,20,20)}


def milestones(mode):
    a,b,c = BUDGET[mode]
    return [a,a+b,2*a+b,2*(a+b),2*(a+b)+c]


def lesson(step, mode):
    a,b,c = BUDGET[mode]
    cycle, pos = divmod(step,a+b)
    if cycle < 2 and pos < a:
        return OLD[pos % len(OLD)], True
    mixed = step-2*(a+b) if cycle >= 2 else pos-a
    return schedule("uniform",mixed,None), False


def execute(start, ops):
    # Data generator only, including counterfactual targets.
    for op in ops.unbind(1):
        start = torch.stack([start+1,start-1,2*start,15-start],1).gather(1,op[:,None])[:,0]%16
    return category(start)


def examples(task, visit, seed, earlier, recipe, device="cuda"):
    if recipe == "uniform":
        return sample(task,visit,seed,BATCH,earlier)
    key = seed*10**9 + (0 if earlier else 10**8) + DOMAINS.index(task)*10**6 + visit
    if task == "graph":
        return world(task,key,BATCH,device,depth=(1,2,1,2,1,3)[visit%6])
    if task == "language":
        depth = (1,2,1,3,2,5)[visit%6]
        x,_ = world(task,key,BATCH,"cpu",depth=depth)
        start = x[:,0,:16].argmax(1)
        ops = x[:,1:depth+1,16:20].argmax(-1)
        if depth > 1:
            start = start%15
            for i in range(1,depth):
                ops[:,i].masked_fill_((ops[:,i-1]==3)&(ops[:,i]==2),1)
            start[24:] = start[:24]
            ops[24:] = ops[:24]
            last = (ops[:24,-1]+1)%4
            ops[24:,-1] = torch.where((ops[:24,-2]==3)&(last==2),0,last)
        x[:,0,:16] = F.one_hot(start,16).float()
        x[:,1:depth+1,16:20] = F.one_hot(ops,4).float()
        return x.to(device),execute(start,ops).to(device)
    return sample(task,visit,seed,BATCH,earlier)


class Xavier21(Xavier20):
    def __init__(self,size):
        super().__init__(size)
        self.operators = nn.Parameter(torch.randn(4,16,16)*.01)
        self.sharpness = nn.Parameter(torch.tensor(1.))
        # A Walsh feature for each subset, learned decoder, no shortest-path call.
        self.policy = nn.Sequential(nn.Linear(16,96),nn.SiLU(),nn.Linear(96,5))
        self.register_buffer("bits",((torch.arange(16)[:,None]>>torch.arange(4))&1).bool())
        self.structured = True

    def programs(self,x):
        op = x[:,1:17,16:20]
        # Visible zero rows are padding. The learned kernel is shared at every position.
        trans = (op @ (self.operators*6).softmax(-1).flatten(1)).reshape(-1,16,16,16)
        trans = trans + (1-op.sum(-1))[:,:,None,None]*torch.eye(16,device=x.device)
        while trans.shape[1]>1:
            trans = trans[:,::2] @ trans[:,1::2]
        return (x[:,0:1,:16] @ trans[:,0]).squeeze(1)

    def walk(self,x):
        keys,vals = x[:,:16,:16],x[:,:16,16:32]
        transition = (keys.transpose(1,2)*self.sharpness*4).softmax(-1) @ vals
        state = x[:,-1:,:16]
        count = (x[:,-1,44]*12).round().long()
        for i in range(5):
            state = torch.where(((count>>i)&1).bool()[:,None,None],state@transition,state)
            if i<4:
                transition = transition@transition
        return state[:,0]

    def policy_logits(self,x):
        change = (self.effects(x)*.5).tanh()
        product = torch.where(self.bits[None,:,:,None],change[:,None],1.).prod(2)
        delta = x[:,-1,:8]*x[:,-1,16:24]
        correlations = (product*delta[:,None]).mean(-1)
        return F.pad(self.policy(correlations),(0,11),value=-20.)

    def route(self,x,base,task=None):
        # Training batches are homogeneous. Public inference supports mixed tasks.
        out = base
        for name,fn in (("language",self.programs),("graph",self.walk),("tools",self.policy_logits)):
            if task is not None and name!=task:
                continue
            p = fn(x)
            logit = p if name=="tools" else p.clamp_min(1.e-9).log()
            # Confidence combines route certainty with agreement from the backbone.
            prob = logit.softmax(1)
            confidence = (.95*prob.amax(1)+.05*(prob*base[:,:16].softmax(1)).sum(1))
            z = torch.cat((logit,torch.logit(confidence,eps=1.e-6)[:,None]),1)
            if task is not None:
                return z
            out = torch.where(x[:,-1,36+DOMAINS.index(name):37+DOMAINS.index(name)]==1,z,out)
        return out

    def predict(self,x,disable=False):
        base = super().predict(x,disable)
        return self.route(x,base) if self.structured else base

    def supervised(self,x,y,task):
        self.structured = False
        try:
            base,aux = super().auxiliary(x,task)
        finally:
            self.structured = True
        loss,hit,_ = metrics(base,y)
        if task in ("language","tools","graph"):
            z = self.route(x,base,task)
            routed,hit,_ = metrics(z,y)
            loss = loss+routed
        return loss.mean()+aux,hit

    def forward(self,a):
        if a.ndim == 3:
            return self.predict(a)
        # The numeric adapter exposes four causal readouts per byte prefix.
        # Low bits encode start, high bits operation, byte pairs encode edges.
        base = super().forward(a)
        b,t = a.shape
        prev = F.pad(a,(1,0))[:,:-1]
        dev = a.device
        x = torch.zeros(b*t,18,96,device=dev)
        x[:,0,:16] = F.one_hot(prev.flatten()%16,16).float()
        x[:,1,16:20] = F.one_hot((a.flatten()//16)%4,4).float()
        cmd = self.programs(x)
        graph = torch.zeros_like(x)
        graph[:,0,:16] = x[:,0,:16]
        graph[:,0,16:32] = F.one_hot(a.flatten()%16,16).float()
        graph[:,-1,:16] = x[:,0,:16]
        graph[:,-1,44] = 1/12
        walk = self.walk(graph)
        tool = torch.zeros_like(x)
        for i in range(4):
            for shift,col in [(i+1,0),(i,16)]:
                v = F.pad(a,(shift,0))[:,:t].flatten()
                tool[:,i,col:col+8] = ((v[:,None]>>torch.arange(8,device=dev))&1).float()*2-1
        tool[:,-1] = tool[:,0]
        policy = self.policy_logits(tool)[:,:5]
        return torch.cat((base,torch.cat((cmd,walk,policy),1).view(b,t,-1)),2)
