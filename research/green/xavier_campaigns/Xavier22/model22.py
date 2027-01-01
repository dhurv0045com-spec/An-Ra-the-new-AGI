"""Evidence is part of the input to the transformer. The optional X21 readout stays explicit."""
import torch
from torch import nn
from torch.nn import functional as F
from model21 import Xavier21, Xavier20, DOMAINS, metrics


class Projection(nn.Linear):
    """Carry the scratch vector through a learned embedding on the query token only."""
    def __init__(self, original):
        super().__init__(original.in_features,original.out_features)
        self.load_state_dict(original.state_dict())
        self.relay = nn.Linear(16,self.out_features,bias=False)

    def forward(self,x):
        hint = x[:,-2,64:80]
        clean = x.clone()
        clean[:,-2,64:80] = 0
        z = super().forward(clean)
        return torch.cat((z[:,:-1],z[:,-1:]+self.relay(hint)[:,None]),1)


def transport(x):
    # Learn from evidence of signed relationships and noisy permutations.
    # For each output bit, pool old, current and verified input-output agreement.
    src = x[:,:-1,:16]
    dest = x[:,:-1,16:32]
    q = x[:,-1,:16]
    live = (q!=0).float()
    weights = x[:,:-1,32]+.36*x[:,:-1,33]+1.5*x[:,:-1,34].clamp_min(0)
    affinity = (dest.transpose(1,2)*weights[:,None])@src
    signed = x[:,-1,36+DOMAINS.index("shift")][:,None,None]
    logits = signed*affinity.abs()+(1-signed)*affinity
    # Approximate doubly stochastic matching. Unused rows and columns stay empty.
    w = (logits*1.6).masked_fill(live[:,None]==0,-1.e4).softmax(-1)*live[:,:,None]
    for _ in range(4):
        w = F.normalize(w,p=1,dim=1,eps=1.e-6)
        w = F.normalize(w,p=1,dim=2,eps=1.e-6)
    polarity = (1-signed)+signed*affinity.tanh()
    return (w*polarity*q[:,None]).sum(-1)


def binary_relations(x,ij):
    # Soft nonparametric two-input regression. No list of Boolean operations.
    u,v,q = x[:,:16,:16],x[:,:16,16:32],x[:,-1,:16]
    i,j = ij
    a,b = u[:,:,i],u[:,:,j]
    same = ((a==q[:,None,i])&(b==q[:,None,j])).float()
    cells = torch.stack((torch.ones_like(a),a,b,a*b),-1)
    # Walsh moments give counts of signed outputs in all four cells.
    counts = cells.transpose(1,2).transpose(2,3)@v[:,None]
    lookup = x.new_tensor([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])
    consistency = (lookup@counts).abs().sum(2)*.25
    valid = (q[:,i]!=0)&(q[:,j]!=0)
    attention = (2.7*consistency).masked_fill(~valid[:,:,None],-1.e4).softmax(1)
    local = (same.transpose(1,2)@v)/same.sum(1).clamp_min(1)[:,:,None]
    return (attention*local).sum(1)


def symbols(x):
    # Infer which input character predicts each output group, using only demonstrations.
    src = x[:,:16,:16]
    dst = x[:,:16,16:32]
    feat = src.transpose(1,2)@dst
    table = feat.reshape(len(x),4,4,4,4)
    score = table.amax(-1).sum(2)
    freq = F.normalize(table,p=1,dim=-1)
    query = x[:,-1,:16].reshape(len(x),4,4)
    cond = (query[:,:,:,None,None]*freq).sum(2)
    return ((score*2).softmax(1)[:,:,:,None]*cond).sum(1).flatten(1)


class Xavier22(Xavier21):
    def __init__(self,size):
        super().__init__(size)
        self.project = Projection(self.project)
        self.register_buffer("pairs",torch.triu_indices(16,16,offset=1))
        self.plain = False

    def evidence(self,x,task=None):
        tag = x[:,-1,36:47]
        hint = torch.zeros_like(x[:,-1,:16])
        if self.plain:
            return hint
        # Training streams are homogeneous. Mixed inference dispatches by public tag.
        if task in ("native","shift",None):
            hint = hint + (tag[:,0:1]+tag[:,7:8])*transport(x)*1.7
        if task in ("logic",None):
            hint = hint + tag[:,1:2]*binary_relations(x,self.pairs)*2
        if task in ("strings",None):
            hint = hint + tag[:,9:10]*symbols(x)*2
        if task in ("language",None):
            local = x*tag[:,6:7,None]
            hint = hint + self.programs(local)*tag[:,6:7]*6
        if task in ("graph",None):
            hint = hint + self.walk(x)*tag[:,3:4]*6
        if task in ("tools",None):
            hint = hint + self.policy_logits(x).softmax(1)*tag[:,5:6]*6
        return hint

    def network(self,x,disable=False,task=None):
        hint = self.evidence(x,task)
        if self.training and task is not None:
            # Retain direct training on the same examples when evidence is unavailable.
            use = torch.rand(len(x),1,device=x.device)>.25
            hint = hint*use
        view = x.clone()
        view[:,-2,64:80] = hint
        # Make the public depth easier to distinguish in the unassisted input too.
        view[:,-1,47] = x[:,-1,44]*x[:,-1,39]*12
        return Xavier20.predict(self,view,disable)

    def predict(self,x,disable=False):
        net = self.network(x,disable)
        return self.route(x,net) if self.structured else net

    def supervised(self,x,y,task):
        raw = self.network(x,task=task)
        loss,hit,_ = metrics(raw,y)
        if task in ("tools","graph","language"):
            z = self.route(x,raw,task)
            extra,hit,_ = metrics(z,y)
            loss = loss+extra
        if task=="graph":
            a = x[:,-1,:16]
            b = torch.where((torch.arange(len(x),device=x.device)%2==0)[:,None],a,x[:,0,:16])
            loss = loss+.5*F.binary_cross_entropy_with_logits(self.halt(a,b),(a==b).all(-1).float())
        if task=="tools":
            change = x[:,:4,:8]*x[:,:4,16:24]
            loss = loss+F.binary_cross_entropy_with_logits(self.effects(x),(change>0).float())
            from model20 import actions
            valid,_ = actions(change,x[:,-1,:8],x[:,-1,16:24])
            for logits in (raw,z):
                p = logits[:,:16].log_softmax(-1)[:,:5]
                loss = loss-.5*p.masked_fill(~valid,-torch.inf).logsumexp(-1)
        return loss.mean(),hit
