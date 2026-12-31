import torch
from torch import nn
from torch.nn import functional as F
from tasks19 import *

class Block(nn.Module):
    def __init__(self,d,f):
        super().__init__()
        self.qkv=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*3,bias=False))
        self.out=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,f),nn.GELU(),nn.Linear(f,d))
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(x).view(b,t,3,d//64,64).permute(2,0,3,1,4).unbind()
        z=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.out(z.transpose(1,2).reshape(b,t,d))
        return x+self.ff(x)

class Xavier19(nn.Module):
    def __init__(self,size):
        super().__init__()
        d,f,l,h={20:(512,2176,6,384),50:(768,3072,7,256)}[size]
        self.edge=nn.Sequential(nn.Linear(22,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,1,bias=False))
        self.project=nn.Linear(FIELDS,d)
        self.position=nn.Parameter(torch.randn(LEN,d)*.02)
        self.blocks=nn.Sequential(*(Block(d,f) for _ in range(l)))
        self.mix=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,h),nn.SiLU(),nn.Linear(h,d))
        self.out=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,17))
        self.strength=nn.Parameter(torch.tensor(1.))
    def predict(self,a,disable=False):
        # Infer a soft relation from public evidence in O(T*D^2), without enumerating rules.
        b=len(a)
        obs=a[:,:-1]
        query=a[:,-1,:16]
        c=obs[:,:,16:32,None]*obs[:,:,None,:16]
        fresh,old,feedback=obs[:,:,32:35].unbind(-1)
        positive=(feedback>0).float()
        negative=(feedback<0).float()
        def pool(mask):
            return (c*mask[:,:,None,None]).sum(1)/mask.sum(1).clamp_min(1)[:,None,None]
        signals=torch.stack([pool(fresh),pool(old),pool(positive),pool(negative),pool(fresh)*pool(old)],-1)
        edge=self.edge(torch.cat([c.permute(0,2,3,1),signals],-1)).squeeze(-1).float()
        available=(query!=0)[:,None,:]
        w=edge.masked_fill(~available,-1e4).softmax(-1)
        vote=(w*query[:,None,:]).sum(-1)
        aux=torch.cat([vote,w.amax(-1),w.sum(1)],1)
        if disable:aux=aux*0;vote=vote*0
        a=a.clone()
        a[:,-1,48:]=aux
        z=self.project(a)+self.position
        z=self.blocks(z)[:,-1]
        pred=self.out(z+self.mix(z)).float()
        return torch.cat([pred[:,:16]+vote*self.strength,pred[:,16:]],1)
    def forward(self,a):
        if a.ndim==3:return self.predict(a)
        # A causal numerical adapter. Each prefix predicts bits from completed byte pairs.
        b,t=a.shape
        words=((a[:,:,None]>>torch.arange(8,device=a.device))&1).float()*2-1
        seq=empty(b*t,"native",a.device).reshape(b,t,LEN,FIELDS)
        for j in range(t):
            k=min(16,j//2)
            seq[:,j,:k,:8]=words[:,j-2*k:j:2]
            seq[:,j,:k,16:24]=words[:,j-2*k+1:j:2]
            seq[:,j,:k,32]=1
            seq[:,j,-1,:8]=words[:,j]
        return self.predict(seq.flatten(0,1)).view(b,t,17)

def metrics(output,y):
    logits=output[:,:16].float()
    valid=y>=0
    cat=y[:,0]>=2
    good=(((logits>0)==(y>0))|~valid).all(1)
    hit=torch.where(cat,logits.argmax(1)==y.argmax(1),good)
    bit=(F.binary_cross_entropy_with_logits(logits,y.clamp(0,1),reduction="none")*valid).sum(1)/valid.sum(1)
    ce=F.cross_entropy(logits,y.argmax(1),reduction="none")
    confidence=output[:,16].float()
    bce=F.binary_cross_entropy_with_logits(confidence,hit.float(),reduction="none")
    return torch.where(cat,ce,bit)+.15*bce,hit,confidence.sigmoid()
