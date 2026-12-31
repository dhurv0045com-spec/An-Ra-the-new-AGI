"""Adapt to shifting contexts and teacher noise from paid replies alone."""
from functools import lru_cache
import math
import torch
from belief18 import tables,structural,encode,prediction,byte,unpack
from protocol18 import ask,trial,Trial,measures,summarize
from collections import defaultdict

@lru_cache(None)
def similarity(device,rho):
    v=torch.arange(256,device=device)
    distances=tables(device)[1][(v[:,None]^v)].float()
    return rho**distances

def robust_query(net=None,rho=.45):
    def question(h,pool,used):
        ev=encode(h)
        posterior=prediction(ev,pool,net(ev) if net is not None else None)
        # Two words differing in only one bit are easy to confuse after flips.
        overlap=(posterior*(posterior@similarity(h.device,rho))).sum(-1)
        return overlap.masked_fill(used,torch.inf).argmin(-1)
    return question

class BeliefStream:
    """Sequential update of a fixed-size mixture over possible contexts and error rates.

    Every latent context is one subset of previous rows that could still apply.
    The only signal used to update memory is the probability of the paid replies
    conditional on the initial observations. No continuity across tests is assumed.
    """
    def __init__(self,change=.06):
        self.change=change
        self.memory=None

    def scores(self,ev,network=None):
        dev=ev.index.device
        # Prior for each hypothesis over sets of compatible assignments.
        # Use the model-based fallback in the event of impossible histories.
        subset=tables(dev)[2].T.bool()
        k=torch.where(subset,0.,-torch.inf).expand(len(ev.index),-1,-1)
        if network is None:
            global_p=ev.prior
        else:
            global_p=network.weights(ev)[0]
        available=ev.histogram.sum(-1)
        support=(k+available[:,None,:].log()).logsumexp(-1,keepdim=True)
        k=torch.where(torch.isfinite(support),k,global_p[:,None,:])
        prior=torch.cat([k,global_p[:,None,:]],1)
        prior=prior-(prior+available[:,None,:].log()).logsumexp(-1,keepdim=True)
        # Log probability of the three replies, for each context and error rate.
        evidence=prior.exp()@ev.histogram
        likelihood=(evidence@ev.log_noise.exp()).double()
        h,r=likelihood.shape[1:]
        initial=likelihood.new_full((h,r),.65/((h-1)*r))
        initial[-1]=.35/r
        memory=initial if self.memory is None else self.memory.to(dev)
        before=[]
        for current in likelihood.unbind(0):
            before.append(memory)
            posterior=memory*current
            memory=(1-self.change)*posterior/posterior.sum().clamp_min(1e-60)+self.change*initial
        self.memory=memory.detach().clone()
        mass=torch.stack(before).float()
        mixed=prior.exp().transpose(1,2)@mass@ev.log_noise.exp().transpose(1,2)
        return mixed.log()

@torch.inference_mode()
def stream_test(net,seed,length=48):
    # The controller receives one chronological stream with no block indicators.
    # Execute every purchase before collecting true test words for evaluation.
    conditions=[("stay",0),("switch",15),("rare",15),("third",30),
                ("switch",30),("alternating",0),("rare",30),("stay",15)]
    device=next(net.parameters()).device
    groups=[trial(seed+i,length,kind,rate,device) for i,(kind,rate) in enumerate(conditions)]
    stream=Trial(*(torch.cat([getattr(g,k) for g in groups]) for k in vars(groups[0])))
    policies={"adaptive":BeliefStream(),"static":BeliefStream(1.),"cumulative":BeliefStream(0.)}
    stats=defaultdict(list)
    for start in range(0,len(stream.public),24):
        batch=stream.subset(start,start+24)
        data,_=ask(batch,"fixed")
        ev=encode(data)
        methods={k:p.scores(ev,net) for k,p in policies.items()}
        methods.update(learned=net(ev),context=ev.scores())
        for name,score in methods.items():
            p=prediction(ev,batch.query,score)
            stats[name].append(measures(batch,p.argmax(-1),p))
    return dict(conditions=conditions,length=length,results=summarize(stats))
