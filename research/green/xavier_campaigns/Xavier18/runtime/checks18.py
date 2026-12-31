"""Run the existing Palantiri and Gauntlet contracts against the learned likelihood."""
from pathlib import Path
import hashlib,json
import torch
from torch import nn
from torch.nn import functional as F
from belief18 import byte,unpack,tables,encode
from neural18 import demonstrations
from gates import Bridge,IvilSubject,integrity,save
from experiments.meridian.lessons import fixture

def as_history(tokens):
    """Interpret a byte prefix as pairs of teaching examples followed by one query."""
    n,t=tokens.shape
    h=torch.zeros(n,t,13,20,device=tokens.device)
    bits=unpack(tokens%256).float()*2-1
    for i in range(t):
        pairs=min(i//2,7)
        if not pairs:continue
        rows=bits[:,i-2*pairs:i].reshape(n,pairs,16)
        a=min(3,pairs)
        if pairs>a:
            h[:,i,:pairs-a,:16]=rows[:,:pairs-a]
            h[:,i,:pairs-a,17]=1
        h[:,i,10:10+a,:16]=rows[:,-a:]
        h[:,i,10:10+a,17]=1
    return h.flatten(0,1),tokens.flatten()%256

class NumericInterface(nn.Module):
    """Each byte prefix yields differentiable marginal next-word bit logits."""
    def __init__(self,model):
        super().__init__()
        self.model=model
    def evaluate(self,h,x):
        table=tables(h.device)[0]
        ev=encode(h)
        scores=self.model(ev).flatten(1).gather(1,ev.index.long())
        probs=scores.masked_fill(~ev.allowed,-torch.inf).softmax(1)
        outputs=unpack(table[x].long()).float()
        return torch.bmm(probs[:,None,:],outputs).squeeze(1).logit(eps=1e-5)
    def forward(self,tokens):
        h,x=as_history(tokens)
        out=[self.evaluate(row,v) for row,v in zip(h.split(24),x.split(24))]
        return torch.cat(out).view(*tokens.shape,8)

def adapter(model,name):
    interface=NumericInterface(model)
    dev=next(model.parameters()).device
    @torch.no_grad()
    def numeric(prompts):
        tokens=[list(str(p).encode("utf8")[-15:]) or [0] for p in prompts]
        rows=torch.tensor([[0]*(15-len(t))+t for t in tokens],device=dev)
        h,x=as_history(rows)
        h=h[14::15]
        x=x[14::15]
        pieces=[]
        for a,b in zip(h.split(24),x.split(24)):
            # Identical tensor shape for individual and batched audit requests.
            values=interface.evaluate(F.pad(a,(0,0,0,0,0,24-len(a))),F.pad(b,(0,24-len(b))))
            pieces.append(values[:len(a),0].sigmoid())
        return torch.cat(pieces).cpu().tolist()
    return Bridge.build_live_adapter(model_id=name,architecture_id="xavier18_context",
          io_contract="numeric_readout",module=interface,device=str(dev),
          predict_numeric_fn=numeric,batch_size=24)

def preflight(model,name,source,path):
    device=next(model.parameters()).device
    model.eval()
    live=adapter(model,name)
    @torch.no_grad()
    def causal():
        x=torch.arange(36,device=device).reshape(3,12)
        y=x.clone()
        y[:,7:]^=255
        delta=(live.module(x)-live.module(y)).abs()
        return dict(max_future_leak=delta[:,:7].max().item(),future_sensitivity=delta[:,7:].mean().item())
    subject=IvilSubject(subject_id=name,display_name="Xavier 18",model_family="xavier_context",
        backend_kind="pytorch",source_branch="Xavier18-local",source_commit=source,
        device=str(device),actual_param_count=sum(p.numel() for p in model.parameters()),
        causal_mask_fn=causal)
    iv=Bridge.run_ivil_stage0_kill_gate(subject)
    save(path/"causal.json",iv)
    if not iv["passed"] or iv["causal_mask_status"]!="PASS":
        raise RuntimeError(iv)
    training=demonstrations(451000000,8,device)
    def grad(mode):
        model.zero_grad(set_to_none=True)
        n=2 if mode=="micro" else 1
        for part in training.chunk(n):
            (model.loss(encode(part))/n).backward()
        return torch.cat([p.grad.detach().reshape(-1) for p in model.parameters() if p.requires_grad])
    def canonical_loss(w):
        return F.binary_cross_entropy_with_logits(w,w.new_tensor([0.,1.,0.,1.]))
    stage=Bridge.run_v4_stage0_preflight(live,dataset=fixture(),loss_fn=canonical_loss,
                  train_step_fn=grad,out_dir=path/"stage0",fail_fast=True)
    save(path/"preflight.json",stage)
    model.zero_grad(set_to_none=True)
    done={v["test_id"] for v in stage["verdicts"] if v["status"]=="PASS"}
    if not stage["passed"] or not set("H01 A01 A02 D01 D02 D03 D04 L01 L03".split())<=done:
        raise RuntimeError([(v["test_id"],v["status"],v.get("root_cause")) for v in stage["verdicts"]])
    print(name,"Stage 0",stage["counts"],flush=True)
    return live

def postflight(live,path):
    after=Bridge.run_v4_stage1_checkpoint(live,batch_size=24,out_dir=path/"stage1")
    integrity(after)
    save(path/"postflight.json",after)
    return after
