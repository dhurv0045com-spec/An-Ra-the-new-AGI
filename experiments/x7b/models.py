"""Two tied evidence reads, conditioned on the current generated prefix."""
from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments.x7.models import X7CognitiveModel, build_x7_backbone_spec
from experiments.x7.objectives import _encode
from anra_v5.elendril.representation import UTF8


class X7BSerialDecode:
    """Keep the greedy execution shape independent of the caller's batch layout."""

    def generate_bytes_batch(self, prompts, *, max_new_bytes_list=None, **kwargs):
        decode = super().generate_bytes_batch
        if max_new_bytes_list is None:
            bounds = [None] * len(prompts)
        else:
            bounds = list(max_new_bytes_list)
            if len(bounds) != len(prompts):
                raise ValueError("Each prompt must have one generation bound")
        return [
            decode([prompt], max_new_bytes_list=None if bound is None else [bound], **kwargs)[0]
            for prompt, bound in zip(prompts, bounds, strict=True)
        ]


class X7BCognitiveModel(X7BSerialDecode, X7CognitiveModel):
    """Frozen X7 network with a fixed-shape X7B generation policy."""


class BindingRead(X7BCognitiveModel):
    """The treatment routes the first read into the second query; control holds that input fixed."""
    def __init__(self, architecture, scale, seed):
        super().__init__("P-Ref+", build_x7_backbone_spec(scale), seed=seed)
        self.binding_kind=architecture
        rank=max(8,self.d_model//8)
        self.binding_q=nn.Linear(self.d_model,rank,bias=False)
        self.binding_k=nn.Linear(self.d_model,rank,bias=False)
        self.binding_v=nn.Linear(self.d_model,rank,bias=False)
        self.binding_step=nn.Linear(rank,rank,bias=False)
        self.binding_out=nn.Linear(rank,self.vocab_size,bias=False)
        self.binding_off=False

    @contextmanager
    def ablate_mechanism(self,mode="disable_binding"):
        if mode!="disable_binding":
            with super().ablate_mechanism(mode):
                yield
            return
        previous=self.binding_off
        self.binding_off=True
        try:
            yield
        finally:
            self.binding_off=previous

    def forward(self,token_ids,positions,attention_mask,*,prompt_end_positions=None,action_positions=None,**kwargs):
        out=super().forward(token_ids,positions,attention_mask,prompt_end_positions=prompt_end_positions,
                            action_positions=action_positions,**kwargs)
        if self.binding_off:return out
        end=prompt_end_positions if prompt_end_positions is not None else action_positions
        if end is None:end=token_ids.ne(UTF8.pad_id).sum(1)-1
        idx=torch.arange(token_ids.shape[1],device=token_ids.device)[None,:]
        emb=F.layer_norm(self.core.embedding(token_ids),(self.d_model,))
        prev=F.pad(emb[:,:-1],(0,0,1,0))
        # Keys include adjacent role delimiters. Values are token-local, never hidden target bytes.
        keys=self.binding_k(emb+prev)
        values=self.binding_v(emb)
        query=self.binding_q(out["decision_hidden"][:,None,:]+emb+0.5*prev)
        visible=(idx<=end[:,None]) & token_ids.ne(UTF8.pad_id)
        def read(q):
            with torch.amp.autocast(token_ids.device.type,enabled=False):
                logits=q.float()@keys.float().transpose(-2,-1)/math.sqrt(keys.shape[-1])
                return logits.masked_fill(~visible[:,None,:],float("-inf")).softmax(-1)@values.float()
        r1=read(query)
        carrier=r1 if self.binding_kind=="BindingRead" else query
        r2=read(query+self.binding_step(carrier).tanh())
        delta=self.binding_out((r1+r2).tanh()).float()
        # Only positions producing answer bytes may receive prompt-global evidence.
        lp=(out["log_p_unified"].float()+0.1*delta*(idx>=end[:,None]).unsqueeze(-1)).log_softmax(-1)
        out.update(log_p_unified=lp,p_unified=lp.exp(),logits=lp)
        out["action_logits"]=F.log_softmax(lp[torch.arange(len(end),device=end.device),end][:,self._compat_byte_ids],dim=-1)
        return out


def build_x7b_model(architecture,scale="S20",*,seed=7):
    if architecture in ("BindingRead","BindingRead-Parallel"):
        return BindingRead(architecture,scale,seed)
    return X7BCognitiveModel(architecture, build_x7_backbone_spec(scale), seed=seed)


@torch.inference_mode()
def binding_intervention(model,cases):
    """Report changes in expected byte log likelihood at a fixed gold history."""
    device=next(model.parameters()).device
    ids,eligible,pos,mask,ends=_encode(cases,max_length=model.max_ctx,device=device)
    def chosen():
        lp=model(ids,pos,mask,prompt_end_positions=ends)["log_p_unified"]
        return lp[:,:-1].gather(-1,ids[:,1:,None]).squeeze(-1)
    before=chosen()
    with model.ablate_mechanism("disable_binding"):
        after=chosen()
    delta=(before-after)[eligible[:,1:]]
    return dict(eligible_tokens=delta.numel(),mean_gold_logp_gain=float(delta.mean()),max_abs_change=float(delta.abs().max()))

