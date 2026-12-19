"""Pinned Y8B IndependentHeads._step with minimal categorical base scaffold.

The _step body is extracted unchanged; unrelated Y4/Y6/Y7 executor components
are not included. This is a donor-method integration, not the full executor.
"""
import math
import torch
from torch import nn

class IndependentHeads(nn.Module):
    excluded_head = None
    def __init__(self, width, vocab_size):
        super().__init__()
        self.width=width
        self.vocab_size=vocab_size
        self.emb=nn.Embedding(vocab_size+1,width)
        self.q_proj=nn.Linear(width,width,bias=False)
        self.k_proj=nn.Linear(width,width,bias=False)
        self.head_gain=nn.Parameter(1.0+0.05*torch.randn(4,width))
    def _state_emb(self,cur):
        return cur @ self.emb.weight[:self.vocab_size]
    def _to_logits(self,state):
        return torch.log(state.float().clamp_min(1e-7))

    def _step(self,cur,edge_k,edge_v_oh,edge_mask):
            if not edge_k.shape[1]:
                return super()._step(cur,edge_k,edge_v_oh,edge_mask)
            q = self.q_proj(self._state_emb(cur)).float()
            keys = self.k_proj(edge_k.float()@self.emb.weight[:self.vocab_size].float()).float()
            scores = torch.einsum('bd,bnd,hd->bhn',q,keys,self.head_gain.square())/math.sqrt(self.width)
            masked = scores.masked_fill(~edge_mask[:,None,:],-1e9)
            weights = masked.softmax(-1)*edge_mask[:,None,:]
            if self.excluded_head is not None:
                keep = [i for i in range(weights.shape[1]) if i!=self.excluded_head]
                weights = weights[:,keep]
            pooled = torch.bmm(weights.mean(1)[:,None,:],edge_v_oh.float()).squeeze(1)
            return pooled,masked.amax((1,2)).clamp(-20,20),self._to_logits(pooled)
