"""Interventions sharing their historical architecture's trainable tensors."""
import math

import torch
from torch.nn import functional as F
from experiments.avendi_y7.models import AvendiY7Executor
from experiments.avendi_y8.scale import MultiHeadExecutor, HybridExecutor, TransformerReference

ARMS = {'independent_heads':'multihead','normalized_recurrent':'continuous',
        'hybrid_gated':'hybrid','role_bound_transformer':'transformer'}


class IndependentHeads(MultiHeadExecutor):
    excluded_head = None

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


class NormalizedRecurrent(AvendiY7Executor):
    def _step(self,cur,edge_k,edge_v_oh,edge_mask):
        state,score,_ = super()._step(cur,edge_k,edge_v_oh,edge_mask)
        state = F.layer_norm(state,(self.width,))
        return state,score,self._to_logits(state)


class GatedHybrid(HybridExecutor):
    disable_correction = False

    def __init__(self,width,seed):
        super().__init__(width,seed=seed)
        self.gate = torch.nn.Parameter(torch.tensor(-3.))

    def _step(self,cur,edge_k,edge_v_oh,edge_mask):
        proposal,match,_ = AvendiY7Executor._step(self,cur,edge_k,edge_v_oh,edge_mask)
        if self.disable_correction or not edge_k.shape[1]:
            return proposal,match,self._to_logits(proposal)
        correction = self.correction(proposal,cur)
        state = proposal+self.gate.sigmoid()*(correction-proposal)
        return state,match,self._to_logits(state)


class BoundTransformer(TransformerReference):
    def __init__(self,width,layers,heads):
        super().__init__(width,layers,heads)
        self.roles = torch.nn.Embedding(4,width)
        self.query_link = torch.nn.Parameter(torch.zeros(width))

    def forward(self,ids,mask):
        pos = torch.arange(ids.shape[1],device=ids.device)
        roles = torch.where(pos<4,(pos!=0).long(),2+pos.remainder(2))
        # Only equality to the publicly supplied query is exposed.
        linked = (ids==ids[:,:1]) & (roles==2) & mask
        x = self.embed(ids)+self.pos(pos)[None]+self.roles(roles)[None]+linked[:,:,None]*self.query_link
        return self.head(self.norm(self.encoder(x,src_key_padding_mask=~mask)[:,0]))


def build(treatment,width,seed,size):
    if treatment=='independent_heads':
        return IndependentHeads(width,seed=seed)
    if treatment=='normalized_recurrent':
        return NormalizedRecurrent('continuous',width,seed=seed)
    if treatment=='hybrid_gated':
        return GatedHybrid(width,seed)
    if treatment=='role_bound_transformer':
        return BoundTransformer(512,6,8) if size=='large' else BoundTransformer(128,2,4)
    raise ValueError(treatment)
