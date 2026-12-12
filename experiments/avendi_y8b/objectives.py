"""Differentiable log-domain destination reduction for the nonlinear categorical executor."""
import torch
from torch.nn import functional as F
from experiments.avendi_y4.models import ENT_TO_IDX
from experiments.avendi_y7.models import _visible_graph
from experiments.avendi_y7.tasks import walk_functional_graph


def log_destinations(logits, destinations, valid, vocab, previous):
    """Empty rows carry state. Unreachable states have -inf mass and zero gradients."""
    if logits.shape[1] == 0:
        return previous
    usable = valid.any(-1)
    scores = logits.masked_fill(~valid, -torch.inf)
    log_attention = F.log_softmax(torch.where(usable[:, None], scores, 0.), -1)
    membership = F.one_hot(destinations,vocab).bool() & valid[:,:,None]
    reachable = membership.any(1)
    terms = log_attention[:,:,None].masked_fill(~membership,-torch.inf)
    # Avoid an all-minus-infinity logsumexp backward, even in discarded branches.
    sums = torch.logsumexp(torch.where(reachable[:,None,:], terms, 0.),1)
    sums = sums.masked_fill(~reachable,-torch.inf)
    return torch.where(usable[:,None], sums, previous)


def categorical_loss(model, batch, objective):
    if objective not in {'logspace_loss','edge_loss','intermediate_loss','combined_loss','sham_edge','sham_intermediate'}:
        raise ValueError(objective)
    device = model.emb.weight.device
    rows = [_visible_graph(x) for x in batch]
    paths = [walk_functional_graph(g,x['query'])['path'] for x,g in zip(batch,rows)]
    depth = torch.tensor([len(p)-1 for p in paths],device=device)
    if not depth.any():
        raise ValueError('no reachable transition in training batch')
    max_edges = max(map(len,rows))
    def column(side):
        return torch.tensor([[ENT_TO_IDX[pair[side]] for pair in g]+[0]*(max_edges-len(g)) for g in rows],device=device)
    src,dst = column(0),column(1)
    valid = torch.arange(max_edges,device=device)[None,:] < torch.tensor(list(map(len,rows)),device=device)[:,None]
    ids = torch.tensor([[ENT_TO_IDX[x] for x in p]+[ENT_TO_IDX[p[-1]]]*(1+int(depth.max())-len(p)) for p in paths],device=device)
    vocab = model.vocab_size
    emb = model.emb.weight[:vocab]
    # Project the entity vocabulary once. Projection is linear, including bias on unit-mass states.
    queries, keys = model.q_proj(emb), model.k_proj(emb)[src]
    score_table = torch.bmm(queries.expand(len(rows),-1,-1),keys.transpose(1,2)) / model.width**.5
    state = torch.full((len(rows),vocab),-torch.inf,device=device,dtype=queries.dtype)
    state.scatter_(1,ids[:,0:1],0.)
    examples = torch.arange(len(rows),device=device)
    local, intermediate = [], []
    for t in range(int(depth.max())):
        active = depth > t
        scores = torch.bmm(state.exp().unsqueeze(1),score_table).squeeze(1)
        if getattr(model,"treatment",None)=="cosine_log":
            scores=model.address((state.exp() @ queries)[:,None],keys).squeeze(1)
        nxt = log_destinations(scores,dst,valid,vocab,state)
        state = torch.where(active[:,None],nxt,state)
        target = ids[:,t+1]
        if objective in ('edge_loss','combined_loss','sham_edge'):
            edge_scores = score_table[examples,ids[:,t]].masked_fill(~valid,-torch.inf)
            supervised = target
            if objective=='sham_edge':
                # Shuffle valid candidates within each graph, preserving the public support.
                n = valid.sum(1).clamp_min(1)
                good = ((dst==target[:,None]) & valid).int().argmax(1)
                supervised = dst[examples,(good+1)%n]
            match = (dst==supervised[:,None]) & valid
            logp = F.log_softmax(edge_scores[active],-1)
            local.append(-torch.logsumexp(logp.masked_fill(~match[active],-torch.inf),1))
        if objective in ('intermediate_loss','sham_intermediate'):
            if objective=='sham_intermediate':
                loc = ((dst==target[:,None]) & valid).int().argmax(1)
                target = dst[examples,(loc+1)%valid.sum(1).clamp_min(1)]
            intermediate.append(-state[examples[active],target[active]])
    endpoint = -state[examples,ids[:,-1]].mean()
    if local:
        edge = torch.cat(local).mean()
        return endpoint+edge if objective=='combined_loss' else edge
    if intermediate:
        return torch.cat(intermediate).mean()
    return endpoint
