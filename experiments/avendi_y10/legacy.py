"""Versioned Y9 compatibility probes only. Never relabel repaired runs as Y9 originals."""
import torch
from experiments.avendi_y8b.architectures import IndependentHeads
from experiments.avendi_y8b.surface import TypedExecutor


class HeadsV2(IndependentHeads):
    def _step(self, cur, edge_k, edge_v_oh, edge_mask):
        with torch.autocast(cur.device.type, enabled=False):
            return super()._step(cur.float(), edge_k.float(), edge_v_oh.float(), edge_mask)


class TypedV2(TypedExecutor):
    def __init__(self, width, route="factorized"):
        super().__init__(width, route)
        original = self.relations
        self.relations = torch.nn.Embedding(16, width)
        with torch.no_grad():
            self.relations.weight[:8].copy_(original.weight)


def probe(device):
    model = HeadsV2(width=96, seed=7).to(device)
    original = IndependentHeads(width=96, seed=7)
    model.load_state_dict(original.state_dict(), strict=True)
    x = torch.eye(model.vocab_size, device=device)[:2]
    with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
        result = model._step(x, x[None].expand(2,-1,-1), x[None].expand(2,-1,-1),
                             torch.tensor([[True,False],[False,True]], device=device))
    if not all(torch.isfinite(v).all() for v in result):
        raise ValueError("invalid masked head output")
    typed = TypedV2(96).to(device)
    edges = torch.tensor([[[0, 11, 1],[1, 15, 0]]], device=device)
    mass = typed(edges, torch.tensor([0], device=device), torch.tensor([[11,15]],device=device))
    if not torch.isfinite(mass).all():
        raise ValueError("invalid typed output")
    return {"heads_strict_reload": True, "relation_count":16, "typed_v1_exact_resume":False}
