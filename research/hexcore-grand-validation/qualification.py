"""Fast checks for scientific fixtures and connected inference paths. No scientific fits."""
from fractions import Fraction
from itertools import product
from pathlib import Path
import json
import torch

from historical import source_audit
from learner import collate, training_rows
from models import build_model
from register import build
from public_machine import example


def exact_witnesses():
    # Witness for an indiscriminate spectral cap on a valid two-to-one merge.
    merge=((1,1),(0,0))
    assert all(sum(row[j] for row in merge)==1 for j in range(2))
    assert sum(sum(row)**2 for row in merge)==4  # input (1,1), squared norm 2
    blind=((5,-5),(-5,5))
    assert all(sum(row)==0 for row in blind)
    assert tuple(row[0]-row[1] for row in blind)==(10,-10)
    p=Fraction(3,4)
    assert p*p+(1-p)**2==(1-p)**2+p*p
    # Equality on every length-two map with full state observation implies
    # equality on *all even lengths*, by grouping words into adjacent pairs.
    A=((1,0),(0,1))
    B=((0,1),(1,0))
    def walk(bank,w,x):
        for i in w: x=bank[i][x]
        return x
    for length in (2,4,6):
        assert all(walk(A,w,x)==walk(B,w,x) for w in product(range(2),repeat=length) for x in range(2))
    return {"simplex_merge_squared_amplification":2,"legacy_guard_blind_eigenvalue":10,
            "wrong_attractor_norm_equal":True,"even_depth_pair_equivalence":True}


def verify_live(device="cpu"):
    torch.manual_seed(1921)
    torch.set_num_threads(1)
    device=torch.device(device)
    items=[example("automata","dev",i,2,2,"composition",renderer=0,policy="random") for i in range(2)]
    tokens,targets=collate(items,device)
    m=build_model("qios","tiny").to(device)
    lm,out=m(tokens)
    ops=[p for n,p in m.named_parameters() if n.endswith(".ops")]
    if not ops: raise ValueError("no production operator bank")
    lgrad=torch.autograd.grad(lm.sum(),ops,allow_unused=True,retain_graph=True)
    if any(x is not None and x.abs().max().item()>1e-9 for x in lgrad):
        raise ValueError("state gradient leaked from LM readout")
    grad=torch.autograd.grad(torch.nn.functional.cross_entropy(out,targets),ops,allow_unused=True)
    norm=sum(float(x.norm()) for x in grad if x is not None)
    if norm<=1e-9: raise ValueError("task loss disconnected from transport")
    with torch.no_grad():
        snapshots=[p.clone() for p in ops]
        for p in ops: p.zero_()
        lesion=m(tokens)[1]
        for p,v in zip(ops,snapshots): p.copy_(v)
        recovered=m(tokens)[1]
        delta=float((out-lesion).abs().max())
        if delta<=1e-8 or not torch.allclose(recovered,out,atol=1e-6):
            raise ValueError("generated-answer intervention failed")
        prefix=tokens[0:1,:max(1,tokens.shape[1]//2)]
        prefix_lm=m(prefix)[0]
        if not torch.allclose(lm[0:1,:prefix.shape[1]],prefix_lm,atol=5e-5,rtol=5e-5):
            raise ValueError("future tokens affected earlier LM logits")
    return {"task_gradient":norm,"answer_max_delta":delta,"restoration":True}


def verify_registry():
    registered=json.loads((Path(__file__).parent/"EXPERIMENT_REGISTRY.json").read_text(encoding="utf-8"))
    if registered!=build(): raise ValueError("registry differs from executable definition")
    return len(registered["jobs"])


if __name__=="__main__":
    print(json.dumps(dict(jobs=verify_registry(),historical=source_audit(),exact=exact_witnesses(),live=verify_live()),indent=2))


