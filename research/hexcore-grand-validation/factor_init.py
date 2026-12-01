"""Equal-observation gradient and quotient-deconvolution initialization for F cells."""
from collections import defaultdict
import torch
from training.hexcore_curator import algebraic_quotient_deconvolve


def initialize_from_observations(model,job):
    from public_machine import register_witnesses, parse_register_witness
    rows=register_witnesses(job["order_seed"])
    observations=[(*parse_register_witness(r["input_ids"]),r["target"]) for r in rows]
    states=sorted({s for s,w,y in observations}|{y for s,w,y in observations})
    ops=sorted({k for s,w,y in observations for k in w})
    n=len(states)
    counts=defaultdict(lambda:torch.zeros(n,n))
    for s,w,y in observations:
        counts[tuple(ops.index(k) for k in w)][states.index(y),states.index(s)]+=1
    if any((m.sum(0)==0).any() for m in counts.values()):
        raise ValueError("incomplete operator calibration columns")
    observed={w:m/m.sum(0) for w,m in counts.items()}
    if job["arm"][2]=="1":
        res=algebraic_quotient_deconvolve({w[0]:m.tolist() for w,m in observed.items() if len(w)==1},
                    {w:m.tolist() for w,m in observed.items() if len(w)==2},len(ops))
        if res["unresolved_ops"]: raise ValueError("disconnected calibration graph")
        bank=torch.stack([torch.tensor(res["resolved_ops"][k]) for k in range(len(ops))])
    else:
        raw=torch.nn.Parameter(torch.eye(n).repeat(len(ops),1,1))
        opt=torch.optim.Adam([raw],lr=.06)
        for _ in range(120):
            bank=raw.softmax(dim=-2)
            loss=sum(((bank[w[0]] if len(w)==1 else bank[w[1]]@bank[w[0]])-m).square().mean() for w,m in observed.items())
            opt.zero_grad();loss.backward();opt.step()
        bank=raw.detach().softmax(dim=-2)
    with torch.no_grad():
        destination=model.arct.ops
        if len(ops)>len(destination): raise ValueError("too many calibrated operator classes")
        for k,m in enumerate(bank):
            for h in range(destination.size(1)):
                dim=destination.size(-1)
                basis=torch.nn.functional.one_hot((torch.arange(n)+h)%dim,dim).T.float()
                mapped=basis@m@basis.T
                missing=mapped.sum(0)==0
                mapped[:,missing]=torch.eye(dim)[:,missing]
                destination[k,h].copy_(mapped/mapped.sum(0))
    return {"rows":len(rows),"states":n,"primitives":len(ops),"algorithm":"SQFL" if job["arm"][2]=="1" else "gradient"}

