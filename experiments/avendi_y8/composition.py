"""Frozen public-input pipeline crossovers. Each substitution has an explicit source."""
import torch
from torch import nn
from experiments.avendi_y7 import tasks, unified
from . import diagnostics, donors


class PublicReader(nn.Module):
    def extract_graph_from_text(self,prompts,demo_lengths=None):
        result=[]
        for text,offset in zip(prompts,demo_lengths or [0]*len(prompts)):
            prompt=text.encode("utf-8")[offset:].decode("utf-8")
            p=tasks.parse_public_prompt(prompt)
            result.append({"valid":bool(p["query"]),"rows":p["rows"],"query":p["query"]})
        return result


class AvailableQuery(nn.Module):
    def forward(self,cost,reliability):
        # This reference removes the finite-policy veto. Environment still enforces actual availability and cost.
        return torch.tensor([[0.,1.,0.]]),None


@torch.no_grad()
def run(archive,seed,device,canary=False):
    reader,rid=diagnostics.restore(archive,seed,"reader",device)
    controller,cid=diagnostics.restore(archive,seed,"learned",device)
    engineered,eid=diagnostics.restore(archive,seed,"crossed",device)
    engineered.halt_mode="engineered"
    engineered.halt_head=None
    info=donors.load_voi(archive,seed,device)
    panels=unified.build_panels(seed+210080,1 if canary else 64,"dev")
    out={}
    for name,r,c,p in (("learned",reader,controller,info),("public_parse",PublicReader(),controller,info),
                       ("engineered_halt",reader,engineered,info),("allow_query",reader,controller,AvailableQuery()),
                       ("all_reference_interfaces",PublicReader(),engineered,AvailableQuery())):
        out[name]={tag:unified.compose(r,c,p,eps,device=device) for tag,eps in panels.items()}
    return {"scope":"frozen Y7 two-turn development diagnosis including public commands; no online weight adaptation",
            "parents":[rid,cid,eid,info.donor_provenance],"panels":out}
