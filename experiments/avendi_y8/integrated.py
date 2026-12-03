"""Delayed paid-edge task with an explicit post-episode supervised adaptation phase."""
import copy
import random

import torch
from torch import nn
from experiments.avendi_y7 import tasks,models
from experiments.avendi_y4.models import ENT_TO_IDX
from . import relations,memory,diagnostics,donors


def run(root,seed,archive,device,canary=False):
    def weights(kind):
        return torch.load(root/"jobs"/f"{kind}-{seed}"/"weights.pt",map_location=device,weights_only=True)
    reader=relations.RelationReader().to(device)
    reader.load_state_dict(weights("relations-direct"))
    addr=memory.Address().to(device)
    addr.load_state_dict(weights("memory-crossed"))
    executor,base=diagnostics.restore(archive,seed,"crossed",device)
    executor.halt_mode="engineered";executor.halt_head=None
    voi=donors.load_voi(archive,seed,device)
    raw=[]
    for family in range(2 if canary else 64):
        world=tasks.build_latent_graph(seed+78011,3+family%3,split="dev",family_index=family)
        path=world["latent"]["trajectory"]
        key,original=path[-2:];rival=world["rival"]
        unused=next(e for e in ENT_TO_IDX if e not in {n for pair in world["rows"] for n in pair})
        codebook=[original,rival,unused]
        random.Random(str((seed,family))).shuffle(codebook)
        live=[(a,b) for a,b in world["rows"] if a!=key]
        terminals=sorted(set(world["terminal_nodes"])|set(codebook))
        text=tasks.render_graph(live,path[0],"G0_arrow",terminal_nodes=terminals,cost=.05,
                                reliability=1.,tool_available=True)["public_prompt"]
        with torch.no_grad():
            roles,links,spans=reader(text)
            learned=relations.decode(roles,links,spans,((),(),None),0,0)
            public=tasks.parse_public_prompt(text)
        for endpoint in (original,rival):
            for fork in ("learned","reader","memory","information","all"):
                parsed=public if fork in ("reader","all") else learned
                query=parsed["query"]
                graph=parsed["rows"]
                prefix=tasks.walk_functional_graph(graph,query)["path"] if query else []
                request=prefix[-1] if prefix else None
                with torch.no_grad():
                    choice=int(voi(.05,1.)[0].argmax())
                purchased=bool((fork in ("information","all") or choice==1) and request==key)
                bank=memory.Slots(2)
                bank.write(unused,unused)
                if purchased:bank.write(key,endpoint)
                # A fresh context has no tool reply or history. Only the retained store survives.
                got=memory.read(bank,request,None if fork in ("memory","all") else addr,device) if request in ENT_TO_IDX else None
                answer=None
                if query in ENT_TO_IDX:
                    with torch.no_grad():
                        state=executor.memory.blank_state(1,torch.device(device))
                        if got:state=executor.memory.write_facts(state,[[(request,got)]])
                        out=executor.forward_rollout([graph],[query],state,[0.],[False],max_steps=13,terminal_nodes=[terminals])
                        if int(out["final_op"][0])==0:answer=models.IDX_TO_ENT[int(out["final_logits"][0].argmax())]
                # Public feedback on three disjoint demonstration entities/classes teaches a new response code.
                # This subtask adapts a tiny per-episode response head; the executor remains frozen.
                perm=list(range(3))
                random.Random(str((seed,family,"rule"))).shuffle(perm)
                head=nn.Linear(3,3,bias=False,device=device)
                nn.init.zeros_(head.weight)
                opt=torch.optim.SGD(head.parameters(),lr=1.)
                evidence=torch.eye(3,device=device)
                opt.zero_grad();nn.functional.cross_entropy(head(evidence),torch.tensor(perm,device=device)).backward();opt.step()
                before=0 if answer in codebook else None
                pred=int(head(evidence[codebook.index(answer)]).argmax()) if answer in codebook else None
                raw.append(dict(family=family,fork=fork,public_prompt=text,public_codebook=codebook,public_rule_examples=perm,
                       request=request,purchased=purchased,paid=.05 if purchased else 0.,truth_endpoint=endpoint,
                       retrieved=got,delayed_answer=answer,pre_update_code=before,predicted=pred,
                       expected=perm[codebook.index(endpoint)],head_delta=float(head.weight.detach().norm())))
    return {"rows":raw,"parent":base,"scope":"engineered terminal control and public code calibration; acquired reply is unavailable at delayed test"}
