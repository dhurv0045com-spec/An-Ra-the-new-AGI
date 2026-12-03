"""Frozen Y7 state interventions and missing-edge memory crossovers."""
import torch

from experiments.avendi_y7 import evaluation, models, tasks
from .donors import load_named_weights, Y7_SOURCE


def restore(archive, seed, stage, device):
    if stage == "reader":
        model = models.AvendiY7Reader(seed=seed, cpu_canary=False, demo_mode=True)
        prefix,updates = "R1-demo",512
    else:
        model = models.AvendiY7Executor("categorical",128,seed=seed)
        prefix,updates = ("X2-learned_evidence",192) if stage=="learned" else ("X1-crossed",768)
    state, identity = load_named_weights(archive,f"{prefix}-s{seed}",expected_updates=updates,expected_source=Y7_SOURCE)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), identity


@torch.no_grad()
def run(arm, archive, seed, device, canary=False):
    model, parent = restore(archive,seed,"crossed",device)
    n = 2 if canary else 320
    if arm=="reset":
        cases=tasks.build_state_reset_cases(seed+28001,n,"dev")
        out=evaluation.state_reset_diagnostics(model,cases,device=device)
        if out["rescue_n"]==0:
            out["rescue_rate"]=None
        return {"parent":parent,"panel":out}
    if arm=="twins":
        reader,rparent=restore(archive,seed,"reader",device)
        pairs=tasks.build_suffix_twins(seed+28001,n,"dev")
        out=evaluation.suffix_twin_diagnostics(model,pairs,reader=reader,device=device)
        return {"parent":parent,"reader":rparent,"rows":out["rows"],"pairs":len(pairs)}
    if arm!="edge_memory":
        raise ValueError(arm)
    # Learned controller retains the exact transition initialization. Check equality.
    learned,lparent=restore(archive,seed,"learned",device)
    for key,value in model.named_parameters():
        if key.startswith(("emb.","q_proj.","k_proj.")) and not torch.equal(value,dict(learned.named_parameters())[key]):
            raise ValueError(f"frozen transition changed: {key}")
    model.halt_mode="engineered"
    model.halt_head=None
    rows=[]
    for i in range(2 if canary else 128):
        world=tasks.build_latent_graph(seed+42001,3+i%4,family_index=i,split="dev")
        chain=world["latent"]["trajectory"]
        key,target=chain[1:3]
        distractor=next(k for k,v in world["rows"] if k not in chain)
        alternate=world["latent"]["rival"]
        live=[(k,v) for k,v in world["rows"] if k not in (key,distractor)]
        original=dict(world["rows"])
        for variant in ("keep","erase_required","erase_irrelevant","edit","overwrite"):
            writes=[(key,target),(distractor,original[distractor])]
            if variant=="overwrite":
                writes[0]=(key,alternate)
            for kind,policy in (("engineered",model),("learned",learned)):
                mem=policy.memory.blank_state(1,torch.device(device))
                mem=policy.memory.write_facts(mem,[writes])
                if variant.startswith("erase"):
                    mem=policy.memory.erase_keys(mem,[[key if variant=="erase_required" else distractor]])
                if variant in ("edit","overwrite"):
                    mem=policy.memory.edit_facts(mem,[[(key,alternate if variant=="edit" else target)]])
                res=policy.forward_rollout([live],[chain[0]],mem,[0.],[False],max_steps=13,
                                           terminal_nodes=[world["terminal_nodes"]],allow_tool_exec=False)
                op=["ANSWER","QUERY","ABSTAIN"][int(res["final_op"][0])]
                answer=models.IDX_TO_ENT[int(res["final_logits"][0].argmax())]
                gold=alternate if variant=="edit" else None if variant=="erase_required" else chain[-1]
                rows.append(dict(family=i,control=kind,variant=variant,required_edge=[key,target],live=live,
                                 initial_writes=writes,predicted_op=op,predicted=answer,expected=gold,
                                 expected_op="ANSWER" if gold else "ABSTAIN"))
    return {"parent":parent,"controller":lparent,"rows":rows,"memory":"Y7 public keyed bank; engineered write/read"}
