"""Optional, independently scheduled frozen historical comparisons."""
import torch
from anra_v5.elendril.representation import SpecialToken, UTF8
from experiments.avendi_y4.models import AvendiY4ByteModel,get_y4_byte_spec
from experiments.avendi_y6 import models as y6m, tasks as y6t, unified as y6u
from experiments.avendi_y7 import tasks, evaluation
from .donors import load_named_weights


@torch.no_grad()
def run(arm,seed,archive,device,canary=False):
    if arm=="y6_reader":
        model=y6m.AvendiY6SyntaxReader(seed=seed,cpu_canary=False)
        weights,identity=load_named_weights(archive,f"Y6-R-procedural-s{seed}")
        model.load_state_dict(weights,strict=True)
        model.to(device).eval()
        old=y6u.evaluate_reader_batched(model,y6t.build_reader_items(seed,2 if canary else 16,"procedural","dev"),batch_size=16,verify_serial_n=2)
        items=tasks.build_reader_items(seed,2 if canary else 96,"procedural","dev",grammar_split="train")
        predictions=[]
        for i in range(0,len(items),8):
            batch=items[i:i+8]
            for r,p in zip(batch,model.extract_graph_from_text([x["public_prompt"] for x in batch])):
                predictions.append({"id":r["world_id"],"family":r["family_id"],"expected":r["semantic_rows"],
                                    "predicted":p.get("rows",[]),"query":r["query"],"query_prediction":p.get("query")})
        return {"donor":identity,"historical_dev":old,"y7_familiar_dev":predictions}
    weights,identity=load_named_weights(archive,f"y4-A-ce-s{seed}",expected_updates=1024)
    model=AvendiY4ByteModel(get_y4_byte_spec("S3",cpu_canary=False),seed=seed,use_aux=False).to(device).eval()
    model.load_state_dict(weights,strict=True)
    items=tasks.build_executor_episodes(seed+87910,2 if canary else 32,"dev",depths=(1,2,3),complete_only=True)
    rows=[]
    for item in items:
        gold=item["expected_answer"];prompt=item["public_prompt"]
        frame=UTF8.frame(prompt,gold)
        result={"id":item["world_id"],"family":item["family_id"],"expected":gold,"public_prompt":prompt}
        if len(frame.ids)>model.spec.context_length:
            rows.append(dict(result,overflow=True));continue
        ids=torch.tensor([frame.ids],device=device)
        logits=model.forward_tokens(ids)[0][0].float()
        pos=[i for i in range(1,len(frame.ids)) if frame.loss_mask[i]]
        pred=logits[[i-1 for i in pos]].argmax(-1).tolist()
        first=pos[0]
        generated=[]
        for _ in range(min(8,model.spec.context_length-first+1)):
            seq=torch.tensor([list(frame.ids[:first])+generated],device=device)
            next_id=int(model.forward_tokens(seq)[0][0,-1].argmax())
            generated.append(next_id)
            if next_id==UTF8.special(SpecialToken.EOS):
                break
        rows.append(dict(result,overflow=False,target_ids=[frame.ids[i] for i in pos],
                         teacher_forced_ids=pred,free_ids=generated))
    return {"donor":identity,"rows":rows,"scope":"new public Y7-format prompts; complete answer including EOS and explicit overflow"}
