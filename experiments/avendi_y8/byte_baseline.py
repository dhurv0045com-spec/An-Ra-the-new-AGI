"""Conditional answer supervision, including EOS, against matched full-sequence prediction."""
import random
from dataclasses import replace
import torch
from torch.nn import functional as F
from anra_v5.elendril.representation import UTF8,SpecialToken
from experiments.avendi_y7 import tasks,unified
from experiments.avendi_y4.models import AvendiY4ByteModel,get_y4_byte_spec


def run(arm,seed,device,canary,path):
    spec=replace(get_y4_byte_spec("S3",cpu_canary=canary),context_length=512)
    model=AvendiY4ByteModel(spec,seed=seed,use_aux=False).to(device)
    data=tasks.build_executor_episodes(seed,2 if canary else 96,"train")
    samples=unified.training_items(data)
    rng=random.Random(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003)
    log=[]
    for i in range(1 if canary else 512):
        batch=rng.choices(samples,k=4 if canary else 8)
        frames=[UTF8.frame(x["unified_prompt"],x["expected_answer"]) for x in batch]
        n=max(len(f.ids) for f in frames)
        if n>spec.context_length:raise ValueError("registered byte target truncated")
        ids=torch.full((len(batch),n),UTF8.pad_id,dtype=torch.long,device=device)
        mask=torch.zeros_like(ids,dtype=torch.bool)
        for j,f in enumerate(frames):
            ids[j,:len(f.ids)]=torch.tensor(f.ids,device=device)
            mask[j,:len(f.ids)]=torch.tensor(f.loss_mask,device=device) if arm=="answer_eos" else True
        target=ids[:,1:].masked_fill(~mask[:,1:],-100)
        logits=model.forward_tokens(ids)[0]
        loss=F.cross_entropy(logits[:,:-1].reshape(-1,logits.size(-1)),target.reshape(-1),ignore_index=-100)
        opt.zero_grad();loss.backward();norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.));opt.step()
        if i%64==0:log.append({"step":i+1,"loss":float(loss.detach()),"grad":norm})
    torch.save(model.state_dict(),path)
    panels=unified.build_panels(seed+210080,1 if canary else 64,"dev")
    return {"panels":{k:unified.evaluate_mono(model,v) for k,v in panels.items()},"log":log,
            "scope":"identical Y7 two-turn prompts used by frozen composition diagnosis; training compute recorded separately"}
