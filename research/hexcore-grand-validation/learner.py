"""One single-device job. Checkpoints bind the recipe, dataset source and parent identity."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from models import build_model, build_optimizer, post_step
from public_machine import example

FAMILIES = ("register", "pointer", "prose")
BATCH = 16


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")
    os.replace(tmp, path)


def family_list(job):
    return FAMILIES if job["group"] == "S" else (("register",) if job["group"] in ("O","F") else ("automata",))


def recipe(job):
    group, arm = job["group"], job["arm"]
    if group in ("G","S"):
        return arm, "certified" if arm=="full" else "adamw"
    if group == "O":
        return "qios", arm
    if group == "F":
        return ("qios" if arm[0]=="1" else "residual"), "adamw"
    if group == "R":
        return "qios", "adamw"
    raise ValueError(f"external recipe {group}")


def policy_for(job):
    if job["group"]=="F":
        return "twin" if job["arm"][1]=="1" else "random"
    return "twin" if job["arm"]=="full" else "random"


def collate(rows, device):
    n = max(len(r["input_ids"]) for r in rows)
    if n > 512:
        raise ValueError(f"public context overflow: {n}")
    tokens = torch.zeros((len(rows), n), dtype=torch.long)
    for i, row in enumerate(rows):
        seq = row["input_ids"]
        if not seq or min(seq)<1 or max(seq)>255:
            raise ValueError("invalid public tokens")
        tokens[i,:len(seq)] = torch.tensor(seq)
    return tokens.to(device), torch.tensor([r["target"] for r in rows], device=device)


def training_rows(job, step, adapt=False, count=BATCH):
    from random import Random
    rng = Random((job["order_seed"] << 36) + step + (1 << 58 if adapt else 0))
    families = family_list(job)
    rows=[]
    for i in range(count):
        family=rng.choice(families)
        world=rng.randrange(1<<22)
        task=rng.choice(("new_a","new_b") if adapt else ("composition","retrieval"))
        rows.append(example(family,"train",world,rng.randrange(1<<20),rng.choice((1,2)),task,
                            renderer=rng.randrange(2),policy=policy_for(job)))
    return rows


@torch.no_grad()
def evaluate(model, job, device, split, output, *, worlds=None, cases=None, policy=None, tasks=None):
    model.eval()
    families=family_list(job)
    nworlds=worlds or (64 if split=="dev" else 128)
    ncases=cases or 16
    depths=(2,16,32)
    tasks=tasks or ("composition","retrieval")
    policy=policy or policy_for(job)
    output=Path(output)
    tmp=output.with_suffix(".pending")
    totals={}
    ppl_num=ppl_den=0
    with tmp.open("w",encoding="utf-8") as stream:
        for family in families:
            for task in tasks:
                for depth in depths:
                    correct=both=count=0
                    for w in range(nworlds):
                        for start in range(0,ncases,8):
                            batch=[]
                            keys=[]
                            for case in range(start,min(start+8,ncases)):
                                for renderer in ((0,1) if split=="dev" else (2,3)):
                                    batch.append(example(family,split,w,case,depth,task,renderer=renderer,policy=policy))
                                    keys.append((w,case,renderer))
                            tokens,labels=collate(batch,device)
                            lm,answers=model(tokens)
                            predictions=answers.argmax(-1).tolist()
                            if not torch.isfinite(answers).all() or not torch.isfinite(lm).all():
                                raise FloatingPointError("nonfinite evaluation logits")
                            next_tokens=tokens[:,1:]
                            loss=F.cross_entropy(lm[:,:-1].float().reshape(-1,256),next_tokens.reshape(-1),ignore_index=0,reduction="sum")
                            ppl_num+=float(loss)
                            ppl_den+=int(next_tokens.ne(0).sum())
                            flags=[]
                            for key,row,pred in zip(keys,batch,predictions):
                                ok=pred==row["target"]
                                flags.append(ok)
                                correct+=ok
                                count+=1
                                stream.write(json.dumps([family,task,depth,*key,policy,row["input_ids"],row["target"],pred],separators=(",",":"))+"\n")
                            both+=sum(a and b for a,b in zip(flags[::2],flags[1::2]))
                    totals[f"{family}/{task}/{depth}"]={"accuracy":correct/count,"both":2*both/count,"n":count}
    os.replace(tmp,output)
    model.train()
    return {"endpoints":totals,"perplexity":math.exp(min(80,ppl_num/max(ppl_den,1))),"predictions_sha256":digest(output)}


def train_step(model, optimizer, scaler, rows, device, micro, state=None):
    optimizer.zero_grad(set_to_none=True)
    total=0.
    # Normalize each objective over all eligible tokens/examples in the logical batch.
    denom=sum(len(r["input_ids"])-1 for r in rows)
    for i in range(0,len(rows),micro):
        tokens,labels=collate(rows[i:i+micro],device)
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=="cuda"):
            lm,answer=model(tokens)
            lm_loss=F.cross_entropy(lm[:,:-1].reshape(-1,256).float(),tokens[:,1:].reshape(-1),ignore_index=0,reduction="sum")/max(1,denom)
            ans_loss=F.cross_entropy(answer.float(),labels,reduction="sum")/len(rows)
            loss=lm_loss+ans_loss
            if state is not None:
                loss=loss+state.penalty(model)*(len(labels)/len(rows))
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite objective")
        scaler.scale(loss).backward()
        total+=float(loss.detach())
    scaler.unscale_(optimizer)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    if not scaler.is_enabled() and not torch.isfinite(norm):
        raise FloatingPointError("nonfinite gradient")
    old_scale=scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    success=scaler.get_scale()>=old_scale
    if success:
        post_step(model)
    return total,success,float(norm) if torch.isfinite(norm) else None


def lr_at(step,horizon,peak):
    if step<64:
        return peak*(step+1)/64
    return peak*(.55+.45*math.cos(math.pi*(step-64)/max(1,horizon-64)))


def save_checkpoint(folder, model, optimizer, scaler, step, identity, device, phase, journal, prefix="latest", extra=None):
    path=folder/(prefix+".pt")
    tmp=path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
                    step=step,identity=identity,phase=phase,torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None,
                    journal=journal,extra=extra),tmp)
    # A pointer is switched only after the complete content-addressed leaf exists.
    sha=digest(tmp)
    leaf=folder/(sha+".pt")
    os.replace(tmp,leaf)
    old=json.loads((folder/(prefix+".json")).read_text()) if (folder/(prefix+".json")).is_file() else {}
    atomic_json(folder/(prefix+".json"),{"sha256":sha,"step":step,"identity":identity})
    if old.get("sha256") and old["sha256"]!=sha:
        retained={json.loads(p.read_text())["sha256"] for p in folder.glob("*.json") if p.stem in ("latest","acquired")}
        if old["sha256"] not in retained:
            (folder/(old["sha256"]+".pt")).unlink(missing_ok=True)
    return sha


def restore(folder, prefix, device):
    ptr=json.loads((folder/(prefix+".json")).read_text())
    leaf=folder/(ptr["sha256"]+".pt")
    if digest(leaf)!=ptr["sha256"]:
        raise ValueError("checkpoint digest mismatch")
    return torch.load(leaf,map_location=device,weights_only=True),ptr


def initialize(job,device,lr=3e-4):
    torch.manual_seed(job["initialization_seed"])
    arm,kind=recipe(job)
    model=build_model(arm,job["scale"]).to(device)
    optimizer=build_optimizer(model,kind,lr=lr,weight_decay=.01)
    scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda")
    return model,optimizer,scaler


