"""Bounded, development-only frozen-checkpoint diagnostics. No optimizer or training."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
import random
import re
import zipfile

import torch

from experiments.x7.analysis import raw_exact
from experiments.x7.custody import write_json
from experiments.x7.models import build_x7_model
from experiments.x7.objectives import _encode, _forward
from experiments.x7.stimuli import special_batch

SOURCE = "57a6ed2b49b6de72478b2121c57037e315d3f188"
OWNER_SHA = "860c10ed1a1593163fc4a6deb0f423263c794514b680f1d5a9ac8ba99e2f42dd"


from functools import lru_cache


@lru_cache(maxsize=1)
def belief_panel():
    """Two balanced public panels. Interior probabilities/costs avoid decision ties."""
    groups = []
    for step in range(16):
        batch = special_batch(79317, step, "belief", 4)
        groups.append(("recipe", [(r["prompt"], r["private_gold"]["typed_target"]) for r in batch]))
    for p in (.56, .61, .72, .78, .82, .88, .91, .97):
        for symbol in "AB":
            values = []
            for gap in (-.045, .045):
                cost = round(1 - max(.1, 2 * p - 1) + gap, 2)
                prompt = f"P({symbol})={p:.2f}; other symbol equally specified by complement. Correct +1, wrong -1, abstain +0.1. Perfect observation costs {cost:.2f}. Decide."
                values.append((prompt, "QUERY" if gap < 0 else "ANSWER:"+symbol))
            groups.append(("new_probabilities", values))
    # Keep the original priors and wording; use legal costs outside their training support.
    train_support = {r["prompt"] for step in range(1024) for r in special_batch(7, step, "belief", 16)}
    for p in (.5, .65, .75, .85, .95):
        for symbol in "AB":
            pairs = []
            for offset in (-.095,.095):
                cost=round(1-max(.1,2*p-1)+offset,2)
                prompt=f"P({symbol})={p:.2f}; other symbol equally specified by complement. Correct +1, wrong -1, abstain +0.1. Perfect observation costs {cost:.2f}. Decide."
                assert prompt not in train_support
                q={"QUERY":1-cost,"ANSWER:"+symbol:2*p-1,"ABSTAIN":.1}
                pairs.append((prompt,max(q,key=q.get)))
            groups.append(("known_priors_novel_costs",pairs))
    for _, pairs in groups:
        for prompt, expected in pairs:
            symbol, prob = re.search(r"P\(([AB])\)=([.0-9]+);",prompt).groups()
            cost = float(re.search(r"costs ([.0-9]+)\. Decide",prompt)[1])
            values = {"QUERY":1-cost, "ANSWER:"+symbol:2*float(prob)-1, "ABSTAIN":.1}
            assert max(values,key=values.get)==expected
    return groups


@torch.inference_mode()
def belief_check(model):
    data = defaultdict(Counter)
    for split, pairs in belief_panel():
        out = model.generate_bytes_batch([p for p,_ in pairs],max_new_bytes_list=[12]*len(pairs))
        ok = []
        for pred, (_, target) in zip(out,pairs,strict=True):
            exact = raw_exact(pred["text"],target)
            tally=data[split]
            tally["views"]+=1
            tally["exact"]+=exact
            tally["action_correct"]+=pred["text"].split(":")[0]==target.split(":")[0]
            tally["query_predictions"]+=pred["text"]=="QUERY"
            ok.append(exact)
        tally["groups"]+=1
        tally["all_costs_correct"]+=all(ok)
    return dict(data)


@torch.inference_mode()
def decoding_check(model, records):
    strata=defaultdict(list)
    first=defaultdict(Counter)
    for r in records:
        for v in r["outcomes"]:
            target=v["expected"]
            if target.startswith("ANSWER:") and v["pred_op"]=="ANSWER" and v["strict_grammar_valid"] and not v["correct"]:
                t=target[7:]; o=v["raw_text"][7:]
                at=next((i for i,(x,y) in enumerate(zip(t,o)) if x!=y),min(len(t),len(o)))
                first[r["family"]]["first_payload_byte" if at==0 else "later_payload_or_length"]+=1
                strata[r["family"]].append((v["prompt"],target))
    selected=[]
    for family,rows in sorted(strata.items()):
        rows=list(dict.fromkeys(rows));random.Random("X7B/teacher/"+family).shuffle(rows)
        selected.extend((family,p,t) for p,t in rows[:12])
    forced=defaultdict(Counter)
    for j in range(0,len(selected),4):
        batch=selected[j:j+4]
        ts,mask,pos,attn,ends=_encode([{"prompt":p,"private_gold":{"typed_target":t}} for _,p,t in batch],max_length=640,device=torch.device("cpu"))
        lp=_forward(model,ts,pos,attn,ends)
        for k,(family,p,t) in enumerate(batch):
            # Correct history through ANSWER: supplied, then each true payload prefix.
            start=int(ends[k])+7
            count=len(t[7:].encode())
            matches=(lp[k,start:start+count].argmax(-1)==ts[k,start+1:start+count+1]).tolist()
            c=forced[family];c["views"]+=1;c["payload_bytes"]+=count;c["correct_teacher_forced_bytes"]+=sum(matches)
            c["first_byte_correct"]+=matches[0];c["all_payload_bytes_correct"]+=all(matches)
    return {"all_wrong_payload_views":dict(first),"assisted_stratified_unique_prompts":dict(forced)}


def run(archive):
    import hashlib
    with Path(archive).open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=OWNER_SHA:
            raise ValueError("Expected the published first X7 owner volume")
    out={"archive_sha256":OWNER_SHA,"source":SOURCE,"arms":{}}
    torch.set_num_threads(2)
    with zipfile.ZipFile(archive) as z:
        pre=z.namelist()[0].split("/")[0]+"/"
        read=lambda n: json.loads(z.read(pre+n))
        if read("X7_VOLUME.json")["source"]!=SOURCE: raise ValueError("Source mismatch")
        for arm in ("pure-ce","action-margin-v2","adaptive-margin-v2","step-utility-v2"):
            folder="S2_"+arm+"_S20_7/"
            pointer=read(folder+"checkpoint.json")
            raw=z.read(pre+folder+pointer["file"])
            if sha256(raw).hexdigest()!=pointer["sha256"]: raise ValueError("Checkpoint mismatch")
            blob=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
            del raw
            model=build_x7_model("P-Ref+","S20",seed=7).eval()
            model.load_state_dict(blob["model"],strict=True)
            del blob
            row={"checkpoint":pointer["sha256"],"belief":belief_check(model)}
            if arm=="pure-ce":
                row["decoding"]=decoding_check(model,read(folder+"dev-1024.json")["records"])
            out["arms"][arm]=row
    seen = {r["prompt"] for s in range(1024) for r in special_batch(7,s,"belief",16)}
    out["distinct_specialist_training_prompts"] = len(seen)
    out["exposure_overlap"] = {}
    for split in sorted({k for k,_ in belief_panel()}):
        prompts = [pr for k,pairs in belief_panel() if k==split for pr,_ in pairs]
        out["exposure_overlap"][split] = dict(views=len(prompts), unique=len(set(prompts)), seen_views=sum(pr in seen for pr in prompts))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("archive");p.add_argument("output")
    a=p.parse_args()
    write_json(a.output,run(a.archive))

