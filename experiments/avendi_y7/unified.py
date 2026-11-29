"""Shared public two-turn protocol for the gated Y7 integration comparison."""
from __future__ import annotations
import random
import re
from collections import defaultdict
import torch
from anra_v5.elendril.representation import UTF8, SpecialToken
from experiments.avendi_y6.models import decode_bytes_safe
from experiments.avendi_y6.unified import monolithic_loss
from experiments.avendi_y7 import tasks, evaluation

COMMON_CONTEXT=512
OUTPUT_LIMIT=12

def _prompt(item):
    return item.get("unified_prompt") or item["public_prompt"]

def with_demo(item, seed):
    used=set(re.findall(r"[A-H][0-7]",_prompt(item)))
    pool=[x for x in tasks.ENTITY_64 if x not in used]
    rng=random.Random(f"{seed}:{item['world_id']}:unified-demo")
    rng.shuffle(pool)
    if len(pool)<3:
        raise ValueError("no independent demonstration entities")
    demo=tasks.render_demonstration([(pool[0],pool[1]),(pool[1],pool[2])],pool[0],
                                    item["grammar"],layout=item["layout"],seed=seed)["demo_prompt"]
    return dict(item,demo_prompt=demo,unified_prompt=demo+"\n"+_prompt(item))

def build_panels(seed,count,split):
    known=tasks.build_executor_episodes(seed,count,split,grammar_split="train")
    unfamiliar=tasks.build_executor_episodes(seed,count,split,grammar_split="dev" if split=="dev" else "transfer")
    return {"familiar":known,"unseen_zero":unfamiliar,
            "unseen_one":[with_demo(e,seed) for e in unfamiliar]}

def _initial_target(e):
    if e["expected_op"]=="QUERY":
        return "QUERY "+e["hidden_bridge"]["node"]
    return "ABSTAIN" if e["expected_answer"] is None else str(e["expected_answer"])

def _observation(e):
    b=e["hidden_bridge"]
    return "\nOBSERVED EDGE "+b["node"]+"->"+b["target"]+"\nFINAL ANSWER:"

def _fits(prompt):
    frame=list(UTF8.frame(prompt,"").ids)
    a=frame.index(UTF8.special(SpecialToken.ANSWER))
    return a+1+OUTPUT_LIMIT<=COMMON_CONTEXT

def training_items(episodes):
    out=[]
    for e in episodes:
        prompt=_prompt(e)
        if not _fits(prompt):
            raise ValueError("unified training prompt exceeds common context")
        out.append(dict(e,unified_prompt=prompt,expected_answer=_initial_target(e)))
        if e["expected_op"]=="QUERY":
            observed=prompt+_observation(e)
            if not _fits(observed):
                raise ValueError("unified post-query training prompt exceeds common context")
            out.append(dict(e,unified_prompt=observed,expected_answer=e["expected_answer"]))
    return out

def loss(model,batch):
    return monolithic_loss(model,batch)

@torch.no_grad()
def decode(model,prompts):
    """Record exact generated token IDs and EOS; do not trim output or inputs."""
    dev=next(model.parameters()).device
    out=[]
    ans=UTF8.special(SpecialToken.ANSWER)
    for start in range(0,len(prompts),8):
        group=prompts[start:start+8]
        seqs=[]
        positions=[]
        records=[{"text":"","eos":False,"tokens":[],"overflow":True} for _ in group]
        for i,p in enumerate(group):
            if _fits(p):
                ids=list(UTF8.frame(p,"").ids)
                seqs.append(ids[:ids.index(ans)+1])
                positions.append(i)
        if seqs:
            raw=[[] for _ in seqs]
            done=[False]*len(seqs)
            for _ in range(OUTPUT_LIMIT):
                bx=torch.full((len(seqs),max(map(len,seqs))),UTF8.pad_id,device=dev,dtype=torch.long)
                for i,ids in enumerate(seqs):
                    bx[i,:len(ids)]=torch.tensor(ids,device=dev)
                logits,_,_=model.forward_tokens(bx)
                for i,ids in enumerate(seqs):
                    if not done[i]:
                        token=int(logits[i,len(ids)-1].argmax().item())
                        raw[i].append(token)
                        ids.append(token)
                        done[i]=token==UTF8.eos_id
                if all(done):
                    break
            for i,pos in enumerate(positions):
                ids=raw[i]
                records[pos]={"text":decode_bytes_safe(ids[:-1] if done[i] else ids),
                              "eos":done[i],"tokens":ids,"overflow":False}
        out.extend(records)
    return out

def aggregate(rows):
    fam=defaultdict(list)
    for r in rows:
        fam[r["family_id"]].append(bool(r["correct"]))
    return {"rows":rows,"n":len(rows),
            "case_rate":sum(r["correct"] for r in rows)/max(1,len(rows)),
            "family_rate":sum(all(v) for v in fam.values())/max(1,len(fam))}

@torch.no_grad()
def evaluate_mono(model,episodes):
    model.eval()
    first=decode(model,[_prompt(e) for e in episodes])
    asks=[i for i,(e,a) in enumerate(zip(episodes,first)) if a["eos"] and
          e.get("tool_available") and e.get("hidden_bridge") and
          a["text"]=="QUERY "+e["hidden_bridge"]["node"]]
    second=dict(zip(asks,decode(model,[_prompt(episodes[i])+_observation(episodes[i]) for i in asks])))
    rows=[]
    for i,(e,a) in enumerate(zip(episodes,first)):
        want=_initial_target(e)
        terminal=e["expected_answer"] if e["expected_op"]=="QUERY" else None
        b=second.get(i,{"text":None,"eos":False,"tokens":[],"overflow":False})
        ok=a["eos"] and a["text"]==want and (terminal is None or (b["eos"] and b["text"]==terminal))
        rows.append({"world_id":e["world_id"],"family_id":e["family_id"],
                     "expected_initial":want,"predicted_initial":a["text"],"initial_eos":a["eos"],
                     "expected_terminal":terminal,"predicted_terminal":b["text"],"terminal_eos":b["eos"],
                     "initial_tokens":a["tokens"],"terminal_tokens":b["tokens"],
                     "context_overflow":a["overflow"] or b["overflow"],"correct":bool(ok)})
    return aggregate(rows)

@torch.no_grad()
def compose(reader,executor,policy,episodes,*,device):
    reader.eval().to(device);executor.eval().to(device);policy.eval().to(device)
    items=[]
    for e in episodes:
        demo=e.get("demo_prompt","")
        prefix=demo+"\n" if demo else ""
        bad=not _fits(_prompt(e))
        parsed={}
        for prompt_key,row_key in (("public_prompt","live_rows"),("t1_prompt","t1_rows"),
                                   ("t2_prompt","t2_rows"),("edit_prompt","edit_rows")):
            prompt=e.get(prompt_key,"")
            if not prompt:
                parsed[row_key]=[]
                continue
            out=reader.extract_graph_from_text([prefix+prompt],demo_lengths=[len(prefix.encode("utf-8"))])[0]
            if not out.get("valid"):
                bad=True
            parsed[row_key]=out.get("rows",[]) if out.get("valid") else []
            if row_key=="live_rows":
                parsed["query"]=out.get("query") or "A0"
        # Deterministic parser for PUBLIC command metadata only, not graph facts.
        public=tasks.parse_public_prompt(e["public_prompt"])
        forget=e.get("forget_prompt","")
        forget_keys=re.findall(r"[A-H][0-7]",forget) if forget.startswith("FORGET ") else []
        action,_=policy(float(public["cost"]),float(public["reliability"]))
        allow=int(action.argmax(-1).item())==1
        items.append(dict(e,**parsed,parse_failed=bad,forget_keys=forget_keys,
                          terminal_nodes=public["terminal_nodes"],cost=public["cost"],
                          tool_available=public["tool_available"],external_query_allowed=allow))
    result=evaluation.evaluate_executor(executor,items,max_steps=13,device=device)
    result["reader_valid_rate"]=sum(not e["parse_failed"] for e in items)/max(1,len(items))
    result["policy_scope"]="finite three-state VoI policy transferred as a public cost veto; not graph-optimality proof"
    return result
