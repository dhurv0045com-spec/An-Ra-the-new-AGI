"""Executable D/A/P/R learning investigations for Y8B.

Each registered row is a real, independently runnable worker. ``jobs`` is the
stable inventory; ``run`` writes raw predictions and returns compact metrics.
The included program learner is deliberately modest: this is an acquisition
probe, not a claim of general computation.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import random
from typing import Any

SEEDS = (7, 19, 41)
DATA_ARMS = ("fixed", "fresh", "paired", "adaptive", "curriculum", "replay_0", "replay_35", "replay_50", "adaptive_combined")
GRAPH_ARMS = ("graph_fixed_small", "graph_fresh_small", "graph_fixed_large", "graph_fresh_large")
ALGORITHM_ARMS = ("endpoint", "local", "intermediate", "counterfactual", "corrective",
                  "strategy_selector", "strategy_best_fixed", "strategy_random")
PROGRAM_ARMS = ("reconstruct", "primitive", "binding", "composition", "depth", "subroutines")
READER_ARMS = ("original", "relation_binding", "compositional", "context_parser", "rerender_fixed",
               "demo_valid", "demo_irrelevant", "demo_incorrect")


def jobs() -> list[dict[str, Any]]:
    """Return all registered D/A/P/R workers as JSON-safe dictionaries."""
    rows = []
    for arm in GRAPH_ARMS:
        for seed in SEEDS:
            rows.append({"id":f"Y8B-D-{arm}-{seed}","package":"D","arm":arm,
                         "seed":seed,"version":1,"task":"structured_graph_scaling"})
    for package, arms in (("D", DATA_ARMS), ("A", ALGORITHM_ARMS),
                          ("P", PROGRAM_ARMS), ("R", READER_ARMS)):
        for arm in arms:
            for seed in SEEDS:
                rows.append({"id": f"Y8B-{package}-{arm}-{seed}", "package": package,
                             "arm": arm, "seed": seed, "version": 2 if arm.startswith(("replay_", "strategy_")) else 1})
    return rows


def _program_family(rng: random.Random, n_ops: int = 5) -> tuple[dict[str, int], list[tuple], str]:
    """Generate programs with a guaranteed untouched control register."""
    names = list("abcdef")
    query = "a"
    ops: list[tuple] = []
    for _ in range(n_ops):
        op = rng.choice(("copy", "swap", "if", "not", "xor"))
        if op == "copy":
            x, y = rng.sample(names[:4], 2); ops.append((op, x, y))
        elif op == "swap":
            x, y = rng.sample(names[:4], 2); ops.append((op, x, y))
        elif op == "if":
            x, y, flag, alt = rng.sample(names[:4], 4); ops.append((op, x, y, flag, alt))
        elif op == "not":
            ops.append((op, rng.choice(names[:4])))
        else:
            x, y = rng.sample(names[:4], 2); ops.append((op, x, y))
    # Register e is absent from the instruction stream; f is also reserved.
    regs = {name: rng.randrange(2) for name in names}
    return regs, ops, query


def _interpret(regs: dict[str, int], ops: list[tuple], query: str) -> tuple[int, list[dict[str, int]]]:
    state = dict(regs); trajectory = [dict(state)]
    for op, *args in ops:
        if op == "copy": state[args[0]] = state[args[1]]
        elif op == "swap": state[args[0]], state[args[1]] = state[args[1]], state[args[0]]
        elif op == "if": state[args[0]] = state[args[1]] if state[args[2]] else state[args[3]]
        elif op == "not": state[args[0]] = 1 - state[args[0]]
        elif op == "xor": state[args[0]] ^= state[args[1]]
        else: raise ValueError(f"unknown operation {op}")
        trajectory.append(dict(state))
    return state[query], trajectory


def _backward_solve(regs: dict[str, int], ops: list[tuple], query: str) -> int:
    """Independent symbolic interpreter: recursively resolve last writes."""
    def value(register: str, before: int) -> int:
        for i in range(before - 1, -1, -1):
            op, *args = ops[i]
            if op == "swap":
                if register == args[0]: return value(args[1], i)
                if register == args[1]: return value(args[0], i)
            elif op == "copy" and register == args[0]: return value(args[1], i)
            elif op == "if" and register == args[0]:
                flag = value(args[2], i)
                return value(args[1] if flag else args[3], i)
            elif op == "not" and register == args[0]: return 1 - value(register, i)
            elif op == "xor" and register == args[0]: return value(register, i) ^ value(args[1], i)
        return regs[register]
    return value(query, len(ops))


def program_cases(seed: int, families: int, *, min_ops: int = 3, max_ops: int = 7,
                  query_values: str = "abcd", panel: str = "train") -> list[dict[str, Any]]:
    """Four matched interventions crossing input parity and answer change.

    Registers e and f are reserved. A final XOR combines the current query
    register with f, making f provably relevant and e irrelevant without
    making the final source bit itself the answer. Families, rather than text
    variants, are the unit.
    """
    rng = random.Random(seed); rows = []
    for fi in range(families):
        # Partition by the operation skeleton, invariant to register renaming,
        # input bits and sibling order. All variants stay on one side.
        if panel not in ("train","dev","test"):
            raise ValueError(panel)
        for attempt in range(1000):
            regs, ops, _ = _program_family(rng, rng.randint(min_ops, max_ops))
            skeleton = [op[0] for op in ops]
            bucket = hashlib.sha256(json.dumps(skeleton).encode()).digest()[0] % 10
            if min_ops==max_ops==1 or ("test" if bucket==0 else "dev" if bucket==1 else "train")==panel:
                break
        else:
            raise ValueError("no program satisfies split")
        query = rng.choice(query_values)
        ops = [*ops, ("xor", query, "f")]
        base_answer, _ = _interpret(regs, ops, query)
        relevant = "f"
        for input_changed, answer_changed in ((False, False), (False, True), (True, False), (True, True)):
            variant = dict(regs)
            if answer_changed and not input_changed:
                variant["e"] ^= 1; variant[relevant] ^= 1
            elif answer_changed:
                variant[relevant] ^= 1
            elif input_changed:
                variant["e"] ^= 1
            answer, states = _interpret(variant, ops, query)
            if _backward_solve(variant, ops, query) != answer:
                raise ValueError("forward and independent backward interpreters disagree")
            assert (sum(variant.values()) % 2 != sum(regs.values()) % 2) == input_changed
            assert (answer != base_answer) == answer_changed
            rows.append({"family": fi, "variant": int(input_changed)*2+int(answer_changed),
                         "input_parity_changed": input_changed, "answer_changed": answer_changed,
                         "registers": variant, "operations": ops, "query": query,
                         "expected": answer, "trajectory": states})
    return rows


def subroutine_cases(seed: int, families: int, *, blocks: int) -> list[dict[str, Any]]:
    """Programs with an unmarked reusable COPY→XOR operation motif."""
    rng=random.Random(seed); rows=[]
    for fi in range(families):
        regs={name:rng.randrange(2) for name in "abcdef"}
        ops=[]; destinations=[]
        p1,q1,r1=rng.sample(list("abcd"),3)
        destinations.append(p1); ops.extend((("copy",p1,q1),("xor",p1,r1)))
        if blocks>1:
            p2=rng.choice([x for x in "abcd" if x!=p1])
            r2=rng.choice([x for x in "abcd" if x not in (p1,p2)])
            destinations.append(p2); ops.extend((("copy",p2,p1),("xor",p2,r2)))
        query=destinations[-1]; ops.append(("xor",query,"f"))
        base,_=_interpret(regs,ops,query)
        for input_changed,answer_changed in ((False,False),(False,True),(True,False),(True,True)):
            variant=dict(regs)
            if answer_changed and not input_changed: variant["e"]^=1; variant["f"]^=1
            elif answer_changed: variant["f"]^=1
            elif input_changed: variant["e"]^=1
            answer,trajectory=_interpret(variant,ops,query)
            if _backward_solve(variant,ops,query)!=answer: raise ValueError("subroutine solver disagreement")
            rows.append({"family":fi,"variant":int(input_changed)*2+int(answer_changed),
                         "input_parity_changed":input_changed,"answer_changed":answer_changed,
                         "registers":variant,"operations":ops,"query":query,"expected":answer,
                         "trajectory":trajectory})
    return rows


def _tokens(row: dict[str, Any]) -> list[int]:
    # Registers, operation names and ordered operand roles have distinct IDs.
    vocab = {f"reg:{x}":i for i,x in enumerate("abcdef")}
    for value in (0, 1): vocab[f"bit:{value}"] = len(vocab)
    for op in ("copy", "swap", "if", "not", "xor"): vocab[f"op:{op}"] = len(vocab)
    ids = []
    for name in "abcdef": ids += [vocab[f"reg:{name}"], vocab[f"bit:{row['registers'][name]}"]]
    for op, *args in row["operations"]:
        ids.append(vocab[f"op:{op}"])
        ids.extend(vocab[f"reg:{a}"] for a in args)
    ids += [vocab[f"reg:{row['query']}"]]
    return ids


def _program_worker(job: dict[str, Any], output: Path, device: str) -> dict[str, Any]:
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pad_sequence

    seed, arm = int(job["seed"]), str(job["arm"])
    torch.manual_seed(seed); random.seed(seed)
    dev = torch.device(device)
    model = nn.ModuleDict({"emb": nn.Embedding(24, 48), "rnn": nn.GRU(48, 64, batch_first=True),
                           "answer": nn.Linear(64, 2), "state": nn.Linear(64, 12)}).to(dev)

    def forward(batch):
        seq = [torch.tensor(_tokens(row), device=dev) for row in batch]
        x = pad_sequence(seq, batch_first=True)
        h, _ = model["rnn"](model["emb"](x))
        last = torch.tensor([len(s)-1 for s in seq], device=dev)
        return model["answer"](h[torch.arange(len(seq), device=dev), last]), h

    canary = bool(job.get("canary"))
    if arm == "subroutines": train = subroutine_cases(seed,8 if canary else 256,blocks=1)
    else:
        train = program_cases(seed, 8 if canary else 256,
                              query_values="abc" if arm == "binding" else "abcd")
    rng = random.Random(seed + 91)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    steps = 2 if job.get("canary") else 800
    loss_trace = []
    replay_pool = []
    replayed = 0
    seen_families: set[str] = set()
    for step in range(steps):
        if job["package"] == "D" and arm == "fresh":
            train = program_cases(seed + 100003 * (step + 1), 8 if canary else 128)
        if arm == "primitive":
            pool = [r for r in train if len(r["operations"]) == 2]
            if not pool:
                pool = program_cases(seed + 500 + step, 128, min_ops=1, max_ops=1)
        elif arm == "depth": pool = [r for r in train if len(r["operations"]) <= 4]
        else: pool = train
        if not pool:
            pool = train
        if (job["package"] == "D" and arm == "paired") or (job["package"] == "A" and arm == "counterfactual"):
            chosen = rng.sample(range(len(pool)//4), min(4 if canary else 16, len(pool)//4))
            batch = [pool[4*i+j] for i in chosen for j in range(4)]
        elif job["package"] == "D" and arm == "curriculum":
            max_depth = 1 + min(6, 6 * step // max(1, steps-1))
            eligible = [r for r in pool if len(r["operations"]) <= max_depth]
            batch = rng.choices(eligible or pool, k=16)
        elif job["package"] == "D" and arm.startswith("replay_"):
            # Warm up with fresh examples. Match the cumulative target across
            # batches, including warmup, without sampling the current batch.
            percent = int(arm.split("_")[1])
            target = (16 * (step + 1) * percent + 50) // 100
            count = target - replayed if replay_pool else 0
            fresh = program_cases(seed + 31337 * (step + 1), 8 if canary else 32)
            new = rng.choices(fresh, k=16-count)
            batch = new + (rng.choices(replay_pool, k=count) if count else [])
            replay_pool.extend(new)
            replayed += count
            train = replay_pool
        elif job["package"] == "D" and arm == "adaptive":
            probe = rng.sample(pool, min(64, len(pool)))
            with torch.no_grad():
                probe_logits, _ = forward(probe)
                weights = [1.0 + 4.0 * (int(p) != r["expected"])
                           for p, r in zip(probe_logits.argmax(-1).cpu().tolist(), probe)]
            batch = rng.choices(probe, weights=weights, k=16)
        elif job["package"] == "D" and arm == "adaptive_combined":
            max_depth=1+min(6,6*step//max(1,steps-1))
            eligible=[r for r in pool if len(r["operations"])<=max_depth] or pool
            probe=rng.sample(eligible,min(64,len(eligible)))
            with torch.no_grad():
                probe_logits,_=forward(probe)
                weights=[1+4*(int(p)!=r["expected"]) for p,r in zip(probe_logits.argmax(-1).cpu().tolist(),probe)]
            fresh=program_cases(seed+71903*(step+1),8 if canary else 32)
            batch=rng.choices(fresh,k=10)+rng.choices(probe,weights=weights,k=6)
        elif arm == "counterfactual":
            ids = rng.sample(range(len(pool)//4), min(8, len(pool)//4))
            batch = [pool[4*i+j] for i in ids for j in range(4)]
        elif arm == "corrective" and step % 4 == 0:
            # Mine the current learner's errors on development-free training
            # examples, then oversample those failures for the next update.
            probe = rng.sample(pool, min(64, len(pool)))
            with torch.no_grad():
                probe_logits, _ = forward(probe)
                weights = [1.0 + 4.0 * (int(p) != r["expected"])
                           for p, r in zip(probe_logits.argmax(-1).cpu().tolist(), probe)]
            batch = rng.choices(probe, weights=weights, k=16)
        else: batch = rng.choices(pool, k=16)
        for r in batch:
            identity={k:r[k] for k in ("registers","operations","query")}
            seen_families.add(hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest())
        logits, hidden = forward(batch)
        y = torch.tensor([r["expected"] for r in batch], device=dev)
        loss = nn.functional.cross_entropy(logits, y)
        if arm in ("local", "intermediate"):
            aux = []
            for bi, row in enumerate(batch):
                pos = 12
                for oi, (op, *args) in enumerate(row["operations"], start=1):
                    pos += 1 + len(args)
                    state_logits = model["state"](hidden[bi, pos-1]).view(6, 2)
                    state_target = torch.tensor([row["trajectory"][oi][name] for name in "abcdef"], device=dev)
                    if arm == "local":
                        destination = "" if op == "swap" else args[0]
                        regs = list("abcdef") if not destination else [destination]
                    else:
                        regs = list("abcdef")
                    index = torch.tensor([ord(name)-ord("a") for name in regs], device=dev)
                    aux.append(nn.functional.cross_entropy(state_logits[index], state_target[index]))
            if aux: loss = loss + 0.25 * torch.stack(aux).mean()
        if arm == "counterfactual":
            probs = logits.softmax(-1).view(-1, 4, 2)
            # Pair-level consistency is measured against the explicit answer
            # change condition and does not assume that answers stay invariant.
            observed_change = 1-(probs[:, 1:]*probs[:, :1]).sum(-1)
            required_change = torch.tensor([r["answer_changed"] for r in batch], device=dev, dtype=torch.float32).view(-1,4)[:,1:]
            loss = loss + 0.1 * nn.functional.binary_cross_entropy(observed_change.clamp(1e-5, 1-1e-5), required_change)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if step % max(1, steps//8) == 0: loss_trace.append(float(loss.detach().cpu()))

    test = (subroutine_cases(seed+12031,128 if not canary else 2,blocks=2) if arm=="subroutines" else
            program_cases(seed + 12031, 128 if not canary else 2,
                         min_ops=8 if arm in ("depth", "composition") else 3,
                         max_ops=12 if arm in ("depth", "composition") else 7,
                         query_values="d" if arm == "binding" else "abcd", panel="test"))
    with torch.no_grad():
        pred = []
        for start in range(0, len(test), 32): pred.extend(forward(test[start:start+32])[0].argmax(-1).cpu().tolist())
    for row, value in zip(test, pred): row["predicted"] = int(value)
    lesion_summary=None
    if arm=="subroutines":
        lesions=[]; lesion_pred=[]
        for row in test:
            ops=list(row["operations"]); del ops[2]  # delete the first operation in the second unmarked motif
            gold,_=_interpret(row["registers"],ops,row["query"])
            lesion={**row,"operations":ops,"expected":gold}
            lesions.append(lesion)
        with torch.no_grad():
            for start in range(0,len(lesions),32): lesion_pred.extend(forward(lesions[start:start+32])[0].argmax(-1).cpu().tolist())
        flips=[(row["expected"]!=lesion["expected"],row["predicted"]!=int(p)) for row,lesion,p in zip(test,lesions,lesion_pred)]
        lesion_summary={"cases":len(lesions),"oracle_answer_changed":sum(a for a,_ in flips),
                        "model_changed_when_oracle_changed":sum(a and b for a,b in flips),
                        "model_change_agreement":sum(a==b for a,b in flips)/len(flips)}
    family_ok = 0
    for fi in range(max(r["family"] for r in test)+1):
        sibs = [r for r in test if r["family"] == fi]
        family_ok += int(all(r["predicted"] == r["expected"] for r in sibs))
    shortcut_predictions=_shortcut_predictions(test,train)
    for row,control in zip(test,shortcut_predictions): row["shortcut_predictions"]=control
    shortcuts = _shortcut_scores(test,train)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output / "weights.pt")
    (output / "predictions.json").write_text(json.dumps({"rows":test,"lesion_summary":lesion_summary}, sort_keys=True), encoding="utf-8")
    return {"status": "COMPLETE", "package": job["package"], "arm": arm, "seed": seed,
            "cases": len(test), "families": max(r["family"] for r in test)+1,
            "complete_families": family_ok, "case_accuracy": sum(r["predicted"] == r["expected"] for r in test)/len(test),
            "shortcut_accuracy": shortcuts, "updates": steps, "loss_trace": loss_trace,
            **({"replayed": replayed, "fresh_draws": len(replay_pool)}
               if arm.startswith("replay_") else {}),
            "unique_presentations": len(seen_families),
            "lesion_summary":lesion_summary,
            "claim_limit": "small recurrent probe; development measurements do not establish general program learning"}


def _strategy_worker(job: dict[str, Any], output: Path, device: str) -> dict[str, Any]:
    """Bounded development-feedback strategy choice, evaluated on later fresh tasks."""
    import copy
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pad_sequence
    seed=int(job["seed"]); mode=str(job["arm"]); canary=bool(job.get("canary")); dev=torch.device(device)
    torch.manual_seed(seed); rng=random.Random(seed+81001)
    strategies=("endpoint","local","intermediate","counterfactual","corrective")
    def create(): return nn.ModuleDict({"emb":nn.Embedding(24,48),"rnn":nn.GRU(48,64,batch_first=True),
                                       "answer":nn.Linear(64,2),"state":nn.Linear(64,12)}).to(dev)
    def forward(model,batch):
        seq=[torch.tensor(_tokens(row),device=dev) for row in batch]; x=pad_sequence(seq,batch_first=True)
        h,_=model["rnn"](model["emb"](x)); last=torch.tensor([len(s)-1 for s in seq],device=dev)
        return model["answer"](h[torch.arange(len(seq),device=dev),last]),h
    def batch_for(rows,strategy):
        if strategy=="counterfactual":
            n=max(1,min(4,len(rows)//4)); fs=rng.sample(range(len(rows)//4),n)
            return [rows[4*f+j] for f in fs for j in range(4)]
        return rng.choices(rows,k=16)
    def update(model,opt,rows,strategy):
        batch=batch_for(rows,strategy); logits,h=forward(model,batch)
        y=torch.tensor([r["expected"] for r in batch],device=dev); loss=nn.functional.cross_entropy(logits,y)
        if strategy in ("local","intermediate"):
            aux=[]
            for bi,row in enumerate(batch):
                pos=12
                for oi,(op,*args) in enumerate(row["operations"],start=1):
                    pos+=1+len(args); z=model["state"](h[bi,pos-1]).view(6,2)
                    target=torch.tensor([row["trajectory"][oi][name] for name in "abcdef"],device=dev)
                    regs=list("abcdef") if strategy=="intermediate" or op=="swap" else [args[0]]
                    idx=torch.tensor([ord(name)-97 for name in regs],device=dev)
                    aux.append(nn.functional.cross_entropy(z[idx],target[idx]))
            if aux: loss=loss+.25*torch.stack(aux).mean()
        if strategy=="counterfactual":
            probs=logits.softmax(-1).view(-1,4,2)
            change=1-(probs[:,1:]*probs[:,:1]).sum(-1)
            want=torch.tensor([r["answer_changed"] for r in batch],device=dev,dtype=torch.float32).view(-1,4)[:,1:]
            loss=loss+.1*nn.functional.binary_cross_entropy(change.clamp(1e-5,1-1e-5),want)
        if strategy=="corrective":
            # Use true model errors from this batch as a differentiable focal weight.
            per=nn.functional.cross_entropy(logits,y,reduction="none")
            loss=(per*(2-torch.exp(-per.detach()))).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        return float(loss.detach().cpu())
    @torch.no_grad()
    def accuracy(model,rows):
        preds=[]
        for i in range(0,len(rows),32): preds.extend(forward(model,rows[i:i+32])[0].argmax(-1).cpu().tolist())
        return sum(int(p==r["expected"]) for p,r in zip(preds,rows))/len(rows)

    base=create(); initial=copy.deepcopy(base.state_dict()); select_train=program_cases(seed+1103,32)
    select_dev=program_cases(seed+2207,32,panel="dev")
    selection=[]
    # One bounded update per candidate; score on separate development families.
    for strategy in strategies:
        candidate=create(); candidate.load_state_dict(initial); opt=torch.optim.AdamW(candidate.parameters(),lr=.002)
        update(candidate,opt,select_train,strategy)
        selection.append({"strategy":strategy,"dev_accuracy":accuracy(candidate,select_dev)})
    fixed=max(selection,key=lambda x:(x["dev_accuracy"],-strategies.index(x["strategy"])))['strategy']
    models={name:create() for name in ("strategy_selector","strategy_best_fixed","strategy_random")}
    for model in models.values(): model.load_state_dict(initial)
    opts={name:torch.optim.AdamW(model.parameters(),lr=.002) for name,model in models.items()}
    episodes=[]; last_selected=fixed; turns=2 if canary else 3; updates=2 if canary else 16
    for ep in range(turns):
        task_seed=seed+50000+ep*997
        train=program_cases(task_seed,16 if canary else 96)
        devrows=program_cases(task_seed+101,8 if canary else 32,panel="dev")
        evaluation=program_cases(task_seed+202,8 if canary else 32,panel="test")
        candidate_scores=[]
        if ep>0:
            selector=models["strategy_selector"]
            for strategy in strategies:
                candidate=copy.deepcopy(selector); opt=torch.optim.AdamW(candidate.parameters(),lr=.002)
                update(candidate,opt,train,strategy)
                candidate_scores.append({"strategy":strategy,"dev_accuracy":accuracy(candidate,devrows)})
            last_selected=max(candidate_scores,key=lambda x:(x["dev_accuracy"],-strategies.index(x["strategy"])))['strategy']
        random_choice=rng.choice(strategies)
        chosen={"strategy_selector":last_selected,"strategy_best_fixed":fixed,"strategy_random":random_choice}
        for name,model in models.items():
            strategy=chosen[name]
            for _ in range(updates): update(model,opts[name],train,strategy)
        scores={name:accuracy(model,evaluation) for name,model in models.items()}
        episodes.append({"episode":ep,"fresh_task_seed":task_seed,"chosen":chosen,
                         "selector_dev_feedback":candidate_scores,"evaluation_accuracy":scores,
                         "evaluation_families":len(evaluation)//4})
    output.mkdir(parents=True,exist_ok=True)
    torch.save({name:model.state_dict() for name,model in models.items()},output/"weights.pt")
    (output/"strategy_receipt.json").write_text(json.dumps({"initial_selection":selection,"episodes":episodes},sort_keys=True),encoding="utf-8")
    return {"status":"COMPLETE","package":"A","arm":mode,"seed":seed,"initial_dev_selection":selection,
            "best_fixed_strategy":fixed,"episodes":episodes,"updates_per_episode":updates,
            "claim_limit":"bounded strategy adaptation; estimates are exploratory and do not establish recursive self-improvement"}


def _shortcut_predictions(rows: list[dict[str, Any]], training: list[dict[str, Any]] | None = None) -> list[dict[str,int]]:
    training=training or rows
    def majority(values): return int(sum(values) * 2 >= len(values))
    global_prior=majority([r["expected"] for r in training])
    query_prior={q:majority([r["expected"] for r in training if r["query"]==q])
                 for q in {r["query"] for r in training}}
    parity_prior={p:majority([r["expected"] for r in training if sum(r["registers"].values())%2==p])
                  for p in (0,1)}
    length_prior={n:majority([r["expected"] for r in training if len(r["operations"])==n])
                  for n in {len(r["operations"]) for r in training}}
    result=[]
    for r in rows:
        regs=r["registers"]; ops=r["operations"]; parity=sum(regs.values())%2
        result.append({"majority_answer":global_prior,
                       "initial_queried_register":regs[r["query"]],
                       "input_parity":parity_prior.get(parity,global_prior),
                       "register_majority":int(sum(regs.values())>=3),
                       "last_instruction_operand":regs[ops[-1][-1]],
                       "first_instruction_operand":regs[ops[0][-1]],
                       "instruction_count":length_prior.get(len(ops),global_prior),
                       "query_only":query_prior.get(r["query"],global_prior),
                       "program_only":global_prior,
                       "input_only":parity_prior.get(parity,global_prior)})
    return result


def _shortcut_scores(rows: list[dict[str, Any]], training: list[dict[str, Any]] | None = None) -> dict[str, float]:
    predictions=[r.get("shortcut_predictions") for r in rows]
    if not all(predictions): predictions=_shortcut_predictions(rows,training)
    names=predictions[0]
    return {name:sum(int(p[name]==r["expected"]) for p,r in zip(predictions,rows))/len(rows) for name in names}


def rescore_program_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Reconstruct shortcut and complete-family scores from saved predictions."""
    if not rows: raise ValueError("empty program prediction set")
    correct=sum(int(r["predicted"]==r["expected"]) for r in rows)
    groups=defaultdict(list)
    for row in rows: groups[row["family"]].append(row)
    return {"cases":len(rows),"case_accuracy":correct/len(rows),"families":len(groups),
            "complete_families":sum(all(r["predicted"]==r["expected"] for r in group) for group in groups.values()),
            "four_cell_coverage":all({(r["input_parity_changed"],r["answer_changed"]) for r in group}==
                                      {(False,False),(False,True),(True,False),(True,True)} for group in groups.values()),
            "shortcut_accuracy":_shortcut_scores(rows)}


def rescore_reader_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Independent raw-row reader/executor rescore; never substitutes oracle graphs."""
    if not rows: raise ValueError("empty reader prediction set")
    by_cell=defaultdict(list)
    for row in rows:
        if row["forks"]["11"]["answer"] != row["expected"]:
            raise ValueError("reference graph executor disagrees with expected answer")
        role_ok=row["role_targets"]==row["role_predictions"]
        predicted_edges={tuple(pair) for pair in row["forks"]["00"]["rows"]}
        expected_edges={tuple(pair) for pair in row["expected_rows"]}
        edge_ok=predicted_edges==expected_edges
        by_cell[row["cell"]].append({"e2e":row["forks"]["00"]["answer"]==row["expected"],
                                     "role":role_ok,"edge":edge_ok,
                                     "conditional":role_ok and edge_ok,
                                     "executor":role_ok and edge_ok and row["forks"]["11"]["answer"]==row["expected"]})
    result={}
    for cell,items in sorted(by_cell.items()):
        n=len(items); cond=sum(x["conditional"] for x in items)
        result[cell]={"cases":n,"end_to_end_accuracy":sum(x["e2e"] for x in items)/n,
                      "role_exact_accuracy":sum(x["role"] for x in items)/n,
                      "edge_exact_accuracy":sum(x["edge"] for x in items)/n,
                      "oracle_executor_cases":cond,
                      "oracle_executor_accuracy_conditional":sum(x["executor"] for x in items)/cond if cond else None}
    return result


def _data_or_algorithm_worker(job: dict[str, Any], output: Path, device: str) -> dict[str, Any]:
    """Run genuine executor training through the reviewed Y8 architecture worker."""
    from experiments.avendi_y8 import scale
    package, arm, seed = job["package"], job["arm"], int(job["seed"])
    if package in ("D", "A"):
        if package == "D" and arm.startswith("graph_"):
            size = "large" if arm.endswith("large") else "small"
            data = "fresh" if "fresh" in arm else "fixed"
            result = scale.run_job(mode="scale", arm="continuous", output=output,
                                   device=device, seed=seed,
                                   updates=2 if job.get("canary") else 512,
                                   families=2 if job.get("canary") else 128,
                                   batch_size=2 if job.get("canary") else 16,
                                   size=size, data=data, algorithm="structured",
                                   eval_split="dev")
            return {"status":"COMPLETE","package":"D","arm":arm,"seed":seed,
                    "task":"structured_graph_scaling","data":data,"size":size,
                    "architecture":"historical Y7 continuous executor",
                    "worker":"experiments.avendi_y8.scale.run_job",
                    "result":result,"qualification":"development-only; paired seeds required before conclusions"}
        return _program_worker(job, output, device)
    return {"status":"COMPLETE", "package":package, "arm":arm, "seed":seed,
            "worker":"experiments.avendi_y8.programs.run", "result":result,
            "qualification":"development evidence only; no confirmation claim"}


def _reader_worker(job: dict[str, Any], output: Path, device: str) -> dict[str, Any]:
    import re
    import torch
    from torch import nn
    from torch.nn import functional as F
    from scipy.optimize import linear_sum_assignment
    from experiments.avendi_y7 import tasks
    from experiments.avendi_y8 import relations

    class ByteReader(nn.Module):
        """Distinct byte-level readers with candidate mention relation heads."""
        def __init__(self, kind: str):
            super().__init__(); self.kind=kind; self.emb=nn.Embedding(257,32)
            if kind == "original": self.enc=nn.GRU(32,40,bidirectional=True,batch_first=True); dim=80
            elif kind == "relation_binding": self.enc=nn.LSTM(32,48,bidirectional=True,batch_first=True); dim=96
            elif kind == "compositional": self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,64,batch_first=True),2); dim=32
            else: self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(48,4,96,batch_first=True),3); self.inp=nn.Linear(32,48); dim=48
            self.role=nn.Linear(dim,4); self.q=nn.Linear(dim,32); self.k=nn.Linear(dim,32)
            self.relative=nn.Embedding(129,1)
            self.pair=nn.Sequential(nn.Linear(dim*2+1,64),nn.Tanh(),nn.Linear(64,1)) if kind=="compositional" else None
        def forward(self, text):
            raw=text.encode("utf-8"); marker=raw.find(b"|||TASK||| ")
            begin=marker+len(b"|||TASK||| ") if marker >= 0 else 0
            matches=[m for m in re.finditer(rb"[A-H][0-7]",raw) if m.start() >= begin]
            if not matches: raise ValueError("empty lexical panel")
            dev=self.emb.weight.device; ids=torch.tensor(list(raw),device=dev)
            z=self.emb(ids)
            if self.kind=="context_parser": z=self.inp(z)
            if self.kind in ("compositional","context_parser"): h=self.enc(z[None])[0]
            else: h=self.enc(z[None])[0][0]
            starts=torch.tensor([m.start() for m in matches],device=dev)
            v=(h[starts]+h[starts+1])/2
            delta=(starts[:,None]-starts[None,:]).clamp(-64,64)+64
            if self.pair is None:
                links=self.q(v)@self.k(v).T/(32**.5)+self.relative(delta).squeeze(-1)
            else:
                left=v[:,None,:].expand(-1,len(v),-1); right=v[None,:,:].expand(len(v),-1,-1)
                d=self.relative(delta)
                links=self.pair(torch.cat([left,right,d],-1)).squeeze(-1)
            return self.role(v),links,matches

    seed=int(job["seed"]); arm=str(job["arm"]); canary=bool(job.get("canary"))
    demo_variants={"demo_valid":"valid","demo_irrelevant":"irrelevant","demo_incorrect":"reversed"}
    demo_variant=demo_variants.get(arm)
    architecture=arm if arm in ("original","relation_binding","compositional","context_parser") else "relation_binding"
    def with_demo(row, variant):
        if not variant: return row
        copied=dict(row); prefix=row.get("demo_prompt","")+" |||TASK||| "
        shift=len(prefix); copied["public_prompt"]=prefix+row["public_prompt"]
        copied["links"]=[((a[0]+shift,a[1]+shift),(b[0]+shift,b[1]+shift)) for a,b in row["links"]]
        copied["query_span"]=(row["query_span"][0]+shift,row["query_span"][1]+shift)
        return copied
    torch.manual_seed(seed); rng=random.Random(seed)
    model=ByteReader(architecture).to(device); opt=torch.optim.AdamW(model.parameters(),lr=0.002)
    pool=tasks.build_reader_items(seed,1 if canary else (32 if arm=="rerender_fixed" else 128),
                                  "demo" if demo_variant else "procedural","train",demo_variant=demo_variant or "valid")
    if arm=="rerender_fixed":
        base_items=pool; pool=[]
        grammars=("G0_arrow","G1_bracket","G2_json","G3_english","G4_table","G5_prose_rev","G6_yaml","G7_parenthetical","G8_csv")
        for item in base_items:
            for gi,grammar in enumerate(grammars):
                rendered=tasks.render_graph(item["semantic_rows"],item["query"],grammar,
                                             layout=("L0","L1","L2","L3")[gi%4],seed=seed+gi)
                pool.append({**item,"public_prompt":rendered["public_prompt"],
                             "links":rendered["links"],"key_spans":rendered["key_spans"],
                             "val_spans":rendered["val_spans"],"query_span":rendered["query_span"],
                             "grammar":grammar,"layout":rendered["layout"]})
    steps=1 if canary else 512
    for step in range(steps):
        batch=rng.sample(pool,min(4 if canary else 8,len(pool))); losses=[]
        for row in batch:
            trainrow=with_demo(row,demo_variant)
            roles,links,matches=model(trainrow["public_prompt"])
            labels,edges,_=relations.targets(trainrow,matches)
            keys,vals=zip(*edges)
            losses.append(F.cross_entropy(roles,torch.tensor(labels,device=device))+
                          F.cross_entropy(links[list(keys)],torch.tensor(vals,device=device)))
        opt.zero_grad(set_to_none=True); torch.stack(losses).mean().backward(); opt.step()

    n=1 if canary else 128
    panels={"train_memorization":pool[:(9 if canary and arm=="rerender_fixed" else 8 if canary else 64)]}
    for size,split in (("short","train"),("long","dev")):
        for syntax,grammar in (("familiar","train"),("unseen","transfer")):
            panels[size+"_"+syntax]=tasks.build_reader_items(seed+812551,n,"procedural",split,grammar_split=grammar)
    for tag,variant in (("valid","valid"),("irrelevant","irrelevant"),("incorrect","reversed")):
        panels["demo_"+tag]=tasks.build_reader_items(seed+812551,n,"demo","transfer",grammar_split="transfer",demo_variant=variant)
    raw=[]; component=Counter()
    with torch.no_grad():
        for cell,items in panels.items():
            for row in items:
                demo_condition=None
                if cell.startswith("demo_"):
                    demo_condition={"demo_valid":"valid","demo_irrelevant":"irrelevant","demo_incorrect":"reversed"}[cell]
                else: demo_condition=demo_variant
                evalrow=with_demo(row,demo_condition)
                role,link,matches=model(evalrow["public_prompt"]); truth=relations.targets(evalrow,matches)
                labels,edges,q=truth
                role_pred=role.argmax(-1).tolist()
                roles_ok=role_pred==labels
                component[cell+"/role_exact"] += int(roles_ok)
                links_ok=False
                if edges:
                    pred_pairs=[]
                    ks=[i for i,x in enumerate(role_pred) if x==1]; vs=[i for i,x in enumerate(role_pred) if x==2]
                    if ks and vs:
                        ai,bi=linear_sum_assignment(-link[ks][:,vs].cpu().numpy())
                        pred_pairs=[(ks[i],vs[j]) for i,j in zip(ai,bi)]
                    links_ok=set(pred_pairs)==set(edges)
                    component[cell+"/edge_exact"] += int(links_ok)
                component[cell+"/n"] += 1
                forks={f"{a}{b}":relations.decode(role,link,matches,truth,a,b) for a in (0,1) for b in (0,1)}
                if forks["11"]["answer"] != row["gold"]: raise ValueError("oracle crossover did not reproduce gold")
                component[cell+"/end_to_end_correct"] += int(forks["00"]["answer"] == row["gold"])
                component[cell+"/oracle_executor_cases"] += int(roles_ok and links_ok)
                component[cell+"/oracle_executor_correct"] += int(roles_ok and links_ok and forks["11"]["answer"] == row["gold"])
                raw.append({"cell":cell,"family":row["family_id"],"case":row["world_id"],
                            "grammar":row.get("grammar"),"layout":row.get("layout"),
                            "expected":row["gold"],"role_targets":labels,"role_predictions":role_pred,
                            "expected_edges":edges,"expected_rows":row["semantic_rows"],
                            "expected_query":row["query"],"demo_condition":demo_condition,"forks":forks})
    output.mkdir(parents=True,exist_ok=True); torch.save(model.state_dict(),output/"weights.pt")
    (output/"predictions.json").write_text(json.dumps(raw,sort_keys=True),encoding="utf-8")
    metrics={}
    for k,v in component.items():
        if k.endswith("/n") or k.endswith("/oracle_executor_cases"): continue
        denom=component[k.rsplit("/",1)[0]+"/n"]
        metrics[k]=round(v/denom,6)
    for cell in panels:
        n_oracle=component[cell+"/oracle_executor_cases"]
        metrics[cell+"/oracle_executor_cases"]=n_oracle
        metrics[cell+"/oracle_executor_accuracy_conditional"]=(
            round(component[cell+"/oracle_executor_correct"]/n_oracle,6) if n_oracle else None)
    raw_rescore=rescore_reader_rows(raw)
    return {"status":"COMPLETE","package":"R","arm":arm,"seed":seed,"steps":steps,
            "parameters":sum(p.numel() for p in model.parameters()),"component_scores":metrics,
            "cases":len(raw),"prediction_file":"predictions.json",
            "independent_raw_rescore":raw_rescore,
            "oracle_contract":"predictions contain all four learned/reference role-link crossovers; 11 must match independent graph answer; 00 is the end-to-end learned-reader output",
            "claim_limit":"candidate spans are lexical A0-H7 matches; unseen nonlexical entity recognition is not evaluated"}


def run(job: dict[str, Any], output: Path, device: str) -> dict[str, Any]:
    """Execute one registered worker; no substantial local training is implied."""
    if job.get("id") not in {j["id"] for j in jobs()}:
        # canary is a runtime flag and id remains inventory-stable.
        raise ValueError(f"unregistered Y8B job {job.get('id')}")
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    package = job["package"]
    if package == "A" and job["arm"].startswith("strategy_"):
        return _strategy_worker(job, output, device)
    if package in ("P", "A"): return _program_worker(job, output, device)
    if package in ("D", "A"): return _data_or_algorithm_worker(job, output, device)
    if package == "R": return _reader_worker(job, output, device)
    raise ValueError(package)
