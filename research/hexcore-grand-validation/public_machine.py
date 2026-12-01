from worlds import FAMILIES, SPLITS, DEPTHS, TASKS, RENDERERS, POLICIES, _seed
import random
# Modeled identification instrument used for campaign qualification.
# The two private machines differ only in the two unobserved entries of a permutation.
from functools import lru_cache

@lru_cache(maxsize=512)
def _banks(family, split, pair):
    r=random.Random(_seed("public-machine-v2",family,split,pair))
    states=list(range(16))
    cycle=states.copy()
    r.shuffle(cycle)
    size={"train":10,"dev":11,"confirm":12,"transfer":13}[split]
    shift=states.copy()
    for i in range(size): shift[cycle[i]]=cycle[(i+1)%size]
    permutation=states.copy()
    r.shuffle(permutation)
    merge=states.copy()
    r.shuffle(merge)
    merge[cycle[4]]=merge[cycle[5]]
    a,b=r.sample(states,2)
    other=permutation.copy()
    other[a],other[b]=other[b],other[a]
    return ((permutation,shift,merge),(other,shift,merge)),(a,b)

def _episode(family, split, world, case, depth, task, renderer, policy, edited=False):
    if family not in FAMILIES or split not in SPLITS or depth not in DEPTHS or task not in TASKS or renderer not in RENDERERS or policy not in POLICIES:
        raise ValueError("unknown experiment condition")
    pair,side=divmod(world,2)
    banks,missing=_banks(family,split,pair)
    bank=banks[side]
    r=random.Random(_seed("episode",family,split,pair,case,depth))
    alphabet=list(range(65,81))
    r.shuffle(alphabet)
    verbs=r.sample(range(97,121),4)
    observed=[(s,k,table[s]) for k,table in enumerate(bank) for s in range(16) if k!=0 or s not in missing]
    r.shuffle(observed)
    # Public partial permutation has two possible completions, found from observations.
    seen={s:y for s,k,y in observed if k==0}
    missing_inputs=sorted(set(range(16))-seen.keys())
    missing_outputs=sorted(set(range(16))-set(seen.values()))
    pool=missing_inputs+r.sample(sorted(seen),6)
    r.shuffle(pool)
    queries=[]
    if policy!="none":
        for _ in range(2):
            choices=[s for s in pool if s not in queries]
            if policy=="twin":
                s=max(choices,key=lambda v:int(v in missing_inputs and not any(p in missing_inputs for p in queries)))
            elif policy=="uncertainty":
                s=max(choices,key=lambda v:int(v not in seen))
            elif policy=="diversity":
                s=max(choices,key=lambda v:min((abs(v-p) for p in queries),default=0))
            else: s=r.choice(choices)
            queries.append(s)
            if s in missing_inputs: break
    # Consumption of policy RNG must never change which question is asked.
    q=random.Random(_seed("question",family,split,pair,case,depth))
    start=missing_inputs[case%2]
    ops=[0]+[1]*(depth-1)
    if task=="retrieval":
        start=q.randrange(16)
        ops=[3]
    elif task=="new_a": ops=[2]+[1]*(depth-1)
    elif task=="new_b": ops=[1]+[2]*(depth-1)
    if edited: start=(start+1)%16
    memory=list(range(16))
    q.shuffle(memory)
    target=start
    for k in ops: target=(memory if k==3 else bank[k])[target]
    # All observations and requests share the same symbols. No route/task IDs.
    sep=(44,59,47,124)[renderer]
    records=observed+[(s,3,memory[s]) for s in range(16)]+[(s,0,bank[0][s]) for s in queries]
    ids=[]
    for s,k,y in records: ids.extend((alphabet[s],verbs[k],alphabet[y],sep))
    ids.extend((63,alphabet[start]))
    for k in ops: ids.append(verbs[k])
    return {"input_ids":ids,"target":alphabet[target],"audit":{"family":family,"task":task,"world":world,"semantic_target":target,"query":start,"queries":queries,"resolved":bool(set(queries)&set(missing_inputs)),"records":records,"record_count":len(records),"depth":depth,"possible_witness_answers":missing_outputs}}

def example(family,split,world,case,depth,task,renderer=0,policy="none"):
    return _episode(family,split,world,case,depth,task,renderer,policy)

def ambiguous_pair(family,split,case,depth,task="composition",policy="none"):
    return tuple(example(family,split,2*case+s,case,depth,task,policy=policy) for s in (0,1))

def oracle_target(family,split,world,case,depth,task,policy="none"):
    return example(family,split,world,case,depth,task,policy=policy)["audit"]["semantic_target"]

def semantic_edit_pair(family,split,world,case,depth,task,policy="none"):
    return tuple(_episode(family,split,world,case,depth,task,0,policy,e) for e in (False,True))

