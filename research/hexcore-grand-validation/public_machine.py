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
    # The original automata encoding is a published pilot data source. Keep
    # that path byte-for-byte stable; C2 families have their own generators.
    if family != "automata":
        return _c2_episode(family, split, world, case, depth, task, renderer, policy, edited)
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


def _c2_rule(family, split, world):
    """Independent compact rules for the arithmetic, address, and prose worlds."""
    r=random.Random(_seed("c2-rule",family,split,world))
    if family == "register":
        return (r.choice((1,3,5,7,9,11,13,15)),r.randrange(16))
    if family == "pointer":
        # A single address ring with a world-specific successor permutation.
        cycle=list(range(16)); r.shuffle(cycle)
        return tuple(cycle[cycle.index(i)+1 if cycle.index(i)<15 else 0] for i in range(16))
    return (r.randrange(1,8),r.randrange(1,8))


def _c2_step(family, rule, x):
    if family == "register": return (rule[0]*x+rule[1])%16
    if family == "pointer": return rule[x]
    odd,even=rule
    return (x+(odd if x&1 else even))%16


def _c2_episode(family, split, world, case, depth, task, renderer, policy, edited=False):
    """Tokenized public fact table plus one operation token per execution step."""
    r=random.Random(_seed("c2-episode",family,split,world,case,depth))
    rule=_c2_rule(family,split,world)
    # Stable pilot alphabet and verb bindings keep the C2 context short and
    # composable. Distinct sentence markers make each fact a readable clause.
    alphabet=list(range(65,81)); r.shuffle(alphabet)
    verbs=r.sample(range(97,101),4)
    table=[_c2_step(family,rule,x) for x in range(16)]
    # The remaining operation labels are independent state bindings. They are
    # public transition facts, so long compositions can be executed exactly.
    table1=list(range(16)); r.shuffle(table1)
    table2=[(x+1)%16 for x in range(16)]
    memory=list(range(16)); r.shuffle(memory)
    banks=(table,table1,table2,memory)
    hidden=r.sample(range(16),2)
    visible=[(s,k,banks[k][s]) for k in range(4) for s in range(16) if k!=0 or s not in hidden]
    r.shuffle(visible)
    observed0={s:y for s,k,y in visible if k==0}
    missing=sorted(set(range(16))-observed0.keys())
    pool=missing+r.sample(sorted(observed0),min(6,len(observed0)))
    queries=[]
    if policy!="none":
        if policy=="twin": queries=[missing[0]]
        elif policy=="uncertainty": queries=[missing[0]]
        elif policy=="diversity": queries=[min(pool),max(pool)]
        elif policy=="random": queries=r.sample(pool,min(2,len(pool)))
    q=random.Random(_seed("c2-question",family,split,world,case,depth))
    start=q.randrange(16) if task=="retrieval" else missing[case%len(missing)]
    if task=="new_a": start=(start+5)%16
    elif task=="new_b": start=(start+9)%16
    if policy in ("twin","uncertainty") and task!="retrieval": queries=[start] if start in missing else []
    if edited: start=(start+1)%16
    if task=="retrieval": ops=[3]
    else: ops=[0]+[1]*(depth-1)
    records=visible+[(s,3,memory[s]) for s in range(16)]+[(s,0,table[s]) for s in queries]
    # Facts are rendered as clauses: value, operator binding, result, boundary.
    sep=(44,59,47,124)[renderer]
    ids=[]
    if family=="prose":
        odd,even=rule
        # Character-level instruction prose binds the branch constants to
        # the same public state alphabet used by facts and the query.
        sentence=f"RULE: IF VALUE ODD ADD {odd} ELSE ADD {even}. "
        ids.extend(ord(ch) for ch in sentence)
    for s,k,y in records: ids.extend((alphabet[s],verbs[k],alphabet[y],sep))
    ids.extend((63,alphabet[start]))
    ids.extend(verbs[k] for k in ops)
    target=start
    for k in ops: target=banks[k][target]
    # For retrieval, the selected query is guaranteed to be public.
    if task=="retrieval":
        target=memory[start]
        records_for_lookup=dict((s,y) for s,k,y in records if k==3)
        assert start in records_for_lookup
    return {"input_ids":ids,"target":alphabet[target],"audit":{"family":family,"task":task,"world":world,"semantic_target":target,"query":start,"queries":queries,"resolved":bool(set(queries)&set(missing)),"records":records,"record_count":len(records),"depth":depth}}

def example(family,split,world,case,depth,task,renderer=0,policy="none"):
    return _episode(family,split,world,case,depth,task,renderer,policy)

def ambiguous_pair(family,split,case,depth,task="composition",policy="none"):
    if family != "automata":
        if family not in FAMILIES or depth not in DEPTHS: raise ValueError("unknown experiment condition")
        # Both candidates share every visible fact. Only the withheld binding
        # q -> x/y differs; the common tail swaps x and y at each step.
        r=random.Random(_seed("c2-witness",family,split,case,depth))
        alphabet=list(range(65,81)); r.shuffle(alphabet)
        verbs=r.sample(range(97,101),4)
        q,x,y=r.sample(range(16),3)
        tail=list(range(16)); tail[x],tail[y]=tail[y],tail[x]
        # Family-specific common evidence outside q.
        rule=_c2_rule(family,split,case)
        bank=[_c2_step(family,rule,s) for s in range(16)]
        visible=[(s,0,bank[s]) for s in range(16) if s!=q]
        visible += [(s,1,tail[s]) for s in range(16)]
        visible += [(s,2,(s+1)%16) for s in range(16)]
        visible += [(s,3,(15-s)) for s in range(16)]
        sep=(44,59,47,124)[0]
        ids=[]
        for s,k,z in visible: ids.extend((alphabet[s],verbs[k],alphabet[z],sep))
        ids.extend((63,alphabet[q],verbs[0]))
        common_audit={"family":family,"split":split,"case":case,"depth":depth,"task":task,"policy":policy,"ambiguous_twin":True,"query":q,"records":visible,"record_count":len(visible)}
        def completion(first):
            value=first
            for _ in range(depth-1): value=tail[value]
            return value
        a,b=completion(x),completion(y)
        witness={"input":alphabet[q],"operator":verbs[0],"answer_c1":alphabet[x],"answer_c2":alphabet[y]}
        left={"input_ids":ids,"target":alphabet[a],"audit":dict(common_audit,world=0,semantic_target=a,witness=witness)}
        right={"input_ids":ids.copy(),"target":alphabet[b],"audit":dict(common_audit,world=1,semantic_target=b,witness=witness)}
        return left,right
    return tuple(example(family,split,2*case+s,case,depth,task,policy=policy) for s in (0,1))

def oracle_target(family,split,world,case,depth,task,policy="none"):
    if family != "automata":
        return example(family,split,world,case,depth,task,policy=policy)["audit"]["semantic_target"]
    return example(family,split,world,case,depth,task,policy=policy)["audit"]["semantic_target"]

def semantic_edit_pair(family,split,world,case,depth,task,policy="none"):
    if family != "automata":
        left=_episode(family,split,world,case,depth,task,0,policy,False)
        right=_episode(family,split,world,case,depth,task,0,policy,True)
        for delta in range(2,100):
            if right["input_ids"]!=left["input_ids"] and right["target"]!=left["target"]: break
            right=_episode(family,split,world,case+delta,depth,task,0,policy,False)
        return left,right
    return tuple(_episode(family,split,world,case,depth,task,0,policy,e) for e in (False,True))


def register_witnesses(order_seed, count=None):
    """Matched public calibration rows for register operator initialization.

    Every row carries the same complete two-operator transition database and
    asks for a one- or two-step word from every starting state.
    """
    r=random.Random(_seed("register-calibration",order_seed))
    alphabet=list(range(65,81)); r.shuffle(alphabet)
    verbs=r.sample(range(97,101),4)
    a,b=r.choice((1,3,5,7,9,11,13,15)),r.randrange(16)
    c,d=r.choice((1,3,5,7,9,11,13,15)),r.randrange(16)
    tables=(([(a*x+b)%16 for x in range(16)]), ([(c*x+d)%16 for x in range(16)]))
    sep=44
    prefix=[]
    # Singleton A observations identify one primitive. The second primitive
    # is supplied only through paired AB and BA words, preserving quotient
    # ambiguity for a bare B while giving compositions linked evidence.
    for x in range(16):
        prefix.extend((alphabet[x],verbs[0],alphabet[tables[0][x]],sep))
    for x in range(16):
        ab=tables[1][tables[0][x]]
        ba=tables[0][tables[1][x]]
        prefix.extend((alphabet[x],verbs[0],verbs[1],alphabet[ab],sep))
        prefix.extend((alphabet[x],verbs[1],verbs[0],alphabet[ba],sep))
    rows=[]
    words=((0,),(0,1),(1,0))
    for start in range(16):
        for word in words:
            ids=prefix+[63,alphabet[start]]+[verbs[k] for k in word]
            state=start
            for op in word: state=tables[op][state]
            rows.append({"input_ids":ids,"target":alphabet[state],"audit":{"family":"register","start":alphabet[start],"operators":tuple(verbs[k] for k in word),"semantic_target":state,"calibration_seed":order_seed}})
    return rows if count is None else rows[:max(0,count)]


def parse_register_witness(input_ids):
    """Read the public start token and operator word at the query suffix."""
    try: marker=input_ids.index(63)
    except ValueError as exc: raise ValueError("missing public query marker") from exc
    if marker+2>=len(input_ids): raise ValueError("incomplete register query")
    return input_ids[marker+1],tuple(input_ids[marker+2:])
