"""Deterministic public-only benchmark worlds and independent audit oracles."""
from __future__ import annotations
import hashlib
import random
from typing import Any

FAMILIES = ("automata", "register", "pointer", "prose")
TASKS = ("retrieval", "composition", "new_a", "new_b")
POLICIES = ("none", "random", "diversity", "uncertainty", "twin")
SPLITS = ("train", "dev", "confirm", "transfer")
DEPTHS = (1, 2, 16, 32)
RENDERERS = (0, 1, 2, 3)
MAX_CONTEXT = 512
_FC = {f: i for i, f in enumerate(FAMILIES)}


def _seed(*xs: object) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, xs)).encode()).digest()[:8], "big")


def _world_rule(family: str, split: str, world: int) -> tuple[int, ...]:
    """One rule per world; case never changes the learned rule."""
    rng = random.Random(_seed("rule", family, split, world))
    if family == "automata":
        return (rng.randrange(1, 23),)  # a deterministic state-transition cycle
    if family == "register":
        return (rng.choice((3, 5, 7, 11, 13, 17)), rng.randrange(1, 41))
    if family == "pointer":
        # A cyclic pointer permutation. The key is a memory address and output
        # is its next address; repeated application walks the address ring.
        return (rng.randrange(1, 250),)
    # Prose world: a deterministic conditional instruction with a word-like
    # parity branch and a fixed rotation for odd/even values.
    return (rng.randrange(1, 32), rng.randrange(1, 32))


def _step(family: str, rule: tuple[int, ...], x: int) -> int:
    x %= 251
    if family == "automata":
        return (x + rule[0]) % 251
    if family == "register":
        return (rule[0] * x + rule[1]) % 251
    if family == "pointer":
        return (x + rule[0]) % 251
    odd, even = rule
    return (x + (odd if x & 1 else even)) % 251


def _iterate(family: str, rule: tuple[int, ...], x: int, steps: int) -> int:
    for _ in range(steps):
        x = _step(family, rule, x)
    return x


def _renderer(v: int, renderer: int) -> int:
    # Four invertible affine encodings over the semantic value ring.
    a, b = ((1, 0), (73, 19), (109, 7), (151, 101))[renderer]
    return (a * (v % 251) + b) % 251


def _token(family: str, role: int, value: int, renderer: int) -> int:
    return 1 + ((_FC[family] * 61 + role * 31 + _renderer(value, renderer)) % 255)


def _values(family: str, split: str, world: int, case: int, depth: int) -> tuple[list[int], int]:
    rng = random.Random(_seed("queries", family, split, world, case, depth))
    # Reserve a query plus demonstrations, avoiding collisions.
    values = rng.sample(range(1, 251), min(depth + 1, 48))
    return values[:-1], values[-1]


def _policy_indices(xs: list[int], count: int, policy: str, query: int, seed: int) -> list[int]:
    n = len(xs)
    if count >= n: return list(range(n))
    rng = random.Random(seed)
    if policy == "none": return list(range(count))
    if policy == "random": return sorted(rng.sample(range(n), count))
    if policy == "diversity":
        return sorted({min(n - 1, (i * n) // count) for i in range(count)})
    if policy == "uncertainty":
        # Policy depends only on public candidates: farthest keys from query.
        return sorted(sorted(range(n), key=lambda i: (min((xs[i]-query) % 251,
                    (query-xs[i]) % 251), xs[i]))[:count])
    if policy == "twin":
        chosen=[]
        for i in range((count+1)//2):
            chosen.append(i)
            if len(chosen)<count: chosen.append(n-1-i)
        return sorted(set(chosen))[:count]
    raise ValueError(f"unknown policy: {policy}")


def _semantic(family: str, split: str, world: int, case: int, depth: int,
              task: str, policy: str) -> tuple[list[tuple[int,int]], int, int, tuple[int,...]]:
    rule = _world_rule(family, split, world)
    xs, suggested = _values(family, split, world, case, depth)
    # Retrieval explicitly selects a displayed key. Other tasks query an
    # unshown key and apply the world operation at the requested depth.
    query = xs[-1] if task == "retrieval" else suggested
    budget = max(1, min(len(xs), (depth * 3 + 3) // 4))
    ix = _policy_indices(xs, budget, policy, query, _seed(family, split, world, case, depth, policy))
    if task == "retrieval" and xs.index(query) not in ix:
        ix[-1] = xs.index(query)
        ix = sorted(set(ix))
    records = [(x, _iterate(family, rule, x, 1)) for x in (xs[i] for i in ix)]
    if task == "retrieval":
        target = dict(records)[query]
    elif task == "composition":
        target = _iterate(family, rule, query, depth)
    elif task == "new_a":
        target = _iterate(family, rule, (query + 37) % 251, depth)
    elif task == "new_b":
        target = _iterate(family, rule, (query + 83) % 251, depth)
    else: raise ValueError(f"unknown task: {task}")
    return records, query, target, rule


def example(family: str, split: str, world: int, case: int, depth: int,
            task: str, renderer: int = 0, policy: str = "none") -> dict[str, Any]:
    """Generate an example. Only input_ids and target are learner-facing."""
    if family not in FAMILIES: raise ValueError(f"unknown family: {family}")
    if split not in SPLITS: raise ValueError(f"unknown split: {split}")
    if task not in TASKS: raise ValueError(f"unknown task: {task}")
    if policy not in POLICIES: raise ValueError(f"unknown policy: {policy}")
    if depth not in DEPTHS: raise ValueError("depth must be 1, 2, 16, or 32")
    if renderer not in RENDERERS: raise ValueError("renderer must be 0, 1, 2, or 3")
    if min(world, case) < 0: raise ValueError("world and case must be non-negative")
    records, query, target, _rule = _semantic(family, split, world, case, depth, task, policy)
    ids=[]
    # Family-specific visible header uses distinct syntax markers, without
    # disclosing a task label or any split/world/case identifier.
    ids.append(_token(family, 0, _FC[family], renderer))
    for x,y in records:
        ids.extend((_token(family, 1, x, renderer), _token(family, 2, y, renderer)))
    ids.extend((_token(family, 3, query, renderer), _token(family, 4, depth, renderer)))
    ids = retain_context(ids)
    return {"input_ids": ids, "target": _token(family, 5, target, renderer),
            "audit": {"family": family, "split": split, "world": world, "case": case,
                      "depth": depth, "task": task, "policy": policy,
                      "semantic_target": target, "query": query, "records": records,
                      "record_count": len(records)}}


def oracle_target(family: str, split: str, world: int, case: int, depth: int,
                  task: str, policy: str = "none") -> int:
    return _semantic(family, split, world, case, depth, task, policy)[2]


def audit_rule(family: str, split: str, world: int) -> tuple[int, ...]:
    """Return a copyable rule for independent evaluator-side checks only."""
    return _world_rule(family, split, world)


def apply_rule(family: str, rule: tuple[int, ...], value: int, steps: int = 1) -> int:
    """Apply a public family operation repeatedly; evaluator-side helper."""
    if steps < 0: raise ValueError("steps must be non-negative")
    return _iterate(family, rule, value, steps)


def public_input(obj: dict[str, Any]) -> list[int]:
    ids=obj["input_ids"]
    if len(ids)>MAX_CONTEXT or any(type(x) is not int or not 1<=x<=255 for x in ids):
        raise ValueError("invalid public context")
    return list(ids)


def retain_context(input_ids: list[int], limit: int = MAX_CONTEXT) -> list[int]:
    if limit < 0: raise ValueError("limit must be non-negative")
    if any(type(x) is not int or not 1<=x<=255 for x in input_ids): raise ValueError("invalid token")
    return list(input_ids[-limit:]) if limit else []


def equivalent_renderings(family: str, split: str, world: int, case: int,
                          depth: int, task: str, policy: str="none"):
    return tuple(example(family,split,world,case,depth,task,r,policy) for r in RENDERERS)


def semantic_edit_pair(family: str, split: str, world: int, case: int,
                       depth: int, task: str, policy: str="none"):
    """Return actual examples whose world and rule are fixed but case query differs."""
    left=example(family,split,world,case,depth,task,0,policy)
    right=example(family,split,world,case+1,depth,task,0,policy)
    # Deterministically seek a distinct query/answer while staying in-world.
    for delta in range(2,100):
        if right["audit"]["query"] != left["audit"]["query"] and right["target"] != left["target"]: break
        right=example(family,split,world,case+delta,depth,task,0,policy)
    return left,right


def ambiguous_pair(family: str, split: str, case: int, depth: int,
                   task: str="composition", policy: str="none"):
    """Genuine C1/C2 pair: identical evidence, candidate rules differ at query.

    Both candidates agree on every shown transition. At the withheld query q,
    they yield x or y; subsequent tail steps apply the same x<->y permutation.
    Since 16 and 32 leave an odd number of tail transitions, the answers remain
    distinct. The allowed one-step query q distinguishes the candidates.
    """
    if depth not in DEPTHS: raise ValueError("invalid depth")
    x=239; y=240
    # Generate only non-witness demonstrations, identical for both candidates.
    q=238
    xs=[v for v in range(1,250) if v not in (q,x,y)][:max(2,min(24,depth))]
    count=max(1,(depth*3+3)//4)
    ix=_policy_indices(xs,count,policy,x,_seed(family,split,case,depth,policy))
    records=[(xs[i],xs[i]) for i in ix]
    ids=[_token(family,0,_FC[family],0)]
    for a,b in records: ids.extend((_token(family,1,a,0),_token(family,2,b,0)))
    ids.extend((_token(family,3,x,0),_token(family,4,depth,0)))
    ids=retain_context(ids)
    # With 15/31 common tail swaps after the initial candidate output, the
    # even-depth answers are respectively y and x.
    left_target=y
    right_target=x
    common={"input_ids":ids,"audit":{"family":family,"split":split,"case":case,
            "depth":depth,"task":task,"policy":policy,"ambiguous_twin":True}}
    left=dict(common,target=_token(family,5,left_target,0),audit=dict(common["audit"],world=0,
         semantic_target=left_target,witness={"input":_token(family,3,q,0),"answer_c1":_token(family,2,x,0),"answer_c2":_token(family,2,y,0)}))
    right=dict(common,target=_token(family,5,right_target,0),audit=dict(common["audit"],world=1,
         semantic_target=right_target,witness=dict(left["audit"]["witness"])))
    return left,right


def select_query_policy(policy: str, public_candidates: list[int], learned_alternatives: list[int], budget: int=1) -> list[int]:
    """Choose candidate queries from public data and learned hypotheses only."""
    if policy not in POLICIES: raise ValueError(f"unknown policy: {policy}")
    candidates=sorted(set(public_candidates))
    if policy=="none" or budget<=0: return []
    if policy=="random":
        return sorted(random.Random(_seed(candidates,learned_alternatives)).sample(candidates,min(budget,len(candidates))))
    if policy in ("diversity","twin"):
        return candidates[:budget] if policy=="diversity" else candidates[-budget:]
    # Query values where candidate hypotheses disagree most often.
    rank={x:0 for x in candidates}
    for h in learned_alternatives:
        for x in candidates: rank[x]+=int((x+h)%251 != (x-h)%251)
    return sorted(candidates,key=lambda x:(-rank[x],x))[:budget]


def world_manifest(split: str, family: str, count: int=64) -> list[int]:
    if split not in SPLITS: raise ValueError(f"unknown split: {split}")
    offset={"train":0,"dev":10000,"confirm":20000,"transfer":30000}[split]
    return [offset+i for i in range(count)]
