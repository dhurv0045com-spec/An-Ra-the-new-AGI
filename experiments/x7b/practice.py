"""Paired curriculum experiment testing whether a solved subproblem helps its own composition."""
import random
from .design import COGNITIVE_FAMILIES
from experiments.x7.stimuli import _row
from experiments.x7.tasks import training_batch


def batch(seed,step,recipe,n):
    if n%4 or n<8:raise ValueError("Trace practice uses whole example pairs and broad rehearsal")
    broad=training_batch(seed,step,"broad_fresh",n//2)
    parents=[]
    for k in range(n//4):
        ident=f"x7b-practice/{seed}/{step}/{k}"
        r=random.Random(ident);family=COGNITIVE_FAMILIES[(step*n//4+k)%len(COGNITIVE_FAMILIES)]
        if family.startswith("C02"):
            letters=r.sample(list("ABCDEFGH"),3); ops=[r.sample(letters,3) for _ in range(2)]
            state=r.choice(letters);cmd=[r.randrange(2) for _ in range(3)]
            mid=ops[cmd[0]][letters.index(state)]
            finish=mid
            for op in cmd[1:]:finish=ops[op][letters.index(finish)]
            context=f"States {letters}. Alphabet 0/1. Next states by symbol {ops}; start {state}."
            short=(context+f" Read {cmd[:1]}. Final state?",mid)
            full=(context+f" Read {cmd}. Final state?",finish)
        elif family.startswith("C07") or family.startswith("C10"):
            a,b,c=r.sample(range(1,12),3)
            short=(f"Compute {a} times {b}.",a*b)
            full=(f"A crate contains {a} boxes of {b} pens. Remove {c}. How many pens remain?",a*b-c)
        else:
            # A stable paired action prefix and its longer composition.
            words=r.sample(["walk","run","jump"],3);mapping=dict(zip(words,r.sample(list("WJR"),3)))
            sub=[r.choice(words) for _ in range(2)];whole=sub+[r.choice(words) for _ in range(2)]
            setup=f"Action mapping {mapping}. Execute in order: "
            short=(setup+" then ".join(sub),"".join(mapping[x] for x in sub))
            full=(setup+" then ".join(whole),"".join(mapping[x] for x in whole))
        parents.append((short,full))
    rows=[]
    for k,(_,full) in enumerate(parents):
        # Both arms see exactly the same problems and targets per update. To make order
        # consequential, show solved evidence in the prompt used for the terminal loss.
        short=parents[k if recipe=="trace_aligned" else (k+1)%len(parents)][0]
        prompt=f"Worked example: {short[0]} Answer was {short[1]}. New problem: {full[0]}"
        for j,(p,t) in enumerate((short,(prompt,full[1]))):
            rows.append(_row(f"x7b-{seed}-{step}-{k}",j,p,"ANSWER:"+str(t)))
    return broad+rows

