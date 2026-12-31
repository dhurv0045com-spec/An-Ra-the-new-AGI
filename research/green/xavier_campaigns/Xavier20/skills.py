"""Acquire cyclic actions by observing them. Independent witnesses can veto a write."""
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch
from eval19 import infer
from tasks19 import world
from train20 import load_checkpoint


class CyclicSkills:
    """Sixteen frequencies are the domain prior. One accepted slot stores two integers."""
    def __init__(self,capacity=32):
        self.capacity=capacity
        self.slots={}

    def propose(self,op,examples,checks):
        if len(examples)<3 or len(checks)<2:return False
        if set(x for x,_ in examples)&set(x for x,_ in checks):raise ValueError("overlapping evidence")
        x,y=np.array(examples).T
        # Circular cross-correlation estimates a multiplier and phase.
        phases=np.exp(2j*np.pi*(y[None,:]-np.arange(16)[:,None]*x[None,:])/16).mean(1)
        support=np.flatnonzero(np.abs(phases)>1-1e-7)
        if len(support)!=1:return False
        a=int(support[0])
        b=int(np.rint(np.angle(phases[a])*8/np.pi))%16
        if any((a*u+b)%16!=v for u,v in checks):return False
        if op in self.slots:return self.slots[op]==(a,b)
        if len(self.slots)>=self.capacity:return False
        self.slots[op]=(a,b)
        return True

    def execute(self,program,state):
        for op in program:
            if op not in self.slots:return None
            a,b=self.slots[op]
            state=(a*state+b)%16
        return state


def observe(bank,op,environment,rng):
    # Only six point observations per proposal. Resample if the multiplier is ambiguous.
    for attempt in range(1,4):
        inputs=rng.sample(range(16),6)
        demo=[(x,environment(x)) for x in inputs]
        if bank.propose(op,demo[:4],demo[4:]):return True,attempt*6
    return False,18


def acquire():
    bank=CyclicSkills()
    # Only one-action demonstrations. Never fit the response to a multi-action test.
    x,y=world("language",963000001,512,"cpu",depth=1)
    env=[{} for _ in range(4)]
    for state,op,ans in zip(x[:,0,:16].argmax(1),x[:,1,16:20].argmax(1),y.argmax(1)):
        env[int(op)][int(state)]=int(ans)
    assert all(len(t)==16 for t in env)
    rng=random.Random(200124)
    costs=[observe(bank,i,e.__getitem__,rng) for i,e in enumerate(env)]
    before=dict(bank.slots)
    # New opaque action identities. The environment owns these coefficients.
    rules={i:(rng.randrange(16),rng.randrange(16)) for i in range(4,32)}
    for i,(a,b) in rules.items():
        costs.append(observe(bank,i,lambda u:(a*u+b)%16,rng))
    old_preserved=all(bank.slots.get(k)==v for k,v in before.items())
    bad=CyclicSkills(128)
    false=0
    for i in range(128):
        table=rng.sample(range(16),16)
        false+=int(observe(bad,i,table.__getitem__,rng)[0])
    attempts=[]
    for _ in range(128):
        program=rng.choices(list(rules),k=32)
        state=rng.randrange(16)
        pred=bank.execute(program,state)
        for op in program:
            a,b=rules[op]
            state=(a*state+b)%16
        attempts.append(pred==state)
    # Fixed capacity. Reject a conflicting write rather than silently corrupting a skill.
    immutable=dict(bank.slots)
    overwrite=bank.propose(0,[(0,7),(1,8),(2,9)],[(3,10),(4,11)])
    overflow=bank.propose(32,[(0,1),(1,2),(2,3)],[(3,4),(4,5)])
    assert not overwrite and bank.slots==immutable and old_preserved
    return bank,dict(slots=bank.slots,observation_counts=costs,capacity=bank.capacity,
        earlier_slots_unchanged=old_preserved,overflow_accepted=overflow,
        random_permutation_accepts=false,random_permutations=128,
        new_programs=128,new_depth32_correct=sum(attempts))


@torch.no_grad()
def run(root):
    torch.set_num_threads(1)
    plan=json.loads((root/"plan.json").read_text())
    bank,receipt=acquire()
    receipt["comparison"]={}
    for size,seed in plan["tasks"]:
        name=f"x20-{size}-{seed}"
        net=load_checkpoint(root/name/"uniform.pt")
        scores={}
        for d in (1,3,8,12,16):
            x,y=world("language",963100000+d,128,"cuda",depth=d)
            correct=y.argmax(1).tolist()
            state=x[:,0,:16].argmax(1).tolist()
            programs=x[:,1:d+1,16:20].argmax(-1).tolist()
            direct=infer(net,x)[:,:16].argmax(1).tolist()
            # Missing skills cause fallback to the original network, scored explicitly.
            pred=[bank.execute(p,s) for p,s in zip(programs,state)]
            hybrid=[a if b is None else b for a,b in zip(direct,pred)]
            scores[d]=dict(n=len(x),direct=sum(a==b for a,b in zip(direct,correct)),
                assisted=sum(a==b for a,b in zip(hybrid,correct)),fallback=pred.count(None))
        receipt["comparison"][name]=scores
        print("Command transfer",name,scores,flush=True)
        del net
    path=root.parent/("XAVIER20_"+plan["mode"].upper()+"_SKILLS.json")
    path.write_text(json.dumps(receipt,indent=2),encoding="utf-8")


if __name__=="__main__":run(Path(sys.argv[1]))
