"""Post-hoc G8 stress test. Only first actions scored, no realized payoff inference."""
from dataclasses import replace
import sys, json, random
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"gen_c_v10_nextgen"))
from grounded_voc_and_gauntlet_v2 import (GroundedVoCSystem, exact_voi_action_and_margin,
                                         build_zero_overlap_counterfactual_splits)

def shortcut(w):
    if w.cost/w.r_correct < .435:
        return "QUERY"
    if abs(2*w.p0-1)<.25:
        return "ABSTAIN"
    return "ANSWER:A" if w.p0>.5 else "ANSWER:B"

def stress(template):
    cases=[]
    for i in range(60,91):
        for j in range(5,86):
            pair=[]
            for q in [.55,.96]:
                a,m,_=exact_voi_action_and_margin(i/100,j/100,q,1.,1.,.25)
                if m<.03:
                    break
                uid=f"stress-{i}-{j}"
                pair.append(replace(template,pair_id=uid,side=str(q),pair_type="q_flip",
                                    p0=i/100,cost=j/100,q_sensor=q,r_correct=1.,r_wrong=1.,
                                    r_abstain=.25,opt_action=a,canonical_h=uid+str(q)))
            if len(pair)==2 and pair[0].opt_action!=pair[1].opt_action:
                cases.append(pair)
    return random.Random(232).sample(cases,96)

def measure(pairs,policy):
    rows=[[policy(w)==w.opt_action for w in pair] for pair in pairs]
    return dict(both=sum(map(all,rows)),sides=sum(map(sum,rows)),pairs=len(rows))

if __name__=="__main__":
    results=[]
    for seed in [7,19,41]:
        train,test,_=build_zero_overlap_counterfactual_splits(seed=seed,n_train_pairs=240,n_confirm_pairs=96)
        panel=stress(test[0][0])
        assert not {(w.p0,w.cost,w.q_sensor) for pair in train+test for w in pair}.intersection(
            (w.p0,w.cost,w.q_sensor) for pair in panel for w in pair)
        model=GroundedVoCSystem(seed=seed)
        model.train_phase1_pure_ce(train,epochs=120)
        model.train_phase2_rlvr_grpo(train,epochs=220)
        before=model.weight_sha256()
        row=dict(seed=seed,weights=before)
        for name,pairs in [('original',test),('stress',panel)]:
            row[name]=dict(rule=measure(pairs,shortcut),fit=measure(pairs,lambda w:model.evaluate_world(w)['act0']))
        assert model.weight_sha256()==before
        print(row)
        results.append(row)
    (here/'sensor.json').write_text(json.dumps(results,indent=2)+'\n')
