"""Recompute Xavier 19 metrics from the archive. Run with Python 3.10+ and NumPy."""
import json,zipfile,csv,hashlib,sys
from pathlib import Path
from statistics import mean
import numpy as np

D=Path(__file__).resolve().parent
path=Path(sys.argv[1]) if len(sys.argv)>1 else D.parent/"XAVIER19_RESULTS.zip"
z=zipfile.ZipFile(path)
get=lambda p:json.loads(z.read(p+".json"))
s=get("SUMMARY")
plan=get("plan")
assert z.testzip() is None and plan==s["plan"] and len(s["rows"])==18
assert all(get("calibration/"+k)["passed"] for k in ("v4","ivil","selfcheck"))
old="native logic binding graph strings".split()
new="causal tools language shift trust".split()
panels="rare third alternating".split()
hist=json.loads((D/"matched_history.json").read_text())
assert len(hist)==18 and all(v["solver"]==get("solver")[k]["history"] for k,v in hist.items())
def export(name,rows):
    with (D/(name+".csv")).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
def corrected_depth(graph_index):
    # Zero-based per-arm graph minibatch counter, independent of tail step or seed.
    return 2 if graph_index%4==3 else 1
def metrics(x):
    return dict(**x,balanced=(x["old_after"]+x["new_after"])/2,
                other_old=mean(x["task_"+k] for k in old if k!="graph"),
                updates=x["common"]+x["extra"])
rows=[];schedule=[];detail=[];trans=[];native={};times=[0,0]
for i,(size,seed) in enumerate(plan["tasks"]):
    p=f"x19-{size}-{seed}/"
    c=get(p+"complete")
    prior=get(p+"boundary")
    assert c["boundary"]==prior["weights"] and c["cfg"]["source"]==plan["source"]
    assert c["seconds"]>=plan["seconds"] and c["gpu"]=="Tesla T4"
    times[i%plan["gpus"]]+=c["seconds"]
    assert get(p+"causal")["passed"]
    for stage in ("stage0/GAUNTLET_GPU_SCORECARD","stage2/score"):
        counts=get(p+stage)["counts"]
        assert not counts["FAIL"] and not counts["ADAPTER_ERROR"]
    for arm in plan["arms"]:
        r=next(x for x in s["rows"] if (x["size"],x["seed"],x["arm"])==(size,seed,arm))
        meta=dict(size=size,seed=seed,arm=arm)
        rec=get(p+arm)
        assert rec["reload"] and not rec["checks"]["FAIL"] and not rec["checks"]["ADAPTER_ERROR"]
        assert sum(c["counts"][arm].values())==c["tail"]==r["extra"]
        if arm!="focus":
            # OLD index 3 every fifth replay. Adaptive odd cycles are quality-based.
            steps=list(range(15,c["tail"],40 if arm=="adaptive" else 20))
            assert len(steps)==c["counts"][arm]["graph"]  # no extra quality-selected graph steps
            d2=sum(((seed*100000+60000000+t)//4)%4==0 for t in steps)
            fixed=sum(corrected_depth(j)==2 for j in range(len(steps)))
            assert fixed==len(steps)//4 and (arm!="adaptive" or d2==0)
            schedule.append(dict(**meta,graph_batches=len(steps),fresh_per_batch=48 if arm=="uniform" else 24,
                                 fresh_depth2_batches=d2,proposed_depth2_batches=fixed))
        sk=rec["skills"]
        for k,v in sk.items():
            assert v["n"]==128 and r["task_"+k]==v["correct"]/128
            if "hits" in v: assert sum(v["hits"])==v["correct"]
            detail.append(dict(**meta,task=k,**{key:v.get(key) for key in ["n","correct","accepted","accepted_correct","brier"]}))
        for label,ks in [("old",old),("new",new)]:
            for when,obj in [("before",prior["skills"]),("after",sk)]:
                assert r[label+"_"+when]==mean(obj[k]["correct"]/128 for k in ks)
        assert r["lost"]==sum(a and not b for k in old for a,b in zip(prior["skills"][k]["hits"],sk[k]["hits"]))
        nt=rec["native"]
        native[size,seed,arm]=nt
        assert len(nt)==54
        for k,v in nt.items():
            assert v["correct"]==sum(v["history"]) and v["history"]==[w.bit_count() for w in v["words"]]
            assert len(v["purchases"])==len(v["history"])==128 and v["n"]==1024
            assert all(len(q)==len(set(q))==3 for q in v["purchases"])
            trans.append(dict(**meta,panel=k,**{key:v[key] for key in ["n","correct","confidence","brier"]}))
        for rate in (0,15,30):
            for policy in ("fixed","random","active"):
                assert r[policy+str(rate)]==mean(nt[f"{k}/{rate}/{policy}"]["correct"]/1024 for k in panels)
        rows.append(metrics(r))
arms=[]
for m in s["means"]:
    group=[r for r in rows if r["size"]==m["size"] and r["arm"]==m["arm"]]
    assert len(group)==3
    assert all(abs(mean(r[k] for r in group)-m[k])<1e-9 for k in m if k!="arm")
    arms.append(metrics(m))
for name,items in [("runs",rows),("means",arms),("replay",schedule),("skills",detail),("transfer",trans)]:export(name,items)
rng=np.random.default_rng(1919)
def interval(diff):
    # Three panels sampled separately, preserve all 8 answers and all seeds in each history.
    draws=np.zeros(10000)
    for v in diff:
        draws+=v[rng.integers(0,128,(10000,128))].mean(axis=1)/3
    return [float(x) for x in (diff.mean(),*np.quantile(draws,[.025,.975]))]
matched={}
for rate in (0,15,30):
    def previous(prefix):
        return np.array([np.mean([v for name,v in hist[f"{k}/{rate}/fixed"].items() if name.startswith(prefix)],axis=0) for k in panels])*12.5
    def current(policy):
        return np.array([[native[20,i,"uniform"][f"{k}/{rate}/{policy}"]["history"] for k in panels] for i in plan["seeds"]]).mean(axis=0)*12.5
    vals={"x17_rehearsal":previous("x17-"),"x18_solver":previous("solver"),"x18_shared":previous("shared-"),
          **{k:current(k) for k in ("fixed","active","random")}}
    matched[rate]={k:float(v.mean()) for k,v in vals.items()}
    matched[rate]["active_minus_random_pp"]=interval(vals["active"]-vals["random"])
    matched[rate]["fixed_minus_shared_pp"]=interval(vals["fixed"]-vals["x18_shared"])
out=dict(archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source=plan["source"],entries=len(z.namelist()),
         weights=[n for n in z.namelist() if n.endswith((".pt",".safetensors",".pth"))],seconds=times,matched_percent=matched)
(D/"audit.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out))
for r in arms:print(r["size"],r["arm"],*[round(r[k]*100,3) for k in ("balanced","other_old")],round(r["updates"]),r["lost"])
z.close()
