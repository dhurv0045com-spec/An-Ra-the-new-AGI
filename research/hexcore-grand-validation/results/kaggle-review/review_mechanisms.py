"""Recompute the exported follow-up mechanism contrasts without training or checkpoint loads."""
import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_runs(path):
    with ZipFile(path) as z:
        names = z.namelist()
        member, = [n for n in names if n.endswith("/hexcore_followup/mechanisms.json")]
        payload = z.read(member)
        report = json.loads(payload)
        runs = report["runs"]
        cache = {}
        for name in names:
            if "/hexcore_followup/fits/" in name and name.endswith(".json"):
                x = json.loads(z.read(name))
                k = x["key"]
                digest = hashlib.sha256(json.dumps(k,sort_keys=True).encode()).hexdigest()
                assert Path(name).stem == digest
                cache[k["architecture"], k["aligned"], k["seed"]] = x["run"]
        assert len(runs) == len(cache) == 12
        for r in runs:
            assert cache[r["architecture"],r["aligned"],r["seed"]] == r
    return report, hashlib.sha256(payload).hexdigest()


def key(row):
    return (row["world"],row["family"],row["case"],row["depth"],row["policy"])


def measure(row):
    t = row["target"]
    raw = row["raw_predictions"]
    v = row["verifier"]
    c = v["certified"]
    m = dict(conjunction=float(raw==[t,t]), first_correct=float(raw[0]==t),
             renderer_agreement=float(raw[0]==raw[1]), alignment_margin=row["alignment_margin"],
             raw=float(v["raw"]==t), guided=float(v["guided"]==t), sham=float(v["sham"]==t),
             candidate_recall=float(v["candidate_recall"]), certified=float(c is not None),
             singleton_else_raw=float((v["raw"] if c is None else c)==t))
    # Saved panels contain singleton or all-16 masks only. Under a uniform random
    # state ranking the true state is in the top four with probability 4/16,
    # or is the top choice with probability 1/16 in an unconstrained row.
    assert v["feasible_count"] in (1,16)
    m["random_ranking_expected"] = (4 if c is not None else 1)/16
    m["guided_minus_random_expected"] = m["guided"]-m["random_ranking_expected"]
    assert m["conjunction"]==row["both_correct"]
    assert c is None or c==t
    m["guided_minus_raw"]=m["guided"]-m["raw"]
    m["guided_minus_sham"]=m["guided"]-m["sham"]
    for switch, pr in row["ablations"].items():
        m[switch+"_flip"]=sum(a!=b for a,b in zip(pr,raw))/2
        m[switch+"_conjunction_delta"]=float(pr==[t,t])-m["conjunction"]
    return m


def analyze(path, out):
    out.mkdir(parents=True,exist_ok=True)
    report,sha=read_runs(path)
    data={}
    fitrows=[]
    strata=defaultdict(list)
    by_world=[]
    per_case=set()
    seeds=report["config"]["seeds"]
    for run in report["runs"]:
        arm, aligned, seed = run["architecture"],run["aligned"],run["seed"]
        observations=run["observations"]
        rows={key(v): v for v in observations}
        assert len(rows)==len(observations)==512
        if per_case:
            assert set(rows)==per_case
        else:
            per_case=set(rows)
        m={k:measure(v) for k,v in rows.items()}
        data[arm,aligned,seed]=m
        freq=Counter(v["raw_predictions"][0] for v in rows.values())
        world_rows=defaultdict(list)
        for k,v in rows.items():
            w,f,c,d,p=k
            certainty="unique" if v["verifier"]["certified"] is not None else "ambiguous"
            strata[arm,aligned,f,d,p,certainty].append(m[k])
            world_rows[w,f].append(m[k])
        def avg(values):
            return {k:float(np.mean([v[k] for v in values])) for k in values[0]}
        fitrows.append(dict(arm=arm,aligned=aligned,seed=seed,parameters=run["parameters"],
                            cases=len(m),predicted_states=len(freq),modal_state_count=max(freq.values()),
                            **avg(list(m.values()))))
        for (w,f),vs in world_rows.items():
            by_world.append(dict(arm=arm,aligned=aligned,seed=seed,world=w,family=f,**avg(vs)))
    # Identical case targets are required to compare architectures and seed fits.
    target_lists=[{key(v):v["target"] for v in r["observations"]} for r in report["runs"]]
    assert all(t==target_lists[0] for t in target_lists)
    def widewrite(name, rows):
        allcols=dict.fromkeys(k for row in rows for k in row)
        write(out/name, [allcols | r for r in rows])
    widewrite("mechanism_fits.csv",fitrows)
    widewrite("mechanism_worlds.csv",by_world)
    widewrite("mechanism_strata.csv",[
        dict(arm=a,aligned=b,family=f,depth=d,policy=p,certainty=t,seed_case_count=len(v),**avg(v))
        for (a,b,f,d,p,t),v in sorted(strata.items())])

    worlds=sorted({(k[1],k[0]) for k in per_case})
    world_keys=[[k for k in sorted(per_case) if k[0]==w and k[1]==f] for f,w in worlds]
    assert len(world_keys)==32 and all(len(x)==16 for x in world_keys)
    # Same bootstrap worlds and seeds in all arms; preserve the eight worlds per family.
    rng=np.random.default_rng(20261203)
    nboot=10000
    bootseed=rng.integers(0,len(seeds),size=(nboot,len(seeds)))
    bootworld=np.column_stack([rng.integers(8*i,8*(i+1),size=(nboot,8)) for i in range(4)])
    def metric(arm, aligned, metric):
        return np.array([[np.mean([data[arm,aligned,seed][k][metric] for k in ks])
                          for ks in world_keys] for seed in seeds])
    contrasts=[]
    def contrast(name, unit, arr):
        effects=arr.mean(axis=1)
        boots=arr[bootseed[:,:,None],bootworld[:,None,:]].mean(axis=(1,2))
        lo,hi=np.quantile(boots,[.025,.975])
        signs=np.array(list(itertools.product((-1,1),repeat=len(seeds))))
        p=float(np.mean(np.abs((signs*effects).mean(1))>=abs(arr.mean())-1e-14))
        vals=dict(contrast=name,unit=unit,mean=float(arr.mean()),bootstrap_low=float(lo),
                  bootstrap_high=float(hi),paired_seed_signflip_p=p)
        vals.update({f"seed_{s}":float(e) for s,e in zip(seeds,effects)})
        contrasts.append(vals)
    for metric_name in ("conjunction","alignment_margin"):
        unit="fraction" if metric_name=="conjunction" else "cosine_margin"
        r0,r1,q0,q1=[metric(a,b,metric_name) for a,b in
                      (("rope",False),("rope",True),("qios",False),("qios",True))]
        for name,arr in (("qios_minus_rope_off",q0-r0),("qios_minus_rope_on",q1-r1),
                        ("alignment_in_rope",r1-r0),("alignment_in_qios",q1-q0),
                        ("interaction",(q1-q0)-(r1-r0))):
            contrast(metric_name+"_"+name,unit,arr)
    arms=list(itertools.product(("qios","rope"),(False,True)))
    for m in ("guided_minus_raw","guided_minus_sham","guided_minus_random_expected"):
        contrast(m+"_all", "fraction",np.mean([metric(a,b,m) for a,b in arms],axis=0))
    for name in ("disable_state_transport","disable_hexcore","disable_attention","invert_router"):
        for what in ("conjunction_delta","flip"):
            contrast(name+"_"+what+"_qios","fraction",
                     (metric("qios",False,name+"_"+what)+metric("qios",True,name+"_"+what))/2)
    write(out/"mechanism_contrasts.csv",contrasts)
    for r in contrasts:
        print(r["contrast"], " ".join(f"{r[key]:+.5f}" for key in ("mean","bootstrap_low","bootstrap_high","paired_seed_signflip_p")))
    print("Payload SHA256",sha)
    for a,b in arms:
        sub=[r for r in fitrows if r["arm"]==a and r["aligned"]==b]
        print(a,b, {k:round(np.mean([r[k] for r in sub]),5) for k in
                  ("conjunction","alignment_margin","raw","guided","sham","candidate_recall","certified","renderer_agreement","singleton_else_raw")})
    sub=defaultdict(list)
    for (a,b,f,d,p,t),v in strata.items():
        for group in (p,t,f,d): sub[group].extend(v)
    for k,vals in sub.items():
        print(k,{x:round(np.mean([r[x] for r in vals]),5) for x in
                 ("raw","guided","sham","conjunction","candidate_recall","certified","singleton_else_raw")})
    print([(r["arm"],r["aligned"],r["seed"],r["parameters"],r["predicted_states"],r["modal_state_count"]) for r in fitrows])


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args=p.parse_args()
    analyze(args.archive,args.out)
