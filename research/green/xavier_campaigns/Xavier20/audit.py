"""Independent archive audit and paired development estimates. Standard library only."""
import hashlib
import json
import math
import random
import sys
import zipfile
from statistics import mean
from pathlib import Path

OLD=("native","logic","binding","graph","strings")
NEW=("causal","tools","language","shift","trust")


def interval(deltas):
    """Resample case IDs after averaging the same cases across training seeds."""
    values=[mean(v) for v in zip(*deltas,strict=True)]
    rng=random.Random(2017)
    draws=sorted(mean(rng.choices(values,k=len(values))) for _ in range(2000))
    return [round(100*v,3) for v in (mean(values),draws[49],draws[1949])]


def audit(archive,models=None):
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        def get(name):
            return json.loads(z.read(name+".json"))
        p=get("plan")
        assert get("STATUS")["completed"]
        assert get("SUMMARY")["plan"]==p
        arms=p["arms"]
        rows=get("SUMMARY")["rows"]
        assert len(rows)==len(p["tasks"])*len(arms)
        if p["mode"]=="full":
            assert len(rows)==24 and p["seconds"]*p["waves"]>=18000
        for name in ("v4","ivil","selfcheck"):
            assert get("calibration/"+name)["passed"]
        weights=get("WEIGHTS")
        assert len(weights)==1+5*len(p["tasks"])
        if models:
            with zipfile.ZipFile(models) as bundle:
                assert json.loads(bundle.read("WEIGHTS.json"))==weights
                for key,meta in weights.items():
                    h=hashlib.sha256()
                    assert bundle.getinfo(key).file_size==meta["size"]
                    with bundle.open(key) as stream:
                        for block in iter(lambda:stream.read(1048576),b""):h.update(block)
                    assert h.hexdigest()==meta["sha256"],key
        paired={}
        lanes=[0.]*p["gpus"]
        stages={}
        baseline=get("solver")
        for i,(size,seed) in enumerate(p["tasks"]):
            prefix=f"x20-{size}-{seed}/"
            done=get(prefix+"complete")
            prior=get(prefix+"boundary")
            assert done["cfg"]["source"]==p["source"] and done["boundary"]==prior["weights"]
            assert done["seconds"]>=p["seconds"] and done["parameters"]>size*10**6
            lanes[i%p["gpus"]]+=done["seconds"]
            assert get(prefix+"causal")["passed"]
            assert get(prefix+"stage0/GAUNTLET_GPU_SCORECARD")["counts"]["PASS"]>=9
            stages[prefix]=get(prefix+"stage2/score")["counts"]
            assert not stages[prefix]["ADAPTER_ERROR"]
            for arm in arms:
                rec=get(prefix+arm)
                row=next(v for v in rows if (v["arm"],v["size"],v["seed"])==(arm,size,seed))
                assert rec["reload"] and not rec["checks"]["ADAPTER_ERROR"]
                assert sum(done["counts"][arm].values())==done["tail"]
                one,two=done["graph_depth"][arm]
                assert one+two==done["counts"][arm]["graph"] and two==(one+two)//4
                if p["mode"]!="smoke":assert two>0
                for name,domains in (("old",OLD),("new",NEW)):
                    scores=[sum(rec["skills"][k]["hits"])/p["n"] for k in domains]
                    assert abs(mean(scores)-row[name+"_after"])<1e-8
                assert row["lost"]==sum(a and not b for k in OLD for a,b in
                    zip(prior["skills"][k]["hits"],rec["skills"][k]["hits"],strict=True))
                for key,v in rec["native"].items():
                    assert v["history"]==[w.bit_count() for w in v["words"]]
                    assert v["correct"]==sum(v["history"])
                    assert all(len(set(a))==len(a)==3 for a in v["purchases"])
                for key,v in rec["combined"].items():
                    actual=rec["native"][key]
                    assert [list(a) for a in zip(*v["queries"])]==actual["purchases"]
                    assert v["direct"]["correct"]==actual["correct"]
                    if key.endswith("/fixed"):
                        assert v["solver"]["correct"]==baseline[key]["correct"]
                c=rec["challenge"]
                assert c["oracle_search"]["correct"]==p["n"]
                vals=paired.setdefault(f"{size}/{arm}",{})
                for name,a,b in [
                    ("planning_minus_random_distinct",c["repair"]["hits"],c["random_distinct"]),
                    ("repair_minus_frozen",c["drift_repair"]["hits"],c["drift_frozen"]["hits"]),
                    ("composed_minus_direct",c["command_step_3"]["hits"],c["command_direct_3"]["hits"])]:
                    vals.setdefault(name,[]).append([u-v for u,v in zip(a,b,strict=True)])
        results={k:{m:interval(v) for m,v in block.items()} for k,block in paired.items()}
        return dict(mode=p["mode"],archive_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
                    lane_seconds=lanes,branches=len(rows),verified_weights=len(weights) if models else 0,
                    stage2=stages,case_bootstrap_pp=results,janus=get("janus")["summary"])


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Run without -O to enable audit checks.")
    print(json.dumps(audit(*sys.argv[1:]),indent=2))
