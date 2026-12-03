"""Rebuild paired factorial and scale contrasts from recorded family endpoints."""
import itertools
import math
import random
from pathlib import Path
import json
from statistics import mean


def read(p):return json.loads(p.read_text(encoding="utf-8"))


def endpoints(directory,v):
    values={}
    for line in (directory/Path(v["predictions"]).name).read_text().splitlines():
        r=json.loads(line)
        if not r["answerable"]:continue
        k=r["family_id"]
        values[k]=values.get(k,True) and r["prediction"]==r["gold"]
    return values


def interval(differences):
    vals=list(differences)
    if not vals:return None
    rng=random.Random(18271)
    sample=sorted(mean(rng.choices(vals,k=len(vals))) for _ in range(1000))
    return {"families":len(vals),"mean":mean(vals),"paired_family_95pct":[sample[24],sample[974]]}


def analyze(root):
    by_seed={}
    widths={}
    counts={}
    for f in (root/"jobs").glob("*/result.json"):
        if not (f.parent/"done.json").exists():continue
        r=read(f);j=r["job"];v=r["value"];kind=j["kind"]
        status=v.get("status","RECORDED")
        counts[(kind,status)]=counts.get((kind,status),0)+1
        if kind=="factorial":
            cell=(v["data"]=="fresh",v["algorithm"]=="structured",v["model_arm"]=="continuous")
            by_seed.setdefault(j["seed"],{})[cell]=endpoints(f.parent,v)
        elif kind=="scale_confirm":
            widths.setdefault((j["seed"],j["arm"],j["budget"]),{})[j["size"]]=endpoints(f.parent,v)
    out={"status_counts":{a+"/"+b:n for (a,b),n in counts.items()},"factorial":{},"scale":{}}
    for s in (7,19,41):
        cells=by_seed.get(s,{})
        if len(cells)!=8:
            out["factorial"][s]={"missing_cells":[str(c) for c in itertools.product((False,True),repeat=3) if c not in cells]}
            continue
        keys=set(next(iter(cells.values())))
        if any(set(v)!=keys for v in cells.values()):raise ValueError("unpaired factorial families")
        effects={}
        for size in (1,2,3):
            for dims in itertools.combinations(range(3),size):
                name="×".join(("data","algorithm","architecture")[d] for d in dims)
                effects[name]=interval(sum(math.prod(1 if cell[d] else -1 for d in dims)*int(values[k]) for cell,values in cells.items())/2**(3-size) for k in sorted(keys))
        out["factorial"][s]=effects
    for (seed,arm,budget),pair in widths.items():
        if len(pair)<2:
            value={"missing_size":sorted({"small","large"}-pair.keys())}
        else:
            if pair["small"].keys()!=pair["large"].keys():raise ValueError("unpaired scale families")
            value=interval(int(pair["large"][k])-int(pair["small"][k]) for k in sorted(pair["small"]))
        out["scale"][f"{seed}/{arm}/{budget}"]=value
    return out
