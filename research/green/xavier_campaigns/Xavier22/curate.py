"""Recreate the cross-version report from the two local GPU pilots. No training."""
from pathlib import Path
import sys,json,hashlib
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def compare(a,b):
    if a["n"]!=b["n"]:
        raise ValueError("Different sample sizes")
    pairs = {}
    rng = np.random.default_rng(220055)
    samples = []
    for key,x in a["domains"].items():
        y = b["domains"][key]
        gap = np.array(y["hits"])-x["hits"]
        samples.append(rng.choice(gap,(4000,len(gap))).mean(1))
        pairs[key] = dict(old=x["correct"],new=y["correct"],gains=int((gap>0).sum()),
                          losses=int((gap<0).sum()),n=len(gap))
    return dict(earlier=a["summary"]["balanced"],later=b["summary"]["balanced"],
                case_interval=np.quantile(np.mean(samples,0),[.025,.975]).tolist(),domains=pairs)


def native(data):
    return {f"{policy}/{rate}":sum(data["native"][f"{panel}/{rate}/{policy}"]["correct"]
            for panel in ("rare","alternating","third")) for rate in (0,15,30) for policy in ("fixed","random","active")}


def study(old,new):
    messages = read(new/"messages.json")
    rows = messages.pop("rows")
    messages.update(corridors=len(rows),solved={k:sum(r[k]["solved"] for r in rows)
                     for k in ("planner","recurrent","frozen","feedforward")})
    summary = read(new/"matched/SUMMARY.json")
    extra = read(new/"matched/extra-2003-x22.json")
    results = dict(temporal=messages,seed=2003,updates=1600,presentations=76800,
                   size_interval=extra["metrics"]["last"]["case_interval_95"],models={})
    for size in (20,50):
        previous = old/f"matched/x21-{size}-2003/x21"
        folder = new/f"matched/x22-{size}-2003/x22"
        a = read(old/"matched/fresh512.json")[str(size)]
        b = extra["receipts"][str(size)]
        ledger = read(folder/"complete.json")
        before = read(previous/"complete.json")
        for r,t in zip(ledger["curve"],before["curve"],strict=True):
            if (r["step"],r["stream"],r["counts"])!=(t["step"],t["stream"],t["counts"]):
                raise ValueError("Unmatched training streams")
        row = next(r for r in summary["rows"] if r["size"]==size)
        patch = read(folder/"retested.json")
        for label in ("last","replication"):
            for k,t in b[label]["domains"].items():
                if k!="tools" and t!=patch[label]["domains"][k]:
                    raise ValueError("Regression outside tools")
        fallback = read(folder/"fallback.json")
        plain = sum(v["selected"] for v in fallback["tasks"].values())/(10*fallback["n"])
        guard = {s:{k:{m:sum(r[s][k][m] for r in b["guard"].values())
                 for m in ("accepted","wrong")} for k in ("fixed","calibrated")} for s in ("fresh","stress")}
        results["models"][size] = dict(params=ledger["parameters"],source=ledger["cfg"]["source"],
           milestone_hashes=[r["stream"] for r in ledger["curve"]],weights=ledger["last"],curve=row["standard"],
           selected=ledger["best_step"],losses=row["lost"],stage1=ledger["stage1"],stage2=summary["comparisons"][0]["stage2"],
           paired=compare(a["last"],b["last"]),paired_repaired=compare(a["last"],patch["last"]),
           plain=compare(a["backbone"],b["plain"]),fallback=plain,network=b["backbone"]["summary"],
           native_before=native(read(previous/"last.json")),native_after=native(read(folder/"last.json")),
           calibration=guard,tools=read(folder/"policy.json"),
           performance={tag:dict(balanced=data["summary"]["balanced"],goal=data["goal"],commands=data["command4"]["correct"])
              for tag,data in {**{k:b[k] for k in ("last","replication","backbone","plain")},
                               "repaired":patch["last"],"repaired_replication":patch["replication"]}.items()})
    return results


if __name__=="__main__":
    out = Path(sys.argv[3])
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(study(Path(sys.argv[1]),Path(sys.argv[2])),indent=2)+"\n",encoding="utf8")
