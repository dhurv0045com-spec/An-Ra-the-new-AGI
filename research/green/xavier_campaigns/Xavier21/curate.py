"""Regenerate small pilot tables and paired uncertainty from local, open cases."""
from pathlib import Path
import json,sys
import numpy as np


def read(p):
    return json.loads(p.read_bytes())


def estimates(data,route):
    keys = list(data["20"][route]["domains"])
    def cases(size):
        return np.asarray([data[size][route]["domains"][k]["hits"] for k in keys],dtype=float)
    a,b = cases("20"),cases("50")
    delta = b-a
    rng = np.random.default_rng(214040)
    # Resample within domains and keep both models on the same sampled cases.
    draws = np.mean([rng.choice(row,(4000,len(row))).mean(1) for row in delta],0)
    return dict(size20=float(a.mean()),size50=float(b.mean()),delta=float(delta.mean()),
                case_interval_95=np.quantile(draws,[.025,.975]).tolist(),
                domains={k:dict(small=int(x.sum()),large=int(y.sum()),n=len(x),
                         only20=int((x>y).sum()),only50=int((y>x).sum())) for k,x,y in zip(keys,a,b)})


def main(root):
    summary = read(root/"SUMMARY.json")
    fresh = read(root/"fresh512.json")
    result = dict(comparisons=summary["comparisons"],
        paired_fresh={r:estimates(fresh,r) for r in ("last","protected","backbone")},models={})
    for row in summary["rows"]:
        size = str(row["size"])
        dest = root/f"x21-{size}-2003/x21"
        complete = read(dest/"complete.json")
        last = read(dest/"last.json")
        result["models"][size] = dict(
            cfg=complete["cfg"],parameters=row["parameters"],seconds=row["seconds"],
            selected=row["selected"],hashes=[r["stream"] for r in complete["curve"]],
            fingerprint=complete["last"],counts=complete["counts"],stage1=row["stage1"],
            standard=row["standard"],backbone=row["backbone"],lost=row["lost"],
            tools=[r["standard"]["tools_reach"]["exact"] for r in complete["curve"]],
            goals={k:last["extra"][k]["correct"] for k in ("direct","repair","drift_repair")},
            command4={k:v for k,v in row["command4"].items() if k not in ("hits","held_out")},
            held_out_command4=row["command4"]["held_out"]["correct"],
            large_panel={key:dict(summary=val["summary"],goals=val["goal"],
                   cmd4={k:v for k,v in val["command4"].items() if k!="hits"})
                   for key,val in fresh[size].items() if isinstance(val,dict)})
    return result


if __name__=="__main__":
    out = Path(sys.argv[2])
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(main(Path(sys.argv[1])),indent=2)+"\n",encoding="utf8")
