"""Paired reanalysis of DIA-78. Requires the local Janus training directory."""
import sys, json, gzip, hashlib
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from experiments.nova.neuro_bma import build_wide_world, neuro_bma_predict, load_scout

torch.set_num_threads(1)
source=Path(sys.argv[1])
dest=Path(sys.argv[2])
rows=[]
summary={}
for width,part,g in [(64,"b","g1"),(32,"a","g0")]:
    path=source/"models"/f"scout_{g}.pt"
    model=load_scout(path,device="cpu")
    with gzip.open(source/f"dia78{part}"/"rows.jsonl.gz","rt") as f:
        worlds=[json.loads(s) for s in f]
    for i,world in enumerate(worlds):
        sid=world["sid"]
        x,y,q,t,oracle,_=build_wide_world(sid,world["kind"],width,.15,96,64)
        rng=np.random.default_rng(sid*19+888)
        for null in (False,True):
            a=rng.integers(0,2,96,dtype=np.intp) if null else y
            b=rng.integers(0,2,64,dtype=np.intp) if null else t
            baseline=world["arms"][f"bernoulli{width}_neuro" if null else f"neuro_{g}_passive"]
            frozen=neuro_bma_predict(model,x[:64],a[:64],np.vstack((x[64:],q)))
            wins=int(((frozen["p"][:32]>=.5)==a[64:]).sum())
            accept=wins>=22
            # Ask for 64 new independent replies only when the first certificate fails.
            extra_wins=None
            if not accept:
                extra_rng=np.random.default_rng(sid+53140000)
                extra=extra_rng.integers(0,2,(64,width))
                assert len(np.unique(np.vstack([extra,x,q]),axis=0))==len(extra)+len(x)+len(q)
                labels=extra_rng.integers(0,2,64) if null else (
                    np.array([oracle(u) for u in extra])^(extra_rng.random(64)<.15))
                forecast=neuro_bma_predict(model,x,a,extra)["p"]
                extra_wins=int(((forecast>=.5)==labels).sum())
            second=accept or extra_wins>=40
            rows.append(dict(width=width,seed=sid,null=null,kind=world["kind"],wins=wins,
                extra_wins=extra_wins,second=second,second_brier=baseline["squared"]/64 if second else .25,old_accept=not baseline["abstain_at_50"],accept=accept,
                old_brier=baseline["squared"]/64, brier=baseline["squared"]/64 if accept else .25,
                old_accuracy=baseline["correct"]/64,
                frozen_accuracy=float(((frozen["p"][32:]>=.5)==b).mean())))
    for null in (False,True):
        sub=[r for r in rows if r["width"]==width and r["null"]==null]
        assert len(sub)==72
        summary[f"{width}/{'noise' if null else 'structured'}"]=dict(
            checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            second=sum(r["second"] for r in sub),accepted=sum(r["accept"] for r in sub),old_accepted=sum(r["old_accept"] for r in sub),
            n=len(sub),**{k:float(np.mean([r[k] for r in sub])) for k in ("old_brier","brier","second_brier","old_accuracy","frozen_accuracy")})
    print(summary,flush=True)
dest.write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)+"\n",encoding="utf-8")
