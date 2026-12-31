import os,json,hashlib
from pathlib import Path
import torch
from anra_v5.palantiri import GauntletBridge as Bridge
from experiments.meridian import train
from gauntlet.ivil import IvilSubject,run_ivil_self_calibration
from gauntlet.selfcheck import selfcheck
from gauntlet.v4 import run_full_self_calibration

def save(path,data):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(data,allow_nan=False,default=str,indent=1),encoding="utf8")
    tmp.replace(path)

def calibrate(folder):
    for title,f in [("selfcheck",selfcheck),("v4",run_full_self_calibration),("ivil",run_ivil_self_calibration)]:
        data=f()
        save(folder/(title+".json"),data)
        print(title,data.get("calibrated_count"),data["passed"],flush=True)
        if not data["passed"]:raise RuntimeError(data["failures"])

def integrity(stage):
    if stage["has_adapter_error"] or any(v["status"]=="FAIL" and v["test_id"].startswith("I") for v in stage["verdicts"]):
        raise RuntimeError("Live checkpoint integrity gate failed")
    print("Stage 1",stage["counts"],flush=True)

def gate(model,cfg,out):
    device=next(model.parameters()).device
    model.eval()
    @torch.no_grad()
    def probe():
        x=torch.arange(96,device=device).reshape(8,12)
        y=x.clone();y[:,7:]^=255
        delta=(model(x)-model(y)).abs()
        return {"max_future_leak":delta[:,:7].max().item(),"future_sensitivity":delta[:,7:].mean().item()}
    subj=IvilSubject(subject_id=cfg["name"],display_name="Xavier 17",model_family="janus_united",backend_kind="pytorch",
        source_branch="Xavier17-local",source_commit=cfg["source"],device=str(device),actual_param_count=sum(p.numel() for p in model.parameters()),causal_mask_fn=probe)
    iv=Bridge.run_ivil_stage0_kill_gate(subj)
    save(out/"causal.json",iv)
    if not iv["passed"] or iv["causal_mask_status"]!="PASS":raise RuntimeError(iv)
    live=train.qualify(model,cfg,out/"stage0")
    print("Gauntlet stage 0 passed",flush=True)
    integrity(Bridge.run_v4_stage1_checkpoint(live,batch_size=32,out_dir=out/"before"))
    return live
