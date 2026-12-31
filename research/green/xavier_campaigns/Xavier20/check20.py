from pathlib import Path
import torch,json,hashlib,os
from torch.nn import functional as F
from anra_v5.planthir.gauntlet_bridge import GauntletBridge as Bridge
from gauntlet.ivil import IvilSubject,run_ivil_self_calibration
from gauntlet.selfcheck import selfcheck
from gauntlet.v4 import run_full_self_calibration
from tasks19 import batch
from model19 import metrics

def digest():
    h=hashlib.sha256()
    root=Path(__file__).resolve().parent
    for p in sorted(root.rglob("*.py"),key=lambda p:p.as_posix()):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(p.read_text(encoding="utf-8-sig").encode())
    return h.hexdigest()
def save(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    partial=path.with_suffix(".new")
    partial.write_text(json.dumps(obj,allow_nan=False,default=str),encoding="utf8")
    partial.replace(path)
def read(path):return json.loads(path.read_text(encoding="utf8"))
def calibrate(root):
    for key,fn in [("selfcheck",selfcheck),("v4",run_full_self_calibration),("ivil",run_ivil_self_calibration)]:
        data=fn()
        save(root/(key+".json"),data)
        print(key,data.get("calibrated_count"),data["passed"],flush=True)
        if not data["passed"]:raise RuntimeError(key)
def fixture():
    data={}
    for tag,seed in [("train",9015),("eval",9016)]:
        x,y=batch("binding",seed,32,"cpu")
        rows=[]
        for i,(table,result) in enumerate(zip(x,y)):
            q=table[-1,:16].argmax().item()
            seen={int(row[:16].argmax()):int(row[16:32].argmax()) for row in table[:-1] if row[32]}
            rows.append(dict(parent_id=f"{tag}/{i}",prompt=table.tolist(),gold=str(result.argmax().item()),oracle_expected=str(seen[q])))
        data[tag]=rows
    return data
def adapter(model,name):
    @torch.no_grad()
    def numeric(prompts):
        raw=[list(str(p).encode()[-9:]) or [0] for p in prompts]
        x=torch.tensor([[0]*(9-len(w))+w for w in raw],device="cuda")
        out=[]
        for group in x.split(8):
            p=model(F.pad(group,(0,0,0,8-len(group))))
            out+=p[:len(group),-1,0].sigmoid().cpu().tolist()
        return out
    return Bridge.build_live_adapter(model_id=name,architecture_id="xavier20",module=model,device="cuda:0",
                 io_contract="numeric_readout",predict_numeric_fn=numeric,batch_size=8)
def preflight(model,name,path):
    model.eval()
    live=adapter(model,name)
    @torch.no_grad()
    def causal():
        x=torch.arange(36,device="cuda").reshape(3,12)
        y=x.clone();y[:,7:]^=255
        delta=(model(x)-model(y)).abs()
        return dict(max_future_leak=delta[:,:7].max().item(),future_sensitivity=delta[:,7:].mean().item())
    subj=IvilSubject(subject_id=name,display_name="Xavier 20",model_family="xavier20",backend_kind="pytorch",
         source_branch="anra-hexcore",source_commit=digest(),device="cuda:0",
         actual_param_count=sum(p.numel() for p in model.parameters()),causal_mask_fn=causal)
    iv=Bridge.run_ivil_stage0_kill_gate(subj)
    save(path/"causal.json",iv)
    if not iv["passed"] or iv["causal_mask_status"]!="PASS":raise RuntimeError(iv["kill_reasons"])
    x,y=batch("native",80414,8,"cuda")
    gx,_=batch("graph",80414,8,"cuda")
    tx,_=batch("tools",80414,8,"cuda")
    def grad(mode):
        model.zero_grad(set_to_none=True)
        k=2 if mode=="micro" else 1
        for a,b,g,t in zip(x.chunk(k),y.chunk(k),gx.chunk(k),tx.chunk(k)):
            v=model.halt(g[:,-1,:16],g[:,0,:16]).square().mean()
            u=model.effects(t).square().mean()
            ((metrics(model(a),b)[0].mean()+v+u)/k).backward()
        return torch.cat([p.grad.detach().reshape(-1) for p in model.parameters() if p.requires_grad])
    result=Bridge.run_v4_stage0_preflight(live,dataset=fixture(),
         loss_fn=lambda w:F.binary_cross_entropy_with_logits(w,w.new_tensor([0.,1.,0.,1.])),
         train_step_fn=grad,out_dir=path/"stage0",fail_fast=True)
    model.zero_grad(set_to_none=True)
    print(name,"preflight",result["counts"],flush=True)
    if not result["passed"] or result["counts"]["PASS"]<9:raise RuntimeError(str(result["verdicts"])[-1050:])
def postflight(model,name,path):
    model.eval()
    r=Bridge.run_v4_stage1_checkpoint(adapter(model,name),batch_size=8,out_dir=path/"stage1")
    print(name,"checkpoint",r["counts"],flush=True)
    if r["has_adapter_error"] or any(v["status"]=="FAIL" and v["test_id"].startswith("I") for v in r["verdicts"]):
        raise RuntimeError("Checkpoint integrity failure")
    return r["counts"]
