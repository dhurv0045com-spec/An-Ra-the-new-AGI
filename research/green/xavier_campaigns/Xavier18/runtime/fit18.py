"""Self-supervised fit on observations. Query answers are evaluation-only."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import sys,time,math,json
from pathlib import Path
import torch
from xavier17 import load_model
from worker import digest,fingerprint,write
from gates import save
from neural18 import ContextModel,demonstrations,export_model,restore_model
from belief18 import encode
from checks18 import preflight,postflight
from protocol18 import run_suite

def setup(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.matmul.allow_tf32=False

def fit(ref,out,seed=1801,arm="shared",steps=512,batch=32):
    setup(seed)
    out.mkdir(exist_ok=True,parents=True)
    base=load_model(ref)
    model=ContextModel(base,arm).cuda()
    cfg=dict(name=f"X18-{seed}-{arm}",source=digest(),base=fingerprint(base),seed=seed,
        arm=arm,steps=steps,batch=batch,parameters=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    print(cfg,flush=True)
    live=preflight(model,cfg["name"],cfg["source"],out)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.0005)
    losses=[]
    start=time.monotonic()
    saved=out/"resume.pt"
    if saved.exists():
        data=torch.load(saved,map_location="cpu",weights_only=True)
        if data["cfg"]!=cfg:raise ValueError("Resume source or settings changed")
        model.load_state_dict(data["state"]["prior"],strict=False)
        opt.load_state_dict(data["opt"])
        losses=data["losses"]
    model.train()
    for i in range(len(losses),steps):
        obs=demonstrations(seed*100000+i,batch,"cuda")
        ev=encode(obs)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=.0006*(.6+.4*math.cos(math.pi*i/steps))
        loss=model.loss(ev)
        if not torch.isfinite(loss):raise ArithmeticError(f"Invalid loss at {i}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
        if (i+1)%128==0 or i+1 in (1,steps):
            print(cfg["name"],i+1,"NLL",round(sum(losses[-128:])/len(losses[-128:]),5),
                  round(time.monotonic()-start,1),"s",flush=True)
            write(saved,dict(cfg=cfg,state=export_model(model),opt=opt.state_dict(),losses=losses))
    model.eval()
    postflight(live,out)
    if fingerprint(base)!=cfg["base"]:raise RuntimeError("Protected base changed")
    write(out/"adapter.pt",dict(cfg=cfg,state=export_model(model)))
    loaded=restore_model(base,torch.load(out/"adapter.pt",map_location="cpu",weights_only=True)["state"],"cuda")
    if fingerprint(model)!=fingerprint(loaded):raise RuntimeError("Checkpoint mismatch")
    with torch.no_grad():
        ev=encode(demonstrations(9050111,8,"cuda"))
        torch.testing.assert_close(model(ev),loaded(ev),atol=0,rtol=0)
    save(out/"fit.json",dict(cfg=cfg,losses=losses,protected=True,reload=True,
        weight_digest=fingerprint(loaded),seconds=time.monotonic()-start))
    return loaded

def evaluate(ref,root,seed,steps,n):
    arms={arm:fit(ref,root/f"{seed}-{arm}",seed,arm,steps) for arm in ["shared","features"]}
    net=arms["shared"]
    arms["no_backbone"]=lambda ev:net(ev,disable_backbone=True)
    rows=run_suite({"reference":net.base},arms,"cuda",seed=610100000,n=n)
    save(root/f"dev-{seed}.json",rows)

if __name__=="__main__":
    ref,out,seed,steps,n=sys.argv[1:]
    evaluate(Path(ref),Path(out),int(seed),int(steps),int(n))
