"""One matched arm on a single visible GPU. Resume only checkpoints of the same study."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import sys,time,math,json,hashlib
from pathlib import Path
import torch
import gates,worlds,score
from xavier17 import Xavier17,load_model,rank_loss,united

def digest():
    h=hashlib.sha256()
    for p in sorted(Path(__file__).parent.rglob("*.py"),key=lambda p:p.as_posix()):
        h.update(p.relative_to(Path(__file__).parent).as_posix().encode())
        h.update(p.read_text(encoding="utf-8-sig").encode())
    return h.hexdigest()

def write(path,state):
    tmp=path.with_suffix(".new")
    torch.save(state,tmp)
    tmp.replace(path)

def fingerprint(model):
    h=hashlib.sha256()
    for t in model.state_dict().values():
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def run(folder,seed,arm,steps,per,deadline):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(seed)
    dev=torch.device("cuda:0")
    name=f"x17-{seed}-{arm}"
    out=folder/name
    out.mkdir(exist_ok=True,parents=True)
    cfg=dict(seed=seed,arm="united",course="corrupt",width=512,depth=6,source=digest(),
        name=name,regime=arm,batch=64,steps=steps,per=per)
    print(name,torch.cuda.get_device_name(),steps,"updates",flush=True)
    model=Xavier17().to(dev)
    live=gates.gate(model,cfg,out)
    opt=torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.01)
    saved=out/"resume.pt"
    mid=out/"boundary.json"
    def snapshot(path,i):
        write(path,dict(cfg=cfg,model=model.state_dict(),opt=opt.state_dict(),step=i,
            cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()))
    def isolate():
        nonlocal opt
        model.isolate()
        opt=torch.optim.AdamW(model.text_transfer.parameters(),lr=.00018,weight_decay=.01)
    def restore(path):
        state=torch.load(path,map_location="cpu",weights_only=True)
        if state["cfg"]!=cfg:raise ValueError("Run settings or source changed. Choose a new result directory.")
        if "text_transfer.0.weight" in state["model"]:isolate()
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        return state["step"]
    begin=restore(saved) if saved.exists() else 0
    data={}
    def update(i):
        model.train()
        task="native" if i<steps//4 else ("native","logic")[i%2] if i<steps//2 else (
            ("logic","text","native","text")[i%4] if arm=="rehearsal" else "text")
        opt.zero_grad(set_to_none=True)
        warm=min(1.,(i+1)/min(250,steps//8))
        opt.param_groups[0]["lr"]=warm*.00018*(.6+.4*math.cos(math.pi*i/steps))
        if task=="native":
            loss=united.objective(model,*united.data(cfg,i+8000,dev,64))
        else:
            epoch=i//(512 if task=="logic" else 64)
            if task not in data or data[task][0]!=epoch:
                data[task]=(epoch,score.tensors(worlds.make(task,seed*10000+epoch,True,per),dev))
            gen=torch.Generator(device=dev).manual_seed(200000*seed+i)
            loss=rank_loss(model,data[task][1],gen,64)
        if not torch.isfinite(loss):raise ArithmeticError((i,task,"nonfinite loss"))
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        return task,float(loss.detach()),float(norm)
    started=time.monotonic()
    for i in range(begin,steps):
        if i==steps//2:
            if not mid.exists():gates.save(mid,dict(weights=fingerprint(model),**score.report(model,per)))
            if arm=="isolated":isolate()
        if i==4:
            probe=out/"probe.pt"
            snapshot(probe,i)
            first=update(i);ref=fingerprint(model)
            restore(probe)
            second=update(i)
            if first!=second or ref!=fingerprint(model):raise RuntimeError("Optimizer replay failed")
            gates.save(out/"replay.json",dict(step=i+1,weights_sha256=ref,exact=True))
            probe.unlink()
            task,loss,norm=second
        else:
            task,loss,norm=update(i)
        done=i+1
        if done%128==0 or done in (1,steps//2,steps):
            elapsed=time.monotonic()-started
            print(name,done,task,round(loss,5),round(elapsed,1),"s",flush=True)
            with (out/"curve.jsonl").open("a",encoding="utf8") as f:
                print(json.dumps(dict(step=done,task=task,loss=loss,norm=norm,seconds=elapsed)),file=f)
        if done%512==0 or done in (steps//2,steps) or time.time()>deadline:
            snapshot(saved,done)
        if done==steps//2:
            gates.save(mid,dict(weights=fingerprint(model),**score.report(model,per)))
        if time.time()>deadline:raise TimeoutError("Saved resume.pt at time limit")
    if begin==steps//2 and not mid.exists():
        gates.save(mid,dict(weights=fingerprint(model),**score.report(model,per)))
    boundary=json.loads(mid.read_text(encoding="utf8"))
    final=score.report(model,per)
    gates.integrity(gates.Bridge.run_v4_stage1_checkpoint(live,batch_size=32,out_dir=out/"after"))
    weights=out/"xavier17.pt"
    write(weights,dict(cfg=cfg,model=model.state_dict()))
    copy=load_model(weights,dev)
    if arm=="isolated":
        if boundary["native"]!=final["native"] or any(a!=b for a,b in zip(boundary["rows"],final["rows"]) if a["domain"]=="logic"):
            raise RuntimeError("Isolation violated")
    if fingerprint(model)!=fingerprint(copy) or score.report(copy,per)!=final:
        raise RuntimeError("Cold reload mismatch")
    delta={k:final["groups"][k]["neural"]-v["neural"] for k,v in boundary["groups"].items()}
    old={r["case"]:r["hit"]["neural"] for r in boundary["rows"]}
    lost=[r["case"] for r in final["rows"] if old[r["case"]] and not r["hit"]["neural"]]
    gates.save(out/"final.json",dict(cfg=cfg,weights=fingerprint(copy),boundary=boundary["weights"],
        cold_reload=True,parameters=sum(p.numel() for p in model.parameters()),torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),peak_bytes=torch.cuda.max_memory_allocated(),
        seconds=time.monotonic()-started,delta=delta,lost=lost,**final))

if __name__=="__main__":
    path,seed,arm,steps,per,limit=sys.argv[1:]
    run(Path(path),int(seed),arm,int(steps),int(per),float(limit))
