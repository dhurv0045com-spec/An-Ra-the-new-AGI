"""One timed job. The three branches inherit identical weights and optimizer state."""
import os,sys,time,math,copy,hashlib
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from pathlib import Path
import torch
from tasks19 import *
from model19 import Xavier19,metrics
from check19 import save,read,preflight,postflight,digest
from eval19 import skills,native_suite

ARMS=["focus","uniform","adaptive"]

def atomic(path,obj):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)
def stamp(model):
    h=hashlib.sha256()
    for v in model.state_dict().values():h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def load_checkpoint(path,device="cuda"):
    state=torch.load(path,map_location="cpu",weights_only=True)
    net=Xavier19(state["size"])
    net.load_state_dict(state["model"])
    if stamp(net)!=state["fingerprint"]:raise ValueError("Checkpoint mismatch")
    return net.to(device).eval()

def new(size):
    model=Xavier19(size).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00015,weight_decay=.02,fused=True)
    return model,optimizer

def train_step(pair,xy,i):
    model,opt=pair
    model.train()
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]["lr"]=min(1,(i+1)/200)*.00018/max(1,(i/10000)**.35)
    x,y=xy
    loss,hit,conf=metrics(model(x),y)
    loss.mean().backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return float(loss.mean().detach()),float(hit.float().mean()),loss.detach()

def run(root,size,seed,seconds,n,mode):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    name=f"x19-{size}-{seed}"
    path=root/name
    path.mkdir(exist_ok=True,parents=True)
    done=path/"complete.json"
    if done.exists() and all((path/(a+".pt")).exists() for a in ARMS):return
    cfg=dict(size=size,seed=seed,seconds=seconds,source=digest(),mode=mode,batch=48,n=n)
    print(name,torch.cuda.get_device_name(),seconds,"training seconds",flush=True)
    initial=new(size)
    preflight(initial[0],name,path)
    # Fail early on any test-only data, device, shape or adapter defect.
    preview=skills(initial[0],4)
    save(path/"initial_check.json",preview)
    print(name,"all task paths ready",len(preview),flush=True)
    pairs={"common":initial}
    resume=path/"resume.pt"
    spent=0.;warm=tail=0
    memory={};quality={k:.5 for k in OLD};trace=[]
    counts={arm:{k:0 for k in DOMAINS} for arm in ["common"]+ARMS}
    if resume.exists():
        state=torch.load(resume,map_location="cpu",weights_only=True)
        if state["cfg"]!=cfg:raise RuntimeError("Incompatible saved study")
        spent,warm,tail=state["cursor"]
        pairs={}
        for key,(weights,optim) in state["pairs"].items():
            model,opt=initial if len(pairs)==0 else new(size)
            model.load_state_dict(weights);opt.load_state_dict(optim)
            pairs[key]=model,opt
        memory={k:tuple(v.cuda() for v in pair) for k,pair in state["memory"].items()}
        quality,trace,counts=state["quality"],state["trace"],state["counts"]
        del state
        print("Restored",name,warm,tail,spent,flush=True)
    del initial
    def store():
        atomic(resume,dict(cfg=cfg,cursor=[spent,warm,tail],memory=memory,quality=quality,
                 trace=trace,counts=counts,pairs={k:[m.state_dict(),o.state_dict()] for k,(m,o) in pairs.items()}))
    def record():
        save(path/"progress.json",dict(cfg=cfg,spent=spent,warm=warm,tail=tail,counts=counts,
              memory_examples=sum(len(pair[0]) for pair in memory.values()),quality=quality,trace=trace))
        print(name,round(spent,1),"/",seconds,"common",warm,"per arm",tail,flush=True)
    mini=mode=="smoke"
    checkpoint=spent+900
    report=spent+90
    b=cfg["batch"]
    def sync_elapsed(t):
        torch.cuda.synchronize()
        return min(time.perf_counter()-t,5.)
    def remember(k,x,y,loss):
        # Per-domain bounded reservoir of distinctive high-loss cases plus recent examples.
        pool=memory.get(k)
        keep=loss.topk(8).indices
        x,y=x[keep],y[keep]
        if pool is not None:
            x=torch.cat([pool[0],x])
            y=torch.cat([pool[1],y])
        memory[k]=(x[-256:].clone(),y[-256:].clone())
    if "common" in pairs:
        while spent<seconds*.34 or warm<(10 if mini else 64):
            start=time.perf_counter()
            k=OLD[warm%len(OLD)]
            x,y=batch(k,seed*100000+warm, b,"cuda")
            loss,hit,errors=train_step(pairs["common"],(x,y),warm)
            remember(k,x,y,errors)
            counts["common"][k]+=1
            warm+=1
            spent+=sync_elapsed(start)
            if warm%128==1:trace.append([warm,"common",k,loss,hit])
            if spent>=report:record();report=spent+90
            if spent>=checkpoint:store();checkpoint=spent+900
        common=pairs.pop("common")
        boundary=stamp(common[0])
        save(path/"boundary.json",dict(weights=boundary,skills=skills(common[0],n)))
        atomic(path/"common.pt",dict(size=size,model=common[0].state_dict(),fingerprint=boundary))
        pairs={ARMS[0]:common}
        for arm in ARMS[1:]:
            m,o=new(size)
            m.load_state_dict(common[0].state_dict())
            o.load_state_dict(copy.deepcopy(common[1].state_dict()))
            if stamp(m)!=boundary:raise RuntimeError("Initial weights differ")
            pairs[arm]=(m,o)
        store();record()
    while spent<seconds or tail<(20 if mini else 64):
        start=time.perf_counter()
        key=seed*100000+40000000+tail
        # One in four updates reserved for replay in uniform and adaptive.
        replay=tail%4==3
        j=tail-tail//4
        k=NEW[(tail//4)%len(NEW)] if replay else NEW[j%len(NEW)]
        xy=batch(k,key,b,"cuda")
        for arm in ARMS:
            data=xy;topic=k
            if replay and arm!="focus":
                ix=(tail//4)%len(OLD)
                if arm=="adaptive" and (tail//(4*len(OLD)))%2:
                    ix=min(range(len(OLD)),key=lambda z:quality[OLD[z]])
                topic=OLD[ix]
                data=batch(topic,key+20000000,b,"cuda")
                if arm=="adaptive":
                    a,c=memory[topic]
                    idx=torch.randint(len(a),(b//2,),generator=torch.Generator().manual_seed(key)).cuda()
                    data=(torch.cat([data[0][:b//2],a[idx]]),torch.cat([data[1][:b//2],c[idx]]))
            loss,hit,errors=train_step(pairs[arm],data,warm+tail)
            counts[arm][topic]+=1
            if replay and arm=="adaptive":
                quality[topic]=.85*quality[topic]+.15*hit
                remember(topic,*data,errors)
            if tail%127==0:trace.append([tail,arm,topic,loss,hit])
        tail+=1
        spent+=sync_elapsed(start)
        if spent>=report:record();report=spent+90
        if spent>=checkpoint:store();checkpoint=spent+900
    store();record()
    prior=read(path/"boundary.json")
    # Save all weights before any lengthy evaluation.
    for arm,(m,o) in pairs.items():
        atomic(path/(arm+".pt"),dict(size=size,model=m.state_dict(),fingerprint=stamp(m)))
    results={}
    for arm,(m,o) in pairs.items():
        checks=postflight(m,name+"-"+arm,path/arm)
        now=skills(m,n)
        benchmark=native_suite(m,n)
        lost={k:sum(a and not b for a,b in zip(prior["skills"][k]["hits"],now[k]["hits"])) for k in DOMAINS}
        cold=load_checkpoint(path/(arm+".pt"))
        if now!=skills(cold,n):raise RuntimeError("Cold replay differed")
        del cold
        results[arm]=dict(checks=checks,lost=lost,weights=stamp(m),reload=True,
                          skills=now,native=benchmark)
        save(path/(arm+".json"),results[arm])
    save(done,dict(cfg=cfg,seconds=spent,warm=warm,tail=tail,counts=counts,
         gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),peak=torch.cuda.max_memory_allocated(),
         parameters=sum(p.numel() for p in m.parameters()),boundary=prior["weights"]))
    if resume.exists():resume.unlink()
    print(name,"complete",flush=True)

if __name__=="__main__":
    _,root,size,seed,duration,n,mode=sys.argv
    run(Path(root),int(size),int(seed),float(duration),int(n),mode)
