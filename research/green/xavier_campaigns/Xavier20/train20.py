"""One timed job. The four branches inherit identical weights and optimizer state."""
import os,sys,time,copy,hashlib
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from pathlib import Path
import torch
from tasks19 import OLD, NEW, DOMAINS
from torch.nn import functional as F
from model20 import Xavier20, ARMS, sample, schedule, occurrence, metrics
from check20 import save,read,preflight,postflight,digest
from eval19 import skills,native_suite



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
    net=Xavier20(state["size"])
    net.load_state_dict(state["model"])
    if stamp(net)!=state["fingerprint"]:raise ValueError("Checkpoint mismatch")
    return net.to(device).eval()

def new(size):
    model=Xavier20(size).cuda()
    fast=list(model.transition.parameters())+list(model.stop.parameters())
    heads={id(p) for p in fast}
    optimizer=torch.optim.AdamW([dict(params=[p for p in model.parameters() if id(p) not in heads]),
                                 dict(params=fast)],lr=.00015,weight_decay=.02,fused=True)
    return model,optimizer

from belief18 import prediction, encode, unpack
from eval20 import challenge, combined


@torch.no_grad()
def soft_target(x):
    # Reconstruct only public evidence. The hidden permutation never enters the network.
    h = x.new_zeros(len(x), 13, 20)
    h[:, :, :8] = x[:, :13, :8]
    h[:, :, 8:16] = x[:, :13, 16:24]
    h[:, :, 17] = x[:, :13, 32] + x[:, :13, 33]
    h[:, :, 18] = x[:, :13, 34]
    q = x[:, -1:, :8]
    p = torch.cat([prediction(encode(a), b) for a,b in zip(h.split(16), q.split(16))])
    return p[:, 0] @ unpack(torch.arange(256, device=x.device)).float()


def train_step(pair, task, x, y, step, visit):
    m,opt = pair
    m.train()
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]["lr"] = min(1,(step+1)/80)*.00018/max(1,(step/10000)**.35)
    # These small heads only see their own supervised target on a fraction of steps.
    opt.param_groups[1]["lr"] = .004 / max(1,(step/500)**.5)
    z,extra = m.auxiliary(x, task)
    loss,hit,_ = metrics(z,y)
    if task == "tools":
        # Avoid forcing a single arbitrary first action when several are equivalent.
        # Confidence is trained against membership in the valid set.
        from model20 import actions
        change = x[:,:4,:8] * x[:,:4,16:24]
        valid,_ = actions(change,x[:,-1,:8],x[:,-1,16:24])
        pick = z[:,:16].argmax(1)
        hit = (pick < 5) & valid.gather(1,pick.clamp_max(4)[:,None]).squeeze(1)
        loss = .15*F.binary_cross_entropy_with_logits(z[:,16],hit.float(),reduction="none")
    if task == "native" and visit % 3 == 0:
        extra = F.binary_cross_entropy_with_logits(z[:,:8],soft_target(x))*.5
    total = loss.mean()+extra
    total.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return total.detach(), hit.float().mean(), loss.detach()


def run(root,size,seed,seconds,n,mode):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    name=f"x20-{size}-{seed}"
    path=root/name
    path.mkdir(exist_ok=True,parents=True)
    cfg=dict(size=size,seed=seed,seconds=seconds,source=digest(),mode=mode,batch=48,n=n)
    done=path/"complete.json"
    if done.exists() and read(done)["cfg"]==cfg and all((path/(a+".pt")).exists() for a in (*ARMS,"common")):
        if all((path/(a+".json")).exists() for a in ARMS):
            return
    print(name,torch.cuda.get_device_name(),seconds,"training seconds",flush=True)
    initial=new(size)
    preflight(initial[0],name,path)
    save(path/"initial_check.json",challenge(initial[0],4))
    pairs={"common":initial}
    resume=path/"resume.pt"
    spent=0.;warm=tail=0
    memory={};trace=[]
    quality={a:{k:.5 for k in OLD} for a in ARMS}
    counts={a:{k:0 for k in DOMAINS} for a in ("common",*ARMS)}
    depths={a:[0,0] for a in counts}
    if resume.exists():
        state=torch.load(resume,map_location="cpu",weights_only=True)
        if state["cfg"]!=cfg:raise RuntimeError("Incompatible saved study")
        spent,warm,tail=state["cursor"]
        pairs={}
        for key,(weights,optim) in state["pairs"].items():
            model,opt=initial if not pairs else new(size)
            model.load_state_dict(weights)
            opt.load_state_dict(optim)
            pairs[key]=model,opt
        memory={a:{k:tuple(v.cuda() for v in vals) for k,vals in bank.items()} for a,bank in state["memory"].items()}
        quality,trace,counts,depths=state["quality"],state["trace"],state["counts"],state["depths"]
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        del state
        print("Restored",name,warm,tail,spent,flush=True)
    del initial

    def store():
        atomic(resume,dict(cfg=cfg,cursor=[spent,warm,tail],memory=memory,quality=quality,
             trace=trace,counts=counts,depths=depths,cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),
             pairs={k:[m.state_dict(),o.state_dict()] for k,(m,o) in pairs.items()}))

    def record():
        save(path/"progress.json",dict(cfg=cfg,spent=spent,warm=warm,tail=tail,counts=counts,
              memory_examples={a:sum(len(v[0]) for v in bank.values()) for a,bank in memory.items()},
              quality=quality,trace=trace,graph_depth=depths))
        print(name,round(spent,1),"/",seconds,"common",warm,"per arm",tail,flush=True)

    def update(arm,task,step):
        visit=counts[arm][task]
        x,y=sample(task,visit,seed,48,arm=="common")
        fresh=48
        if arm.endswith("_bank") and task in OLD:
            a,c=memory[arm][task]
            ix=torch.randint(len(a),(24,),generator=torch.Generator().manual_seed(seed*1000000+step))
            fresh=24
            x=torch.cat((x[:fresh],a[ix]))
            y=torch.cat((y[:fresh],c[ix]))
        loss,hit,err=train_step(pairs[arm],task,x,y,step,visit)
        if task=="graph":
            depths[arm][occurrence(task,visit)-1]+=1
        if task in OLD:
            if arm!="common":
                quality[arm][task]=.85*quality[arm][task]+.15*float(hit)
            if arm=="common" or arm.endswith("_bank"):
                # Only fresh observations can enter the fixed rolling hard-case bank.
                bank=memory.setdefault(arm,{})
                keep=err[:fresh].topk(8).indices
                vals=x[keep],y[keep]
                if task in bank:
                    vals=tuple(torch.cat((a,b))[-256:].clone() for a,b in zip(bank[task],vals))
                bank[task]=vals
        if step%127==0:trace.append([step,arm,task,float(loss),float(hit)])
        counts[arm][task]+=1

    def tick(start):
        nonlocal spent,checkpoint,report
        torch.cuda.synchronize()
        spent+=min(time.perf_counter()-start,5.)
        if spent>=report:record();report=spent+90
        if spent>=checkpoint:store();checkpoint=spent+600
        if os.getenv("X20_INTERRUPT")==str(warm+tail):
            store()
            raise SystemExit(75)

    mini=mode=="smoke"
    checkpoint=spent+600
    report=spent+90
    if "common" in pairs:
        while spent<seconds*.34 or warm<(20 if mini else 100):
            start=time.perf_counter()
            update("common",OLD[warm%len(OLD)],warm)
            warm+=1
            tick(start)
            if warm==100:
                save(path/"step100.json",skills(pairs["common"][0],n))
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
            pairs[arm]=m,o
            if arm.endswith("_bank"):memory[arm]=dict(memory["common"])
        del memory["common"]
        store();record()
    while spent<seconds or tail<(20 if mini else 160):
        start=time.perf_counter()
        for arm in ARMS:
            update(arm,schedule(arm,tail,quality[arm]),warm+tail)
        tail+=1
        tick(start)
    store();record()
    prior=read(path/"boundary.json")
    for arm,(m,o) in pairs.items():
        if depths[arm][1]!=counts[arm]["graph"]//4 or (not mini and min(depths[arm])==0):
            raise ValueError("Graph coverage failure")
        atomic(path/(arm+".pt"),dict(size=size,model=m.state_dict(),fingerprint=stamp(m)))
    for arm,(m,o) in pairs.items():
        checks=postflight(m,name+"-"+arm,path/arm)
        now=skills(m,n)
        extra=challenge(m,n)
        benchmark=native_suite(m,n)
        hybrid=combined(m,n)
        lost={k:sum(a and not b for a,b in zip(prior["skills"][k]["hits"],now[k]["hits"])) for k in DOMAINS}
        cold=load_checkpoint(path/(arm+".pt"))
        if stamp(m)!=stamp(cold) or now!=skills(cold,n) or extra!=challenge(cold,n):
            raise RuntimeError("Cold replay differed")
        del cold
        save(path/(arm+".json"),dict(checks=checks,lost=lost,weights=stamp(m),reload=True,
                          skills=now,native=benchmark,challenge=extra,combined=hybrid))
    save(done,dict(cfg=cfg,seconds=spent,warm=warm,tail=tail,counts=counts,graph_depth=depths,
         gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),peak=torch.cuda.max_memory_allocated(),
         parameters=sum(p.numel() for p in m.parameters()),boundary=prior["weights"]))
    if resume.exists():resume.unlink()
    print(name,"complete",flush=True)


if __name__=="__main__":
    _,root,size,seed,duration,n,mode=sys.argv
    run(Path(root),int(size),int(seed),float(duration),int(n),mode)
