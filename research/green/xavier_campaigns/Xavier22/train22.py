"""Fixed updates, paired evidence and complete optimizer recovery."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import hashlib,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
from model21 import Xavier21, lesson, examples, BATCH, milestones, DOMAINS
from eval21 import panel, averages, counterfactual
from select22 import validate, superior
from model22 import Xavier22
from check20 import read, save, preflight, postflight, digest
from train20 import soft_target, stamp, atomic
from eval19 import skills,native_suite
from eval20 import combined,challenge


def make(size,recipe):
    if recipe not in ("x21","x22"):
        raise ValueError(recipe)
    model = (Xavier22 if recipe=="x22" else Xavier21)(size).cuda()
    kernels = [model.operators,model.sharpness,*model.policy.parameters()]
    small = [*model.transition.parameters(),*model.stop.parameters()]
    used = {id(p) for p in small+kernels}
    opt = torch.optim.AdamW([dict(params=[p for p in model.parameters() if id(p) not in used]),
        dict(params=small),dict(params=kernels)],lr=.00015,weight_decay=.02,fused=True)
    return model,opt


def learn(pair,task,x,y,step,visit):
    model,opt = pair
    if not isinstance(model,Xavier21):
        raise TypeError(type(model))
    model.train()
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]["lr"] = min(1,(step+1)/80)*.00018/max(1,(step/10000)**.35)
    opt.param_groups[1]["lr"] = .004/max(1,(step/500)**.5)
    opt.param_groups[2]["lr"] = .035/max(1,(step/2000)**.5)
    if task=="native" and visit%3==0:
        from model19 import metrics
        z = model(x)
        loss,hit,_ = metrics(z,y)
        total = loss.mean()+.5*F.binary_cross_entropy_with_logits(z[:,:8],soft_target(x))
    else:
        total,hit = model.supervised(x,y,task)
    total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return total.detach(),hit.float().mean()



def load_checkpoint(path,device="cuda"):
    data = torch.load(path,map_location="cpu",weights_only=True)
    net = (Xavier22 if data["recipe"]=="x22" else Xavier21)(data["size"])
    net.load_state_dict(data["model"])
    if stamp(net)!=data["fingerprint"]:
        raise ValueError("Cold weight mismatch")
    return net.to(device).eval()


def stream_hash(prev,task,x,y):
    raw = hashlib.sha256(bytes.fromhex(prev)+task.encode())
    for a in (x,y):
        raw.update(a.detach().cpu().contiguous().numpy().tobytes())
    return raw.hexdigest()


def run(root,size,seed,recipe,n,mode):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = dict(size=size,seed=seed,recipe=recipe,batch=BATCH,mode=mode,n=n,source=digest(),
               milestones=milestones(mode),torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
    name = f"x22-{size}-{seed}/{recipe}"
    dest = root/name
    dest.mkdir(exist_ok=True,parents=True)
    resume = dest/"resume.pt"
    done = dest/"complete.json"
    if done.exists():
        info = read(done)
        if info["cfg"]!=cfg:
            raise ValueError("Incompatible finished job")
        for key in ("last","protected"):
            if stamp(load_checkpoint(dest/(key+".pt"),"cpu"))!=info[key]:
                raise ValueError("Incompatible weight")
        return
    print(name,cfg,flush=True)
    model,opt = make(size,recipe)
    preflight(model,name.replace("/","-"),dest)
    state = dict(cfg=cfg,step=0,seconds=0.,stream="00"*32,counts={},curve=[],best=None,
                 best_step=0,trace=[],best_stamp=None)
    if resume.exists():
        ck = torch.load(resume,map_location="cpu",weights_only=True)
        if ck["state"]["cfg"]!=cfg:
            raise ValueError("Incompatible restart")
        model.load_state_dict(ck["weights"])
        opt.load_state_dict(ck["optimizer"])
        state = ck["state"]
        torch.set_rng_state(ck["cpu"])
        torch.cuda.set_rng_state(ck["gpu"])
        del ck
        print("Resumed",state["step"],flush=True)

    def store():
        atomic(resume,dict(weights=model.state_dict(),optimizer=opt.state_dict(),
               state=state,cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()))
        save(dest/"progress.json",state)
        print(name,"updates",state["step"],"seconds",round(state["seconds"]),flush=True)

    def export(label):
        fp = stamp(model)
        atomic(dest/(label+".pt"),dict(size=size,recipe=recipe,model=model.state_dict(),
                   step=state["step"],fingerprint=fp))
        return fp

    marks = cfg["milestones"]
    tick = state["seconds"]
    for step in range(state["step"],marks[-1]):
        start = time.perf_counter()
        task,earlier = lesson(step,mode)
        key = str(int(earlier))+"/"+task
        visit = state["counts"].get(key,0)
        x,y = examples(task,visit,seed,earlier,recipe)
        state["stream"] = stream_hash(state["stream"],task,x,y)
        loss,hit = learn((model,opt),task,x,y,step,visit)
        torch.cuda.synchronize()
        state["step"] = step+1
        state["counts"][key] = visit+1
        state["seconds"] += time.perf_counter()-start
        if step%127==0:
            state["trace"].append([step,task,float(loss),float(hit)])
        if step+1 in marks:
            # Only the validation stream goes into selection.
            valid = validate(model,n) if step+1 in (marks[1],marks[3],marks[4]) else None
            if valid and (state["best"] is None or not superior(state["best"],valid)):
                state.update(best=valid,best_step=step+1,best_stamp=export("protected"))
            record = dict(step=step+1,stream=state["stream"],seconds=state["seconds"],
                counts=dict(state["counts"]),validation=valid,standard=skills(model,n))
            if recipe in ("x21","x22"):
                before = stamp(model)
                model.structured = False
                try:
                    record["backbone"] = skills(model,n)
                    if recipe=="x22":
                        model.plain = True
                        record["plain"] = skills(model,n)
                        model.plain = False
                finally:
                    model.structured = True
                if before!=stamp(model):
                    raise RuntimeError("Ablation mutated weights")
            if recipe=="x22" and model.plain:
                raise ValueError("Evidence path disabled")
            state["curve"].append(record)
            print(name,step+1,averages(record["standard"]),flush=True)
        stop = os.getenv("X22_INTERRUPT")==str(step+1)
        if step+1 in marks or state["seconds"]-tick>=480 or stop:
            store()
            tick = state["seconds"]
        if stop:
            raise SystemExit(75)

    state["last"] = export("last")
    state["protected"] = state["best_stamp"]
    state["parameters"] = sum(p.numel() for p in model.parameters())
    state["stage1"] = postflight(model,name.replace("/","-"),dest)
    for key in ("last","protected"):
        net = load_checkpoint(dest/(key+".pt"))
        if stamp(net)!=state[key]:
            raise ValueError("Bad saved fingerprint")
        test = skills(net,n)
        at = marks.index(state["best_step"]) if key=="protected" else -1
        if test!=state["curve"][at]["standard"]:
            raise ValueError("Cold replay failed")
        data = dict(standard=test,fresh=panel(net,n,991730000),commands=counterfactual(net,n),
                    weights=state[key],cold_replay=True)
        if key=="last":
            data.update(extra=challenge(net,n),native=native_suite(net,n),combined=combined(net,n))
            if stamp(net)!=state[key]:
                raise ValueError("Evaluation mutated weights")
            if recipe in ("x21","x22"):
                net.structured = False
                data.update(raw_commands=counterfactual(net,n),raw_fresh=panel(net,n,991730000))
                if recipe=="x22":
                    net.plain = True
                    data.update(plain_commands=counterfactual(net,n),plain_fresh=panel(net,n,991730000))
                    net.plain = False
                net.structured = True
                if stamp(net)!=state[key]:
                    raise RuntimeError("Ablation changed checkpoint")
        elif state["protected"]!=state["last"]:
            data["stage1"] = postflight(net,name.replace("/","-")+"-protected",dest/"selected")
        save(dest/(key+".json"),data)
        del net
    state["peak"] = torch.cuda.max_memory_allocated()
    save(done,state)
    resume.unlink(missing_ok=True)


if __name__=="__main__":
    _,root,size,seed,recipe,n,mode = sys.argv
    run(Path(root),int(size),int(seed),recipe,int(n),mode)
