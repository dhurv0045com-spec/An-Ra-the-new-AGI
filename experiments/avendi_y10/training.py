"""Structured full-batch adapter for Palantiri's deterministic trainer."""
import hashlib
import json
import shutil
import time

import torch
from anra_v5 import palantiri as p
from . import models, worlds, RECOVERY
from .plan import digest


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".writing")
    p.write_json_safe(tmp, data)
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(2**20), b""):
            h.update(piece)
    return h.hexdigest()


def tensors_digest(values):
    h = hashlib.sha256()
    for name, value in sorted(values.items()):
        h.update((name+str(tuple(value.shape))+str(value.dtype)).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def batch(job, u, device):
    child = job["arm"] in RECOVERY
    b = worlds.train_batch(job["world"],job["seed"]+(50000 if child else 0),u,
                           shuffled=job["arm"].endswith("-shuffled"),batch_size=32,
                           updates=job["updates"])
    return {k:v.to(device) for k,v in b.items()}


def trainer(job, root, device, identity):
    home = root/"jobs"/job["id"]
    home.mkdir(parents=True,exist_ok=True)
    model = models.build(job["world"],job["arm"],job["seed"])
    if job["parent"]:
        src = root/"jobs"/job["parent"]
        if sha(src/"model.pt") != read(src/"DONE.json")["model_sha"]:
            raise ValueError("donor mismatch")
        model.load_state_dict(torch.load(src/"model.pt", map_location="cpu", weights_only=True))
    count = sum(t.numel() for t in model.parameters())
    if count>2_000_000:
        raise ValueError("parameter budget exceeded")
    state = dict(stream=[], steps=[], initial=tensors_digest(model.state_dict()), params=count, tokens=0)
    spec = p.GenericModelSpec(job["arm"],job,count,"avendi_y10")
    recipe = p.GenericTrainRecipe(seed=job["seed"],total_updates=job["updates"],batch_size=32,
                                  micro_batch_size=32,lr=.0003,clip=1.,schedule="constant")
    def objective(m, items, recipe):
        u = tr.state.global_update
        b = batch(job,u,"cpu")
        state["stream"].append(tensors_digest(b))
        state["tokens"] += b["ops"].shape[0]*b["ops"].shape[1]
        return models.loss(m,{k:v.to(device) for k,v in b.items()},job["arm"],u)

    def create(resume):
        return p.GenericExperimentTrainer(backend_id="avendi_y10",model=model,model_spec=spec,
            recipe=recipe,loss_fn=objective,items=list(range(32)),order_seed=job["seed"],
            data_provenance=dict(identity=identity,job=job),source_commit=identity["source"],
            root=home,lineage="current",device=str(device),cpu_canary=job["smoke"],
            max_cpu_params=2_000_000, resume=resume,capture_full_rng_state=True,
            mechanism_state_fn=lambda _:state,restore_mechanism_state_fn=lambda _,d:state.update(d))
    current, previous = home/"current", home/"previous"
    try:
        tr = create((current/"LATEST").exists())
    except Exception:
        if not (previous/"LATEST").exists():
            raise
        # Roll back only this job's checkpoint directory, never a user input.
        current.rename(home/f"corrupt-{time.time_ns()}")
        shutil.copytree(previous,current)
        tr = create(True)
        state["fallback"] = True
    if tr.state.global_update!=len(state["stream"]):
        raise ValueError("stream cursor mismatch")
    return tr,state


def save(tr):
    current=tr.store.lineage_root
    if (current/"LATEST").exists():
        prev=current.parent/"previous"
        if prev.exists():
            shutil.rmtree(prev)
        shutil.copytree(current,prev)
    tr.save()


def fit(job, root, device, identity, deadline=float("inf"), stop_at=None):
    home = root/"jobs"/job["id"]
    tr,state = trainer(job,root,device,identity)
    start = time.monotonic()
    fixed = batch(job,0,device)
    if tr.state.global_update == 0:
        state["gradient_start"]=models.diagnostics(tr.model,fixed,job["arm"])
    target=job["updates"]
    while tr.state.global_update < target:
        if time.time()>=deadline or (stop_at is not None and tr.state.global_update>=stop_at):
            if tr.state.global_update>tr.published_update:
                save(tr)
            return None
        rec=tr.step()
        u=tr.state.global_update
        if u in (1,target//2,target) or u%128==0:
            state["steps"].append(rec)
        if u==target//2:
            state["gradient_middle"]=models.diagnostics(tr.model,fixed,job["arm"])
        if u%128==0 and u<target:
            save(tr)
    if tr.successful_updates!=target:
        raise RuntimeError("incomplete successful updates")
    state["gradient_end"]=models.diagnostics(tr.model,fixed,job["arm"])
    state["fit_seconds_this_session"]=time.monotonic()-start
    state["stream_sorted"]=digest(sorted(state["stream"]))
    state["stream_ordered"]=digest(state.pop("stream"))
    state["runtime"]=tr.actual_runtime_receipt()
    state["checkpoint_kind"]="inference_only"
    model_path=home/"model.pt"
    torch.save({k:v.detach().cpu() for k,v in tr.model.state_dict().items()},home/"model.writing")
    (home/"model.writing").replace(model_path)
    from .evaluation import evaluate
    dev=evaluate(tr.model,job,"dev",home,smoke=job["smoke"])
    write(home/"dev.json",dev)
    receipt=dict(job_id=job["id"], source_commit=identity["source"],spec_sha256=digest(job),
                 completed_updates=target,eval_rows=sum(x["count"] for x in dev["depths"].values()),
                 model_sha=sha(model_path),dev_sha=sha(home/"dev.json"),**state)
    write(home/"DONE.json",receipt)
    for name in ("current","previous"):
        if (home/name).exists():
            shutil.rmtree(home/name)
    return receipt
