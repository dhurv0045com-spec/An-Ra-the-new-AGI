"""Y8 owner entry point. Independent cohorts, verified job receipts and sealed frozen replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from anra_v5.palantiri import (ConfirmLock, build_pinned_kaggle_notebook, export_session_archives,
                              safe_extract_planthir_archive, verify_session_archive)
from . import mechanisms, retention, scale, report
from . import donors, diagnostics, programs, rescore, composition, history, controller, relations, memory, integrated, byte_baseline, delayed_baseline

SEEDS=(7,19,41)
PREFIX="AVENDI_Y8"
MODULE="experiments.avendi_y8.campaign"
REPO="https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git"


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def sha(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".writing")
    tmp.write_text(json.dumps(value,sort_keys=True,allow_nan=False),encoding="utf-8")
    os.replace(tmp,path)


def registry():
    jobs={}
    def add(kind,arm,seed,**kw):
        key="-".join(str(x) for x in (kind,arm,seed,*[kw[k] for k in ("size","budget") if k in kw]) if x)
        if key in jobs:
            raise ValueError(key)
        jobs[key]=dict(id=key,kind=kind,arm=arm,seed=seed,**kw)
    for s in SEEDS:
        add("foundation","",s,donor=True)
        add("memory","crossed",s,donor=True)
        add("integrated","delayed",s,donor=True)
        add("delayed_byte","gru",s)
        for arm in ("next_token","answer_eos"):add("byte",arm,s)
        add("foundation_confirm","",s,donor=True)
        for data_arm in programs.DATA_ARMS:
            add("programs",data_arm,s)
        for tag in ("y4_byte","y6_reader"):
            add("history",tag,s,optional_archive="AVENDI_"+tag[:2].upper()+"_FULL.zip")
        for arm in mechanisms.ARM_IDS:
            add("mechanism",arm,s)
        for arm in ("direct","overfit","link_sham"):
            add("relations",arm,s)
        for arm in controller.ARMS:
            add("controller",arm,s,donor=True)
        for arm in retention.ARMS:
            add("retention",arm,s,donor=True)
        for arm in ("reset","twins","edge_memory","compose"):
            add("diagnostic",arm,s,donor=True)
        for arch in scale.ARCHITECTURES:
            add("screen",arch,s)
            for size in ("small","large"):
                for budget in ("exposure","time"):
                    add("scale",arch,s,size=size,budget=budget)
                    add("scale_confirm",arch,s,size=size,budget=budget)
        for d in ("fixed","fresh"):
            for alg in ("answer_only","structured"):
                for arch in ("categorical","continuous"):
                    add("factorial",f"data={d},algorithm={alg},architecture={arch}",s,data=d,algorithm=alg)
    return jobs


def notebook(source):
    cmd=f"python -m {MODULE}"
    nb=build_pinned_kaggle_notebook(source_commit=source,title="Avendi Y8 | Research campaign (2×T4)",
        repo_url=REPO,repo_dir="/kaggle/working/y8-source",launch_command=cmd+" --root /kaggle/working/y8 --output /kaggle/working",
        inventory_command=cmd+" --inventory",session_minutes=360,owner_authorized=True,
        discover_kaggle_inputs=(donors.Y7_FULL,"AVENDI_Y4_FULL.zip","AVENDI_Y6_FULL.zip",PREFIX+"_FULL.zip"),
        require_dual_gpu=True,mirror_outputs_to_working=True,emit_file_links=True,
        preflight_commands=(cmd+" --preflight --device cuda:0",cmd+" --preflight --device cuda:1"))
    nb["cells"][0]["source"].append("Enable Internet and two T4 GPUs. Attach AVENDI_Y7_Y4_Y5_FULL.zip for restored donors. Y4 and Y6 FULL are optional historical comparisons. To continue, attach this release’s AVENDI_Y8_FULL.zip. Read CAMPAIGN.json for pending and gated work.\\n")
    return nb


def preflight(device):
    import torch
    torch.set_num_threads(1)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested")
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        for arm in scale.ARCHITECTURES:
            out=scale.run_job(mode="screen",arm=arm,seed=7,output=root/arm,device=device,updates=1,families=2,batch_size=2)
            if out["metrics"]["updates_completed"]!=1:
                raise RuntimeError(arm)
        for arm in mechanisms.ARM_IDS:
            d="cpu" if arm.endswith(".reference") else device
            mechanisms.run_job(arm,7,d,True,steps=1)
        if device.startswith("cuda"):
            measurements={}
            for arm in scale.ARCHITECTURES:
                rec=scale.run_job(mode="scale",arm=arm,seed=7,output=root/("large-"+arm),device=device,
                                  updates=1,families=2,batch_size=4,size="large",algorithm="structured")
                measurements[arm]={"train_seconds":rec["metrics"]["train_seconds"],"parameters":rec["n_parameters"],
                                   "peak_bytes":torch.cuda.max_memory_allocated(device)}
                torch.cuda.reset_peak_memory_stats(device)
            write(Path("/kaggle/working")/("Y8_PROFILE_"+device.replace(":","_")+".json"),measurements)
        programs.run(7,device,True)
        relations.run("direct",7,device,True,root/"relations.pt")
    return {"device":device,"status":"SMOKE_PASSED"}


def finish_job(work,j,value,source,protocol,skip=()):
    result=work/"result.json"
    write(result,{"job":j,"value":value,"source":source,"protocol":protocol})
    write(work/"rescore.json",rescore.score(result))
    members={p.name:sha(p) for p in work.iterdir() if p.is_file() and p.name not in skip and p.name not in ("done.json","worker.log") and p.suffix not in (".tmp",".writing")}
    write(work/"done.json",{"id":j["id"],"source":source,"protocol":protocol,"members":members,"job_digest":digest(j)})


def worker(root,j,source,protocol,archive,device,canary):
    import torch
    torch.set_num_threads(1)
    work=root/"jobs"/j["id"]
    work.mkdir(parents=True,exist_ok=True)
    kind,arm,s=j["kind"],j["arm"],j["seed"]
    if kind=="foundation":
        value=donors.foundation(s,archive,device)
        if not value["parity_passed"]:
            raise RuntimeError("donor inference parity failed")
    elif kind=="foundation_confirm":
        value=donors.confirm(s,archive,device,root/"foundation.lock.json")
    elif kind=="delayed_byte":
        value=delayed_baseline.run(s,device,canary,work/"weights.pt")
    elif kind=="byte":
        value=byte_baseline.run(arm,s,device,canary,work/"weights.pt")
    elif kind=="integrated":
        reader=read(root/"jobs"/f"relations-direct-{s}"/"rescore.json")
        mem=read(root/"jobs"/f"memory-crossed-{s}"/"rescore.json")["keep/2/learned/engineered"]
        parent=read(root/"jobs"/f"foundation_confirm-{s}"/"result.json")["value"]
        scores=[x["correct_families"]/x["families"] for k,x in reader.items() if k.endswith("/00") and not k.startswith("train_")]
        if not scores or min(scores)<.90 or not parent["all_qualified"] or mem["answer_correct"]/mem["cases"]<.90:
            value={"status":"GATED","reader_scores":scores,"memory":mem,"parent_qualified":parent["all_qualified"]}
        else:
            value=integrated.run(root,s,archive,device,canary)
    elif kind=="memory":
        value=memory.run(s,archive,device,canary,work/"weights.pt")
    elif kind=="relations":
        value=relations.run(arm,s,device,canary,work/"weights.pt")
    elif kind=="controller":
        value=controller.run(arm,s,archive,device,canary,work/"weights.pt")
    elif kind=="retention":
        check=read(root/"jobs"/f"foundation_confirm-{s}"/"result.json")["value"]
        if not check["x4_voi_continuous_grid"]["qualified"]:
            finish_job(work,j,{"status":"GATED","reason":"independent X4 qualification failed","rows":[]},source,protocol)
            return
        parent=donors.load_voi(archive,s,device)
        value=retention.run(parent,arm,s,device,canary,work/"weights.pt")
        value["parent"]=parent.donor_provenance
    elif kind=="diagnostic":
        value=composition.run(archive,s,device,canary) if arm=='compose' else diagnostics.run(arm,archive,s,device,canary)
    elif kind=="history":
        value=history.run(arm,s,archive,device,canary)
    elif kind=="mechanism":
        d="cpu" if arm.endswith(".reference") else device
        value=mechanisms.run_job(arm,s,d,canary,output_path=str(work/"weights.pt"),steps=1 if canary else 512)
        if value.get("reference") and not value.get("passed"):
            raise RuntimeError(f"reference fixture failed: {arm}")
    elif kind=="programs":
        value=programs.run(s,device,canary,work/"weights.pt",arm=arm)
    elif kind=="scale_confirm":
        prior=root/"jobs"/j["id"].replace("scale_confirm-","scale-",1)
        receipt=read(prior/"result.json")["value"]
        lockdoc=read(root/"scale.lock.json")
        check=ConfirmLock(root/"scale.lock.json").inspect(lockdoc["required_job_ids"])
        if not check["unlocked"] or lockdoc["source_commit"]!=source or lockdoc["protocol_sha256"]!=protocol or prior.name not in lockdoc["required_job_ids"]:
            raise RuntimeError("scale confirmation locked")
        receipt["checkpoint"]=str(prior/receipt["checkpoint"])
        value=scale.frozen_eval(receipt,work/"predictions.jsonl",device,split="confirm",confirmation_authorized=True)
        value["predictions"]="predictions.jsonl"
    else:
        kw=dict(data=j.get("data","fixed"),algorithm=j.get("algorithm","structured"))
        limit=None
        if kind=="scale":
            selection=read(root/"selection.json")
            kw.update(selection["recipe"])
            if j["budget"]=="time":
                limit=selection["seconds"]
        value=scale.run_job(mode=kind,arm=arm,output=work,device=device,seed=s,
                            updates=1 if canary else (1000000 if limit else 512),families=2 if canary else 128,
                            batch_size=2 if canary else 16,size=j.get("size","small"),resume=True,
                            budget_seconds=limit,eval_split='transfer' if kind=='scale' else 'dev',**kw)
        for field in ("predictions","checkpoint"):
            value[field]=Path(value[field]).name
        value.pop("output_dir",None)
        # Completed lineages retain weights for frozen evaluation. Interrupted lineages keep full Adam and RNG.
        if kind=="scale":
            state_path=work/value["checkpoint"]
            model_path=work/"frozen.pt"
            tmp=work/"frozen.tmp"
            torch.save({"model":torch.load(state_path,map_location="cpu",weights_only=True)["model"]},tmp)
            os.replace(tmp,model_path)
            value.update(checkpoint=model_path.name,checkpoint_sha256=sha(model_path))
            # Commit the verified job before releasing the last resumable state.
            finish_job(work,j,value,source,protocol,skip={state_path.name})
            state_path.unlink(missing_ok=True)
            return
        if value["metrics"]["updates_completed"]<1:
            raise RuntimeError("no actual optimizer step")
    finish_job(work,j,value,source,protocol)


def verified(root,jobs,source,protocol,ids=None):
    done=set()
    paths=(root/"jobs").glob("*/done.json") if ids is None else [root/"jobs"/k/"done.json" for k in ids]
    for p in paths:
        v=read(p)
        key=p.parent.name
        if (key not in jobs or v["source"]!=source or v["protocol"]!=protocol or v["id"]!=key or
            v["job_digest"]!=digest(jobs[key]) or "result.json" not in v["members"]):
            raise ValueError(f"receipt identity mismatch {key}")
        for name,wanted in v["members"].items():
            if Path(name).name!=name or sha(p.parent/name)!=wanted:
                raise ValueError(f"receipt artifact mismatch {key}/{name}")
        done.add(key)
    return done


def choose(root,jobs,done):
    needed=[k for k,j in jobs.items() if j["kind"] in ("screen","factorial")]
    if not needed or not set(needed)<=done:
        return None
    values=[read(root/"jobs"/k/"result.json")["value"] for k in needed]
    sel=scale.select_candidates([r for r in values if r["mode"]=="screen"])
    scores={}
    for r in values:
        if r["mode"]=="factorial":
            scores.setdefault((r["data"],r["algorithm"]),[]).append(r["metrics"]["complete_family_accuracy"])
    if any(len(v)!=6 for v in scores.values()) or len(scores)!=4:
        raise ValueError("unpaired factorial selection")
    best=min(scores,key=lambda k:(-sum(scores[k]),k))
    sel.update(recipe=dict(zip(("data","algorithm"),best)),factorial_sums={str(k):sum(v) for k,v in scores.items()},
               seconds=max(.01,sorted(r["metrics"]["train_seconds"] for r in values if r["mode"]=="screen" and r["arm"]=="transformer")[1]),
               parents={k:sha(root/"jobs"/k/"done.json") for k in needed})
    path=root/"selection.json"
    if path.exists() and read(path)!=sel:
        raise ValueError("selection changed")
    write(path,sel)
    lines=["# Y8 small-model development screen","","Selection is frozen across 18 development jobs. Five axes have equal weight.","",
           "| Rank | Candidate | Mean axis score | Training and evaluation seconds | Disposition |","|---:|---|---:|---:|---|"]
    for i,row in enumerate(sel["ranked"],1):
        arm=row["arm"]
        role="selected" if arm in sel["selected"] else ("additional conventional reference" if arm=="transformer" else "excluded")
        lines.append(f"| {i} | {arm} | {row['mean_axis_score']:.5f} | {row['mean_seconds']:.2f} | {role} |")
    (root/"SELECTION.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return sel


def lock(root,name,ids,done,source,protocol):
    if not ids or not set(ids)<=done:
        return False
    obj=ConfirmLock(root/(name+".lock.json"))
    meta={"seeds":list(SEEDS),"receipts":{i:sha(root/"jobs"/i/"done.json") for i in ids}}
    doc=obj.seal(ids,source_commit=source,protocol_sha256=protocol,metadata=meta)
    if doc["metadata"]!=meta or doc["source_commit"]!=source or doc["protocol_sha256"]!=protocol:
        raise ValueError("confirmation lock lineage mismatch")
    return obj.unlock_if_ready(ids)["unlocked"]


def classify(root,jobs,done,archive,source,protocol,historical=None):
    selection=choose(root,jobs,done)
    selected=set(selection["selected"])|{"transformer"} if selection else set()
    foundation=[k for k,j in jobs.items() if j["kind"]=="foundation"]
    fd=lock(root,"foundation",foundation,done,source,protocol)
    scaled=[k for k,j in jobs.items() if j["kind"]=="scale" and j["arm"] in selected]
    sd=lock(root,"scale",scaled,done,source,protocol)
    eligible=[]; held={}
    for k,j in jobs.items():
        if k in done:
            continue
        kind=j["kind"]
        if kind=="history" and j["optional_archive"] not in (historical or {}):
            held[k]="missing optional "+j["optional_archive"]
        elif j.get("donor") and not archive:
            held[k]="missing "+donors.Y7_FULL
        elif kind in ("foundation_confirm","retention","diagnostic","controller","memory") and not fd:
            held[k]="awaiting three verified donor replays"
        elif kind=="integrated" and not {f"{p}-{j['seed']}" for p in ("foundation_confirm","relations-direct","memory-crossed")}<=done:
            held[k]="awaiting measured component prerequisites"
        elif kind=="retention" and f"foundation_confirm-{j['seed']}" not in done:
            held[k]="awaiting independent parent confirmation"
        elif kind in ("scale","scale_confirm") and not selection:
            held[k]="awaiting complete development selection"
        elif kind in ("scale","scale_confirm") and j["arm"] not in selected:
            held[k]="excluded_by_locked_development_ranking"
        elif kind=="scale_confirm" and not sd:
            held[k]="awaiting complete selected scale cohort"
        else:
            eligible.append(k)
    return eligible,held


def export(root,out,source,protocol,status):
    files={p.relative_to(root).as_posix():p for p in root.rglob("*") if p.is_file() and p.suffix not in (".tmp",".writing")}
    summary={"CAMPAIGN.json":root/"CAMPAIGN.json"}
    if (root/"comparisons.json").is_file():summary["comparisons.json"]=root/"comparisons.json"
    evidence={k:p for k,p in files.items() if p.suffix in (".json",".jsonl",".log",".md")}
    export_session_archives(root,out,prefix=PREFIX,summary_files=summary,evidence_files=evidence,
            analysis_files={k:p for k,p in evidence.items() if k=="CAMPAIGN.json" or k in ("selection.json","comparisons.json","SELECTION.md") or k.endswith("rescore.json")},
            full_files=files,status=status,source_commit=source,protocol_sha256=protocol,
            rescore={"status":"SEE_PER_JOB","unsupported_endpoints_explicit":True})


def restore(root,path,source,protocol):
    if any(root.iterdir()):
        raise ValueError("resume import requires empty work root")
    verify_session_archive(path,expected_source_commit=source,require_sidecar_sha256=False,required_members=("CAMPAIGN.json",))
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        safe_extract_planthir_archive(path,tmp)
        record=read(Path(tmp)/"CAMPAIGN.json")
        if (record["protocol"],record["source"])!=(protocol,source):
            raise ValueError("resume protocol/source mismatch")
        for name in ("jobs","identity.json","selection.json","foundation.lock.json","scale.lock.json"):
            p=Path(tmp)/name
            if p.exists():
                p.replace(root/name)


def execute(args):
    root=args.root.resolve(); root.mkdir(exist_ok=True,parents=True)
    jobs=registry()
    source=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    protocol=digest({"jobs":jobs,"canary":args.canary,"contract":3})
    identity={"source":source,"protocol":protocol}
    if not args.worker and not args.resume and not (root/"identity.json").exists() and Path("/kaggle/input").is_dir():
        matches=list(Path("/kaggle/input").rglob(PREFIX+"_FULL.zip"))
        if len(matches)>1:raise ValueError("Set RESUME_INPUT to one exact Y8 FULL archive")
        if matches:args.resume=matches[0]
    if not args.worker and args.resume and not (root/"identity.json").exists():
        restore(root,args.resume,source,protocol)
    path=root/"identity.json"
    if path.exists() and read(path)!=identity:
        raise ValueError("work root belongs to a different run")
    if not path.exists():write(path,identity)
    archive=args.archive
    if not archive and Path("/kaggle/input").is_dir():
        hits=list(Path("/kaggle/input").rglob(donors.Y7_FULL))
        if len(hits)>1:
            raise ValueError("ambiguous Y7 donor mounts")
        archive=hits[0] if hits else None
    if args.worker:
        if jobs[args.worker]["kind"]=="foundation_confirm" and not (root/"foundation.lock.json").is_file():
            raise ValueError("confirmation requires a cohort lock")
        worker(root,jobs[args.worker],source,protocol,archive,args.device,args.canary)
        return
    historical={}
    for name in ("AVENDI_Y4_FULL.zip","AVENDI_Y6_FULL.zip"):
        inputs=args.inputs or Path("/kaggle/input")
        hits=list(inputs.rglob(name)) if inputs.is_dir() else []
        if len(hits)>1:raise ValueError("ambiguous mount "+name)
        if hits:historical[name]=hits[0]
    devices=["cpu"] if args.canary else ["cuda:0","cuda:1"]
    import torch
    if not args.canary and torch.cuda.device_count()<2:
        raise RuntimeError("owner FULL requires two GPUs")
    cutoff=time.monotonic()+max(0,args.minutes-(0 if args.canary else 30))*60
    done=verified(root,jobs,source,protocol)
    errors={}; stop=None; held={}
    def launch(key,device):
        work=root/"jobs"/key
        work.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,"-m",MODULE,"--root",str(root),"--worker",key,"--device",device]
        if args.canary: cmd+=["--canary"]
        mounted=historical.get(jobs[key].get("optional_archive"),archive)
        if mounted: cmd+=["--archive",str(mounted)]
        with (work/"worker.log").open("a",encoding="utf-8") as log:
            try:
                return subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=max(.1,cutoff-time.monotonic())).returncode
            except subprocess.TimeoutExpired:
                return "DEFERRED_CLOCK"
    try:
        while True:
            eligible,held=classify(root,jobs,done,archive,source,protocol,historical)
            eligible=[k for k in eligible if k not in errors]
            if not eligible:break
            if time.monotonic()>=cutoff:
                stop="session clock";break
            state_bytes=sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
            if shutil.disk_usage(root).free < state_bytes+2*1024**3:
                stop="export disk reserve";break
            wave=eligible[:len(devices)]
            with ThreadPoolExecutor(len(devices)) as pool:
                codes=list(pool.map(launch,wave,devices[:len(wave)]))
            for k,code in zip(wave,codes):
                if code=="DEFERRED_CLOCK": stop="session clock"
                elif code: errors[k]=code
                else:
                    try: done.update(verified(root,jobs,source,protocol,[k]))
                    except (ValueError,KeyError,OSError) as exc: errors[k]=str(exc)
            if stop:break
    finally:
        exclusions={k:v for k,v in held.items() if v.startswith("excluded_by")}
        pending=sorted(set(jobs)-done-set(exclusions))
        status="PARTIAL" if pending else "REGISTERED_WORK_FINISHED"
        summary={**identity,"status":status,"engineering_canary":args.canary,"registered":len(jobs),
                 "completed":sorted(done),"excluded":exclusions,"pending":pending,"reasons":held,"errors":errors,"stop":stop}
        write(root/"CAMPAIGN.json",summary)
        try:
            write(root/"comparisons.json",report.analyze(root))
        except Exception as exc:
            write(root/"comparisons.json",{"status":"RESCORE_FAILED","detail":str(exc)})
        export(root,args.output,source,protocol,status)
    if errors:
        raise RuntimeError(f"{len(errors)} workers failed; see FULL logs")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("work/y8"));p.add_argument("--output",type=Path,default=Path("."))
    p.add_argument("--device",default="cpu");p.add_argument("--canary",action="store_true")
    p.add_argument("--worker");p.add_argument("--inventory",action="store_true");p.add_argument("--preflight",action="store_true")
    p.add_argument("--minutes",type=float,default=float(os.getenv("PLANTHIR_SESSION_MINUTES",360)))
    p.add_argument("--inputs",type=Path)
    p.add_argument("--resume",type=Path,default=os.getenv("PLANTHIR_RESUME_INPUT"));p.add_argument("--archive",type=Path)
    args=p.parse_args()
    if args.inventory:print(json.dumps(registry(),indent=2))
    elif args.preflight:print(preflight(args.device))
    else:execute(args)


if __name__=="__main__":
    main()
