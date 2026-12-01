"""Adaptive dual-device execution of the registered Hexcore study."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from learner import atomic_json
from register import HERE, FRESH, build, jid

GROUP_ORDER = ("G","S","E","F","O","R","D","B")
CONTROLS = {"G":("rope","gru"),"S":("rope",),"E":("parent","sham","dense"),
            "R":("finetune","fixed-null"),"O":("adamw","muon"),"F":("000",)}

def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

def complete(receipt):
    return receipt.get("complete_registered_job") is True and receipt.get("status")=="COMPLETE"

def delta(arm,control):
    if "primary_score" not in arm or "primary_score" not in control:
        return None
    if arm.get("retrieval_score",1)<control.get("retrieval_score",1)-.02: return None
    return arm["primary_score"]-control["primary_score"]

def decide(jobs, receipts):
    """Select contrasts using development outcomes; selection is independent of sealed data."""
    byid={j["id"]:j for j in jobs}
    required=set()
    nominated=[]
    for j in jobs:
        g,a,s,seed=(j[k] for k in ("group","arm","scale","initialization_seed"))
        if seed in (0,7) or g=="B":
            required.add(j["id"])
        controls=CONTROLS.get(g,())
        if seed!=7 or not controls or a in controls: continue
        def differences(k):
            ids=[jid(g,x,s,k) for x in (a,*controls)]
            evidence=[receipts.get(i,{}) for i in ids]
            if not all(map(complete,evidence)): return None
            d=[delta(evidence[0],ref) for ref in evidence[1:]]
            return min(d) if all(v is not None for v in d) else None
        initial=differences(7)
        if initial is None or initial<.03: continue
        for k in (19,41):
            for x in ((tuple(f"{i:03b}" for i in range(8))) if g=="F" else (a,*controls)):
                required.add(jid(g,x,s,k))
        ds=[differences(k) for k in (7,19,41)]
        if all(v is not None for v in ds) and sum(ds)/3>=.03 and sum(v>0 for v in ds)>=2 and g in ("G","R","E","S"):
            domain={"S":"native","G":"native","R":"donor","E":"graft"}[g]
            nominated.append((domain,-sum(ds)/3,j["id"],j))
    # All possible competing screening/replication cohorts must be terminal
    # before freezing a winner; a partially completed session cannot open confirm.
    return required, nominated

def fresh_ids(winners, jobs):
    ids=set()
    for j in winners:
        for k in FRESH:
            for a in (j["arm"],*CONTROLS[j["group"]]):
                ids.add(jid(j["group"],a,j["scale"],k))
    parents={j["id"]:j["parent"] for j in jobs}
    return ids|{parents[i] for i in ids if parents[i]}

def worker(job, lane, folder, cutoff, identity, split):
    g=job["group"]
    folder.mkdir(exist_ok=True,parents=True)
    if g=="D":
        from historical import point7
        result=point7(job["arm"],folder)
        atomic_json(folder/"receipt.json",dict(job=job["id"],status="COMPLETE",complete_registered_job=True,identity=identity,summary=result["summary"]))
        return
    if g in ("B","E"):
        import historical_worker as backend
    else:
        import scientific_worker as backend
    if split:
        result=backend.evaluate_locked(job,lane,folder,cutoff,identity,split)
        if not result or result.get("status","COMPLETE") not in ("COMPLETE","VERIFIED"):
            raise ValueError("sealed evaluation did not finish")
        atomic_json(folder/(split+"_receipt.json"),{"result":result,"identity":identity,"status":"COMPLETE"})
    else:
        backend.run(job,lane,folder,cutoff,identity)

def artifact_bytes(root):
    total=0
    for item in root.rglob("*"):
        try:
            if item.is_file(): total+=item.stat().st_size
        except FileNotFoundError:
            continue  # a worker atomically advanced a checkpoint
    return total

def estimated_fit_seconds(job,folder,receipts_dir):
    # Use completed paired-protocol journals when available. The two shipped
    # seed-7 pilot medians are fallback measurements only for their own recipe.
    reference=receipts_dir/jid(job["group"],job["arm"],job["scale"],7)/"trajectory.json"
    observations=[r["seconds"] for r in read(reference) if r.get("applied") and r.get("seconds",0)>0] if reference.exists() else []
    estimate=None
    if len(observations)>=32:
        estimate=sorted(observations)[int(.9*(len(observations)-1))]
    elif job["group"]=="G" and job["scale"]=="S3":
        estimate={"rope":.066,"qios":1.17}.get(job["arm"])
    if estimate is None: return None
    completed=read(folder/"latest.json").get("step",0)
    if not completed and (folder/"pilot.pt").is_file(): completed=1024
    horizon=job["updates"]+job.get("adaptation_updates",0)
    return max(0,horizon-completed)*estimate*1.25

def run(args, jobs, evidence, manifest, session_end):
    import torch
    from qualification import exact_witnesses, verify_live, verify_registry
    from historical import source_audit
    from anra_v5.planthir.custody import ConfirmLock
    if torch.cuda.device_count()!=2 or any("T4" not in torch.cuda.get_device_name(i) for i in range(2)):
        raise RuntimeError("Select the Kaggle GPU T4 x2 accelerator")
    atomic_json(evidence/"qualification.json",dict(registered=verify_registry(),history=source_audit(),math=exact_witnesses(),cpu=verify_live(),devices=[verify_live(f"cuda:{i}") for i in range(2)]))
    records={j["id"]:j for j in jobs}
    attempted=set()
    active={}
    cutoff=session_end-60*60
    lock_path=evidence/"cohort.json"
    def queue_key(j):
        g=j["group"]
        return (j["initialization_seed"] in FRESH,
                0 if g=="G" and j["arm"] in ("rope","qios") and j["initialization_seed"]==7 else 1,
                0 if j["initialization_seed"] in (0,7) else 1,
                GROUP_ORDER.index(g),{"S3":0,"S9":1,"S20":2}.get(j["scale"],0),j["id"])
    while True:
        for lane,(p,log,key) in list(active.items()):
            rc=p.poll()
            if rc is None and time.time()>cutoff+90:
                p.terminate()
                try: p.wait(15)
                except subprocess.TimeoutExpired: p.kill(); p.wait()
                rc=p.returncode
            if rc is not None:
                log.close()
                print(f"Finished {key[0]} {key[1] or 'fit'} with exit {rc}",flush=True)
                if rc:
                    atomic_json(evidence/key[0]/("failure_"+(key[1] or "fit")+".json"),{"returncode":rc,"log":log.name})
                del active[lane]
        receipts={i:read(evidence/i/"receipt.json") for i in records}
        wanted,nominated=decide(jobs,receipts)
        eligible={i for i in wanted if records[i]["parent"] is None or complete(receipts[records[i]["parent"]])}
        finished={i for i,r in receipts.items() if complete(r)}
        terminal=finished|{i for i,r in receipts.items() if r.get("status","").startswith(("GATED","BLOCKED","INELIGIBLE"))}
        selection_jobs={i for i in wanted if records[i]["group"] in ("G","S","R","E")}
        if not lock_path.exists() and selection_jobs<=terminal:
            best={}
            for domain,_,_,j in sorted(nominated,key=lambda v:v[:3]): best.setdefault(domain,j)
            fresh=fresh_ids(best.values(),jobs)
            atomic_json(lock_path,{"winners":[j["id"] for j in best.values()],"required":sorted(fresh)})
        cohort=read(lock_path).get("required",[])
        eligible.update(i for i in cohort if not records[i]["parent"] or records[i]["parent"] in finished)
        probes=[]
        if cohort:
            lock=ConfirmLock(evidence/"confirm_lock.json")
            lock.seal(cohort,source_commit=manifest["implementation"])
            if set(cohort)<=finished and lock.unlock_if_ready(sorted(finished))["unlocked"]:
                probes=[(i,split) for i in cohort for split in ("confirm","transfer") if not (evidence/i/(split+"_receipt.json")).exists()]
        queue=probes+[(j["id"],"") for j in sorted(jobs,key=queue_key) if j["id"] in eligible-terminal]
        queue=[k for k in queue if k not in attempted]
        atomic_json(evidence/"coverage.json",{i:receipts[i].get("status") or ("RUNNING" if any(v[2][0]==i for v in active.values()) else "FAILED_THIS_SESSION" if (evidence/i/"failure_fit.json").exists() else "PENDING" if i in eligible else "CONDITIONAL") for i in records})
        # Leave enough free space to publish both evidence views while old session
        # archives may still occupy disk. Never admit work on pooled VRAM.
        live_bytes=artifact_bytes(evidence) if not active or queue else 0
        if time.time()<cutoff and shutil.disk_usage(evidence).free>2*live_bytes+3*1024**3:
            for lane in (0,1):
                if lane in active or not queue: continue
                key=queue.pop(0)
                folder=evidence/key[0]
                folder.mkdir(exist_ok=True)
                estimate=estimated_fit_seconds(records[key[0]],folder,evidence) if not key[1] else None
                if estimate is not None and time.time()+estimate>cutoff:
                    # Continue scanning the queue: a shorter registered contrast may fit.
                    attempted.add(key)
                    atomic_json(folder/"admission.json",{"status":"DEFERRED_TIME","estimated_training_seconds":estimate})
                    continue
                log=(folder/"worker.log").open("a",encoding="utf-8")
                command=[sys.executable,__file__,"--out",str(evidence.parent),"--job",key[0],"--lane",str(lane),"--cutoff",str(cutoff)]
                if key[1]: command.extend(("--split",key[1]))
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(lane))
                active[lane]=(subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env),log,key)
                attempted.add(key)
                print(f"GPU {lane}: {key[0]} {key[1] or 'fit'}; {max(0,int(cutoff-time.time()))//60} experiment minutes remaining",flush=True)
        if not active:
            if queue and time.time()<cutoff and shutil.disk_usage(evidence).free>2*live_bytes+3*1024**3: continue
            break
        time.sleep(3)
    atomic_json(evidence/"session.json",{"registered":len(jobs),"completed":len(finished),"cohort":cohort,"attempted":len(attempted),"status":"PARTIAL" if wanted-terminal or (cohort and not all((evidence/i/(sp+"_receipt.json")).exists() for i in cohort for sp in ("confirm","transfer"))) else "COMPLETE_ELIGIBLE"})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--minutes",type=int,default=720)
    p.add_argument("--pilot",type=Path)
    p.add_argument("--resume",type=Path)
    p.add_argument("--job"); p.add_argument("--split",choices=("confirm","transfer"))
    p.add_argument("--cutoff",type=float); p.add_argument("--lane",type=int)
    args=p.parse_args()
    if not 1<=args.minutes<=720: raise ValueError("invalid session minutes")
    start=time.time()
    manifest=read(HERE.parents[1]/"SOURCE_MANIFEST.json")
    identity=manifest["implementation"]
    jobs=build()["jobs"]
    evidence=args.out.resolve()/"evidence"
    evidence.mkdir(parents=True,exist_ok=True)
    if args.job:
        job=next(j for j in jobs if j["id"]==args.job)
        worker(job,0,evidence/args.job,args.cutoff,identity+args.job,args.split)
        return
    from anra_v5.planthir.archives import export_session_archives,verify_session_archive,safe_extract_planthir_archive
    if args.resume:
        verify_session_archive(args.resume,expected_source_commit=identity)
        if any(evidence.iterdir()): raise ValueError("restore to an empty output directory")
        safe_extract_planthir_archive(args.resume,evidence)
    bound=evidence/"implementation.json"
    if bound.exists() and read(bound)["commit"]!=identity: raise ValueError("previous output belongs to another source revision")
    atomic_json(bound,{"commit":identity})
    if args.pilot:
        from pilot_import import import_pilot
        import_pilot(args.pilot,evidence)
    try:
        run(args,jobs,evidence,manifest,start+60*args.minutes)
    finally:
        from sealed_report import analyze_locked
        atomic_json(evidence/"sealed_claims.json",analyze_locked(evidence,jobs,CONTROLS))
        from reporting import analyze
        try: analyze(evidence,HERE/"EXPERIMENT_REGISTRY.json",output=evidence/"RESULTS.md")
        except Exception as e: atomic_json(evidence/"analysis_failure.json",{"message":str(e)})
        files={p.relative_to(evidence).as_posix():p for p in evidence.rglob("*") if p.is_file() and p.name!="BUNDLE_MANIFEST.json" and not p.name.endswith((".pending",".tmp"))}
        summary={k:v for k,v in files.items() if not k.endswith((".pt",".pth",".zip"))}
        receipt=export_session_archives(evidence,args.out/"delivery",prefix="HEXCORE_CAMPAIGN",full_files=files,analysis_files=summary,
            include_v6_manifest=True,source_commit=identity,protocol_sha256=hashlib.sha256((HERE/"EXPERIMENT_REGISTRY.json").read_bytes()).hexdigest(),
            status=read(evidence/"session.json").get("status","PARTIAL"),rescore={"status":"SEE_RESULTS"})
        for artifact in receipt["archives"].values(): verify_session_archive(artifact,expected_source_commit=identity)

if __name__=="__main__": main()

