"""Owner-run paired acquisition pilot, with immutable FULL-campaign coverage ledger."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import torch
from historical import source_audit
from learner import (atomic_json, digest, evaluate, initialize, lr_at, restore,
                     save_checkpoint, training_rows, train_step)
from qualification import exact_witnesses, verify_live, verify_registry
from register import build, HEX, HERE

def run_lane(job, lane, folder, cutoff, identity):
    device=torch.device("cuda",lane)
    torch.cuda.set_device(device)
    folder.mkdir(parents=True,exist_ok=True)
    model,opt,scaler=initialize(job,device)
    journal=[]
    step=0
    if (folder/"latest.json").exists():
        ck,_=restore(folder,"latest",device)
        if ck["identity"]!=identity: raise ValueError("resume identity mismatch")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["torch_rng"].cpu())
        torch.cuda.set_rng_state(ck["cuda_rng"].cpu(),device)
        step,journal=ck["step"],ck["journal"]
    try:
        while step<job["updates"] and time.time()<cutoff:
            start=time.monotonic()
            for g in opt.param_groups: g["lr"]=lr_at(step,job["updates"],3e-4)
            loss,success,norm=train_step(model,opt,scaler,training_rows(job,step),device,4)
            torch.cuda.synchronize()
            journal.append({"step":step,"loss":loss,"applied":success,"norm":norm,"seconds":time.monotonic()-start})
            step+=int(success)
            if not success and len(journal)>=8 and all(not j["applied"] for j in journal[-8:]):
                raise FloatingPointError("repeated skipped updates")
            if step and step%128==0 and success:
                save_checkpoint(folder,model,opt,scaler,step,identity,device,"acquisition",journal)
            if len(journal)==40:
                sample=sorted(j["seconds"] for j in journal[8:])
                estimate=1.25*sample[28]*(job["updates"]-step)
                atomic_json(folder/"timing.json",{"projected_training_seconds":estimate,"peak_vram":torch.cuda.max_memory_reserved(device)})
                if time.time()+estimate>cutoff: break
    finally:
        save_checkpoint(folder,model,opt,scaler,step,identity,device,"acquisition",journal)
        atomic_json(folder/"trajectory.json",journal)
    metrics=None
    if step==job["updates"] and time.time()<cutoff:
        # A small diagnostic panel has its own identity and cannot promote any arm.
        metrics=evaluate(model,job,device,"dev",folder/"public_predictions.jsonl",worlds=5,cases=2)
    atomic_json(folder/"receipt.json",{"job":job["id"],"step":step,"stage":"acquisition pilot","development_diagnostic":metrics,"complete_registered_job":False})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--minutes",type=int,default=660)
    p.add_argument("--resume",type=Path)
    p.add_argument("--lane",type=int)
    p.add_argument("--cutoff",type=float)
    args=p.parse_args()
    if not 1<=args.minutes<=720: raise ValueError("invalid owner session limit")
    root=HERE.parents[1]
    manifest=json.loads((root/"SOURCE_MANIFEST.json").read_text())
    identity=hashlib.sha256((root/"SOURCE_MANIFEST.json").read_bytes()).hexdigest()
    jobs=build()["jobs"]
    pair=[next(j for j in jobs if j["group"]=="G" and j["arm"]==arm and j["initialization_seed"]==7) for arm in ("rope","qios")]
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if args.lane is not None:
        job=pair[args.lane]
        run_lane(job,args.lane,out/job["id"],args.cutoff,identity+job["id"])
        return
    from anra_v5.planthir.archives import export_session_archives, verify_session_archive,safe_extract_planthir_archive
    evidence=out/"evidence"
    evidence.mkdir(exist_ok=True)
    start=time.time()
    if args.resume:
        verify_session_archive(args.resume,expected_source_commit=manifest["implementation"])
        if any(evidence.iterdir()): raise ValueError("resume needs empty evidence destination")
        safe_extract_planthir_archive(args.resume,evidence)
    try:
        atomic_json(evidence/"coverage.json",{j["id"]:"REGISTERED_PENDING_FULL_QUALIFICATION" for j in jobs})
        atomic_json(evidence/"qualification.json",dict(count=verify_registry(),audit=source_audit(),math=exact_witnesses(),path=verify_live()))
        if torch.cuda.device_count()!=2 or any("T4" not in torch.cuda.get_device_name(i) for i in range(2)):
            raise RuntimeError("two physical T4 devices required")
        if shutil.disk_usage(out).free<3*1024**3: raise RuntimeError("insufficient checkpoint/export space")
        cutoff=start+60*(args.minutes-60)
        if time.time()>=cutoff: return
        def launch(lane):
            subprocess.run([sys.executable,__file__,"--out",str(evidence),"--lane",str(lane),"--cutoff",str(cutoff)],check=True)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            list(pool.map(launch,range(2)))
    finally:
        from reporting import analyze
        try:
            analyze(evidence,HERE/"EXPERIMENT_REGISTRY.json",output=evidence/"RESULTS.md")
        except Exception as exc:
            atomic_json(evidence/"analysis_failure.json",{"message":str(exc)})
        files={p.relative_to(evidence).as_posix():p for p in evidence.rglob("*") if p.is_file() and p.name!="BUNDLE_MANIFEST.json" and not p.name.endswith(".tmp")}
        if files:
            receipt=export_session_archives(evidence,out/"delivery",prefix="HEXCORE",full_files=files,
                analysis_files={k:v for k,v in files.items() if not k.endswith(".pt")},
                status="PARTIAL",source_commit=manifest["implementation"],protocol_sha256=identity,
                include_v6_manifest=True,rescore={"status":"ENGINEERING_PILOT"})
            for archive in receipt["archives"].values():
                verify_session_archive(archive,expected_source_commit=manifest["implementation"])

if __name__=="__main__": main()
