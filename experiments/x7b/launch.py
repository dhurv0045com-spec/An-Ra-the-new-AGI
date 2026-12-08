"""X7B production entrypoint, immutable migration and verified incremental publication."""
import argparse
import functools
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import zipfile

from experiments.x7.custody import digest, file_sha, locate, write_json
from experiments.x7.design import bind as legacy_bind, registry as legacy_registry
from experiments.x7.release import publish, verify_volume
from .archive_probe import OWNER_SHA, SOURCE
from .campaign import discover_and_extract_volumes, run_dynamic_session
from .design import choose, crosswalk, gate, registry, registry_digest_payload
from .finalize import finalize
from .telemetry import sample_devices

OLD_PROTOCOL="e7683ef4731726aa7e5282121bae180bfb0500a00c79c3e0d9e793f5f6796901"


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def verify_header(root,source,protocol):
    if read(root/"X7_VOLUME.json")!={"source":source,"protocol":protocol}:
        raise ValueError("Volume source/protocol mismatch")
    manifest=read(root/"VOLUME_MANIFEST.json")
    required={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name not in ("X7_ANALYSIS.zip","VOLUME_MANIFEST.json")}
    if set(manifest)!=required:raise ValueError("Volume inventory mismatch")


def legacy_sources():
    # Lock every tracked package used by the historical worker including tokenizer and optimizer.
    if subprocess.run(["git", "cat-file", "-e", f"{SOURCE}^{{commit}}"], capture_output=True).returncode != 0:
        subprocess.run(["git", "fetch", "--depth", "1", "origin", SOURCE], check=False)
    roots=["experiments/x7","experiments/x6","experiments/x4","anra_v5"]+[p.name for p in Path(".").glob("v5_*") if p.is_dir() and not p.name.startswith("v5_runs")]
    delta=subprocess.run(["git","diff","--quiet",SOURCE,"HEAD","--",*roots])
    if delta.returncode:raise ValueError("Legacy source closure differs or archived commit unavailable")


def spec_for(job,source,chosen,parent="",sha=""):
    d=job.to_dict()
    return dict(arch=job.arch,objective=chosen if job.objective=="selected" else job.objective,
                recipe=job.recipe,scale=job.scale,stage=job.stage,arm=job.arm,seed=job.seed,
                updates=job.updates,source=source,parent=parent,parent_sha256=sha,effective_batch=16,
                microbatch=4 if job.recipe in ("belief","episodes","broad_belief_mixed") else 2,
                lr=.0001,dev_seed=82071,dev_parents_per_family=64,kind=d["kind"],levels=d["levels"])


def latest_receipts(roots, jobs, source, historical):
    findings={}
    for job in jobs:
        jid=job.id
        variants=[(r,jid,False) for r in roots]
        if job.original_job_ids and job.original_job_ids[0] in historical:
            variants+= [(r,job.original_job_ids[0],True) for r in historical[job.original_job_ids[0]]]
        for r,name,old in variants:
            p=r/name/"receipt.json"
            if not p.is_file():continue
            rec=read(p)
            if rec["id"]!=name or rec["spec_sha256"]!=digest(rec["spec"]) or rec["spec"]["source"]!=(SOURCE if old else source):
                raise ValueError("Incompatible receipt: "+name)
            if rec["spec"]["updates"]!=job.updates or rec["state"]["step"]!=job.updates:raise ValueError("Incomplete receipt")
            if old:
                original=next(o for o in legacy_registry() if o.id==name)
                bound,_=legacy_bind(original,original.objective,SOURCE)
                if rec["spec"]!=bound:raise ValueError("Altered historical spec")
            if not old:
                expected = spec_for(job, source, rec["spec"]["objective"],
                                    rec["spec"]["parent"], rec["spec"]["parent_sha256"])
                if digest(expected) != rec["spec_sha256"]:
                    raise ValueError("Registered configuration mismatch: "+name)
                if job.dependencies and rec["spec"]["parent"] not in job.dependencies:
                    raise ValueError("Unexpected checkpoint parent: "+name)
            if job.kind=="train":
                if not (r/name/(rec["checkpoint"]+".pt")).is_file() and not any((v/name/(rec["checkpoint"]+".pt")).exists() for v in roots):
                    raise ValueError("Receipt missing its checkpoint: "+name)
            if jid in findings and rec!=findings[jid]:raise ValueError("Conflicting receipts: "+name)
            findings[jid]=rec
    return findings


def training_task(jd,lane,output,deadline,*,roots,source,donor,old_roots,leaf_hashes):
    import torch
    from .worker import run_job
    from .design import JobSpec
    from .ladders import evaluate_ladder
    from .models import build_x7b_model
    job=JobSpec(**{k:v for k,v in jd.items() if k in JobSpec.__dataclass_fields__})
    root=Path(output)
    if shutil.disk_usage(root).free<3*1024**3:return {"status":"DEFERRED_STORAGE"}
    if jd.get("legacy_resume"):
        from experiments.x7.worker import run_job as old_worker
        old=next(o for o in legacy_registry() if o.id==job.original_job_ids[0])
        spec,key=legacy_bind(old,old.objective,SOURCE)
        folder=root/"legacy_x7"
        if locate([folder,*old_roots],old.id,key) is None:raise ValueError("Missing partial GrammarCE training checkpoint")
        state=old_worker(spec,old.id,folder,old_roots,lane,deadline)
        return {"status":state}
    parent_path=jd.get("parent_path")
    spec=spec_for(job,source,jd.get("selection"),jd.get("parent_id",""),jd.get("parent_sha",""))
    if job.kind=="evaluation":
        if file_sha(parent_path)!=spec["parent_sha256"]:raise ValueError("Diagnostic parent mismatch")
        model=build_x7b_model(job.arch,job.scale,seed=job.seed).to(lane)
        model.load_state_dict(torch.load(parent_path,map_location="cpu",weights_only=True)["model"])
        batch=evaluate_ladder(model,device=lane,seed=job.seed,per_cell=64,families=[job.arm],levels=job.levels)
        out=root/job.id;out.mkdir(exist_ok=True,parents=True);write_json(out/"ladder.json",batch)
        write_json(out/"receipt.json",dict(id=job.id,spec=spec,spec_sha256=digest(spec),state={"step":0},
                 checkpoint=spec["parent_sha256"],artifact=digest(batch),score=sum(r["correct"] for r in batch["records"])/len(batch["records"])))
        return {"status":"COMPLETE"}
    # Recover already-computed shards for the interrupted milestone only.
    ck=locate([root,*roots],job.id,digest(spec))
    if ck:
        ptr=read(ck.parent/"checkpoint.json")
        for r in roots:
            src=r/job.id/"eval-chunks"/str(ptr["step"])
            if src.is_dir() and r!=root:
                dst=root/job.id/"eval-chunks"/str(ptr["step"]);dst.mkdir(parents=True,exist_ok=True)
                for child in src.glob("*.json"):
                    target=dst/child.name
                    if not target.exists():shutil.copy2(child,target)
                    elif file_sha(target)!=file_sha(child):raise ValueError("Conflicting evaluation shards")
    if job.stage=="S5Q":
        from .admission import qualify_configuration
        from dataclasses import replace
        qualify_configuration(replace(job,objective=spec["objective"]),lane,root)
    state=run_job(spec,job.id,root,roots,lane,deadline,parent_path,donor)
    return {"status":state}


def launch(root,inputs,minutes,source):
    from .admission import validate_live_devices
    root=Path(root);inputs=Path(inputs);root.mkdir(exist_ok=True,parents=True)
    profile=read(root/"X7B_GPU_PROFILE.json")
    if profile["status"]!="PASS" or profile["source"]!=source:raise ValueError("Complete production preflight at this source first")
    validate_live_devices(expected_source=source)
    jobs=registry();by_id={j.id:j for j in jobs}
    header=dict(source=source,protocol=registry_digest_payload())
    if (root/"X7_VOLUME.json").exists() and read(root/"X7_VOLUME.json")!=header:raise ValueError("Output belongs to another research version")
    legacy_sources()
    write_json(root/"X7_VOLUME.json",header)
    with tempfile.TemporaryDirectory(prefix="x7b-input-") as tmp:
        folders=[p.parent for p in inputs.rglob("X7_VOLUME.json")]
        archives=[p for p in inputs.rglob("*.zip") if p.name in ("X7_ALL_OUTPUTS.zip","ELENDRIL_V8_X7_KAGGLE_T4X288937eff1c.zip")]
        if not archives and not folders:
            for p in inputs.rglob("*.zip"):
                if p.name=="ELENDRIL_V8_X6_FULL.zip":continue
                try:
                    with zipfile.ZipFile(p) as z:
                        if any(Path(n).name=="X7_VOLUME.json" for n in z.namelist()):archives.append(p)
                except zipfile.BadZipFile:continue
        if len(archives)>1:raise ValueError("Multiple original archives supplied")
        volumes=discover_and_extract_volumes(folders+archives,tmp,
                expected_archive_sha256={str(p.resolve()):OWNER_SHA for p in archives if p.name=="X7_ALL_OUTPUTS.zip"},expected_sources=[source,SOURCE])
        old=[];prior=[]
        for v in volumes:
            h=read(v/"X7_VOLUME.json")
            if h["source"]==SOURCE:verify_header(v,SOURCE,OLD_PROTOCOL);old.append(v)
            else:verify_header(v,source,header["protocol"]);prior.append(v)
        if not old:raise FileNotFoundError("Mount the original X7_ALL_OUTPUTS.zip or its complete extracted volume")
        donors=list(inputs.rglob("ELENDRIL_V8_X6_FULL.zip"))
        donor=donors[0] if donors else None
        leaves=read(Path("research/x7/X6_BASELINE.json"))["parent_leaves"]
        if donor:
            import hashlib
            with zipfile.ZipFile(donor) as z:
                for key,value in leaves.items():
                    with z.open("jobs/"+key+"/leaf_model.pt") as f:
                        if hashlib.file_digest(f,"sha256").hexdigest()!=value:raise ValueError("Invalid X6 parent "+key)
        old_extra=[p/"legacy_x7" for p in [root,*prior] if (p/"legacy_x7").exists()]
        oldroots=old+old_extra
        historical={p.parent.name:oldroots for v in old for p in v.glob("*/checkpoint.json")}
        # Binding the import to the previously published checkpoint digests also checks directory mounts.
        import_info=read(Path("Experiment Result/V8-X7/OWNER_RUN_01_METRICS.json"))["arms"]
        for name,row in import_info.items():
            if not any((v/name/(row["checkpoint_sha256"]+".pt")).is_file() for v in old):
                raise ValueError("Historical checkpoint absent: "+name)
        if set(historical)!=set(import_info):raise ValueError("Unexpected historical checkpoint set")
        originals={j.id:j for j in legacy_registry()}
        for name,row in import_info.items():
            ospec,okey=legacy_bind(originals[name],originals[name].objective,SOURCE)
            original_ck=locate(old,name,okey)
            if original_ck is None or original_ck.stem!=row["checkpoint_sha256"]:raise ValueError("Historical identity mismatch")
        legacy_out=root/"legacy_x7";legacy_out.mkdir(exist_ok=True)
        oldroots=list(dict.fromkeys([*oldroots,legacy_out]))
        historical={name:oldroots for name in historical}
        roots=[root,*prior]
        receipts=latest_receipts(roots,jobs,source,historical)
        dispatched=[j.to_dict() for j in jobs]
        mapped={j["job_id"]:j for j in dispatched}
        # Conservative per-update rate including CPU work; full-panel evaluation has its own measured allowance.
        by_signature={(r["arch"],r["scale"],r["objective"],r["recipe"]):r for r in profile["rows"]}
        for j in dispatched:
            r=by_signature.get(tuple(j[k] for k in ("arch","scale","objective","recipe")))
            j["priority"]=(0 if j["original_job_ids"]==("S2_grammar-ce-v2_S20_7",) or j["arm"]=="belief-ce" else
                           1 if j["stage"] in ("S5","S3B","DIAG") else 2 if j["stage"]=="S3" and j["arch"] in ("Base","P-Ref+","C-READ+","C-REL+") else 4)
            if r and j["updates"]:
                # Time slicing at safe boundaries allows even long S50 jobs to make session progress.
                j["estimated_seconds"]=min(2700, max(60,r["optimization_seconds"]*64+600))
        from anra_v5.palantiri import CampaignOrchestrator,SessionJob
        native=[SessionJob(j.id,j.arch,j.seed,j.seed,j.updates,session=j.stage) for j in jobs if j.id not in receipts]
        if native:
            rate=max(.01,sum(r["optimization_seconds"] for r in profile["rows"])/(2*len(profile["rows"])))
            CampaignOrchestrator(campaign_id="X7B",source_commit=source,work_dir=root/"inventory",
                                 max_minutes=minutes,reserve_minutes=20).run_registered_plan(
                native,devices=("cuda:0","cuda:1"),inventory_only=True,measured_seconds_per_update=rate,
                per_job_disk_bytes=600*1024**2)
        def eligible(j,done):
            job=by_id[j["job_id"]]
            if job.stage=="S1" and not donor:return False,"BLOCKED_MISSING_X6_LEAF"
            missing=done-set(receipts)
            if missing:
                receipts.update(latest_receipts(roots,[by_id[k] for k in missing],source,historical))
                if not missing<=receipts.keys():raise ValueError("Completed worker returned without receipts")
            reason=gate(job,receipts)
            if reason:return False,reason
            row=mapped[job.id];row["selection"]=choose(receipts) if job.objective=="selected" else None
            if job.original_job_ids==("S2_grammar-ce-v2_S20_7",):row["legacy_resume"]=True
            for parent in job.dependencies:
                if parent in leaves:row.update(parent_id=parent,parent_sha=leaves[parent]);continue
                r=receipts[parent];ck=next((path for v in [*roots,*oldroots] if (path:=v/r["id"]/(r["checkpoint"]+".pt")).is_file()),None)
                if not ck:raise ValueError("Missing verified parent "+parent)
                row.update(parent_id=parent,parent_path=str(ck),parent_sha=r["checkpoint"])
            j.update(row)
            return True,None
        worker=functools.partial(training_task,roots=prior,source=source,donor=donor,old_roots=oldroots,leaf_hashes=leaves)
        end=profile["started_unix"]+minutes*60
        available=(end-time.time())/60
        if available<=22:raise RuntimeError("Preflight consumed session budget; resume with sufficient time")
        try:
            with sample_devices(root):
                result=run_dynamic_session(jobs=dispatched,output=root,worker=worker,lanes=["cuda:0","cuda:1"],
                                           session_minutes=available,reserve_minutes=20,completed=set(receipts),
                                           receipts={k:{"score":v["score"]} for k,v in receipts.items()},dependencies=eligible)
                status=read(root/"PENDING_QUEUE.json")["status"]
                scientific=finalize(root,[*roots,*oldroots],jobs,status,device="cuda:0",deadline=end-600)
            final=dict(status=scientific["status"],training=result["status"],errors=result["errors"],
                       registered=len(jobs),completed=len(result["completed"]),source=source)
            write_json(root/"FINAL_STATUS.json",final)
        finally:
            try:
                publish(root)
                verify_volume(root)
            except Exception as exc:
                write_json(root/"FINAL_STATUS.json",dict(status="EXPORT_FAILED",error=str(exc),source=source))
                raise
        return final


def main():
    p=argparse.ArgumentParser();p.add_argument("--inventory",action="store_true");p.add_argument("--full",action="store_true")
    p.add_argument("--output",type=Path);p.add_argument("--input",type=Path,default=Path("/kaggle/input"))
    p.add_argument("--minutes",type=float,default=300);args=p.parse_args()
    if args.inventory:
        rows=registry();print(json.dumps(dict(jobs=len(rows),originals=len(crosswalk()),stages=sorted({j.stage for j in rows}),protocol=registry_digest_payload())));return
    if not args.full or args.output is None:p.error("Use --inventory or --full --output PATH")
    src=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    print(json.dumps(launch(args.output,args.input,args.minutes,src)))
if __name__=="__main__":main()

