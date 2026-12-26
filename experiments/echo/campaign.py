"""Two isolated T4 lanes, block checkpoints and portable evidence."""
import argparse
import json
import os
from pathlib import Path
import shutil
from statistics import mean, stdev
import subprocess
import sys
import time
import traceback
from zipfile import ZipFile, ZIP_DEFLATED

from anra_v5.palantiri import GauntletBridge
from .train import atomic, config, fit, key

SEEDS = (701, 727, 751)
CONDITIONS = ("stationary", "changing")
PROTOCOL = "BALAH-ECHO-01"
PREFLIGHT = [("gauntlet", cmd) for cmd in ("selfcheck","calibrate-v4","calibrate-ivil")]
PREFLIGHT += [("anra_v5.palantiri", cmd) for cmd in ("shield","scientific-shield","level9-shield")]


def plan():
    # All arms at the smaller width before scaling. Adjacent pairs share a data seed.
    return [config(a, s, "kaggle", c, w) for w in (96,192) for s in SEEDS
            for c in CONDITIONS for a in ("local","echo","lag1","rates","recent","recurrent")]


def assignments(jobs, lane_id):
    # Alternate hardware within each six-arm block across curricula/seeds.
    return [job for i,job in enumerate(jobs) if (i+i//6)%2 == lane_id]


def lane(root, jobs, source, deadline, device):
    for cfg in jobs:
        if time.monotonic() >= deadline:
            return
        name = key(cfg)
        try:
            result = fit(root, cfg, source, device, until=deadline)
            if result is None:
                return
            print("cold verified", name, result["stage1"]["counts"], flush=True)
        except Exception:
            error = traceback.format_exc()
            print(error, flush=True)
            atomic(root/(name+".error.json"), {"job":name, "traceback":error})
            if "CUDA error" in error or "out of memory" in error.lower():
                return


def resume(folder, root, source, jobs):
    if (root/"plan.json").exists():
        return
    paths = sorted(folder.rglob("ECHO_RESUME.zip")) if folder.is_dir() else []
    # Kaggle may expand an attached archive into a directory.
    if not paths and folder.is_dir():
        manifests = []
        for path in folder.rglob("plan.json"):
            try:
                doc = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(doc,dict) and doc.get("protocol") == PROTOCOL:
                manifests.append((path.parent,doc))
        if manifests:
            matches = [d for d,doc in manifests if doc.get("source")==source and doc.get("jobs")==jobs]
            if len(matches)!=1:
                raise ValueError("Attach a single directory matching the Echo manifest")
            for cfg in jobs:
                job = matches[0]/key(cfg)
                for f in job.rglob("*"):
                    if f.is_file() and f.suffix in (".pt",".zip",".json",".md"):
                        target = root/key(cfg)/f.relative_to(job)
                        target.parent.mkdir(parents=True,exist_ok=True)
                        with f.open("rb") as i, target.open("xb") as o:
                            shutil.copyfileobj(i,o)
            return
    candidates = []
    for path in paths:
        with ZipFile(path) as z:
            doc = json.loads(z.read("plan.json"))
            if doc.get("source") == source and doc.get("jobs") == jobs:
                candidates.append(path)
    if len(candidates)>1:
        raise ValueError("Attach one matching ECHO_RESUME.zip only")
    if not candidates:
        if paths:
            raise ValueError("Resume input uses a different source or plan")
        return
    allowed = {key(c) for c in jobs}
    with ZipFile(candidates[0]) as z:
        for item in z.infolist():
            if item.filename == "plan.json":
                continue
            path = Path(item.filename)
            if (path.is_absolute() or ".." in path.parts or path.parts[0] not in allowed
                    or path.suffix not in (".pt",".zip",".json",".md")
                    or not (root/path).resolve().is_relative_to(root.resolve())):
                raise ValueError("unexpected resume member")
            dest = root/path
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(item) as inp, dest.open("xb") as out:
                shutil.copyfileobj(inp, out)


def contrasts(results):
    by_job = {key(r["tag"]["config"]):r["metrics"] for r in results}
    rows = []
    for width in (96,192):
        for curr in CONDITIONS:
            for rival in ("local","recurrent","lag1","recent","rates"):
                pairs = []
                for seed in SEEDS:
                    a, b = [by_job.get(key(config(arm, seed, "kaggle", curr, width)))
                            for arm in ("echo",rival)]
                    if a and b:
                        pairs.append({k:b[k]["brier"]-a[k]["brier"] for k in a if k!="ablation"})
                if len(pairs)==len(SEEDS):
                    diff = {k:[p[k] for p in pairs] for k in pairs[0]}
                    rows.append(dict(width=width, curriculum=curr, rival=rival,
                                     gain={k:dict(mean=mean(v),se=stdev(v)/len(v)**.5,paired=v)
                                           for k,v in diff.items()}))
    return rows


def reference_contrasts(results):
    # Identical test seeds recur across widths and arms. Count each stream once.
    refs = {}
    for r in results:
        seed = r["tag"]["config"]["seed"]
        refs[seed] = {k:v["estimated"]-v["adaptive"] for k,v in r["metrics"].items()
                      if k != "ablation"}
    if set(refs)!=set(SEEDS):
        return {}
    return {k:dict(paired=[refs[s][k] for s in SEEDS],
                   mean=mean(refs[s][k] for s in SEEDS),
                   se=stdev(refs[s][k] for s in SEEDS)/len(SEEDS)**.5)
            for k in refs[SEEDS[0]]}


def package(root, jobs, source):
    results, pending, errors = [], [], {}
    for cfg in jobs:
        name = key(cfg)
        path = root/name/"result.json"
        if path.exists():
            result = json.loads(path.read_text())
            if (result["tag"]["config"] != cfg or result["tag"]["source"] != source
                    or not result["cold_replay"] or not (path.parent/"handoff.zip").is_file()):
                raise ValueError("unverified receipt "+name)
            results.append(result)
        else:
            pending.append(name)
            error = root/(name+".error.json")
            if error.exists():
                errors[name] = json.loads(error.read_text())
    summary = root/"summary"
    summary.mkdir(exist_ok=True)
    status = dict(protocol=PROTOCOL, source=source, completed=len(results), planned=len(jobs),
                  pending=pending, errors=errors, scientifically_complete=False,
                  status="PARTIAL" if pending else "SCREEN_COMPLETE",
                  confirmation="pending independent holdout",
                  comparison=contrasts(results), adaptive_gain=reference_contrasts(results))
    if results:
        stage2 = GauntletBridge.run_v4_stage2_campaign(
            [r["stage1"] for r in results], out_dir=summary)
        atomic(summary/"stage2.json",stage2)
        status["gauntlet"]=stage2["counts"]
        if stage2["has_adapter_error"]:
            status["status"]="INTEGRATION_ERROR"
    atomic(summary/"FINAL_STATUS.json",status)
    atomic(root/"FINAL_STATUS.json",status)
    for typ in ("SUMMARY","RESUME"):
        target = root/f"ECHO_{typ}.zip"
        with ZipFile(target.with_suffix(".tmp"),"w",ZIP_DEFLATED,compresslevel=2) as z:
            z.write(root/"plan.json","plan.json")
            if typ=="SUMMARY":
                for p in summary.glob("*"):
                    if p.is_file():
                        z.write(p,p.name)
            for cfg in jobs:
                job = root/key(cfg)
                for file in job.rglob("*"):
                    if not file.is_file() or file.suffix not in (".pt",".zip",".json",".md"):
                        continue
                    if typ=="SUMMARY" and file.suffix not in (".json",".md"):
                        continue
                    if typ=="RESUME" and (file.name=="model.pt" or
                        (file.name=="resume.pt" and (job/"result.json").exists())):
                        continue
                    z.write(file,file.relative_to(root).as_posix())
        os.replace(target.with_suffix(".tmp"),target)
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--lane", type=int, choices=[0,1])
    parser.add_argument("--until", type=float)
    parser.add_argument("--minutes", type=int, default=345)
    args = parser.parse_args()
    root = args.out.resolve()
    jobs = plan()
    if args.lane is not None:
        return lane(root,assignments(jobs,args.lane),args.source,args.until,"cuda:0")
    if subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()!=args.source:
        raise ValueError("Wrong source")
    root.mkdir(parents=True,exist_ok=True)
    resume(Path("/kaggle/input"),root,args.source,jobs)
    manifest = dict(protocol=PROTOCOL,source=args.source,jobs=jobs)
    if (root/"plan.json").exists() and json.loads((root/"plan.json").read_text())!=manifest:
        raise ValueError("Use an empty output path for a new schedule")
    atomic(root/"plan.json",manifest)
    until = time.monotonic()+60*(args.minutes-20)
    processes = []
    ids = os.environ.get("CUDA_VISIBLE_DEVICES","0,1").split(",")
    if len(ids)<2:
        raise RuntimeError("Need two visible GPUs")
    for i in range(2):
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=ids[i].strip(),OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        processes.append(subprocess.Popen(
            [sys.executable,"-u","-m","experiments.echo.campaign","--lane",str(i),
             "--source",args.source,"--out",str(root),"--until",str(until)],env=env))
    codes = [p.wait() for p in processes]
    status = package(root,jobs,args.source)
    print(status["status"],status["completed"],"of",len(jobs),"lane codes",codes,flush=True)
    if any(codes) or status["errors"] or status["status"]=="INTEGRATION_ERROR":
        raise RuntimeError("See ECHO_SUMMARY.zip for failures and use ECHO_RESUME.zip for recovery")


if __name__=="__main__":
    main()
