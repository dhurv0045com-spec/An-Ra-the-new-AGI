import os,sys,subprocess,time,zipfile,shutil,csv,json,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
import torch
from check20 import calibrate,digest,read,save,Bridge
from eval19 import native_suite
from train20 import ARMS
from tasks19 import OLD,NEW

def design(mode,gpus,hours):
    if mode not in ("smoke","pilot","full"):raise ValueError(mode)
    seeds=[2003,2011,2017] if mode=="full" else [2003]
    tasks=[(s,i) for i in seeds for s in (20,50)]
    n=dict(full=128,pilot=32,smoke=8)[mode]
    budget=dict(full=hours*3600,pilot=220,smoke=1)[mode]
    if mode=="full" and not 5<=hours<=9:raise ValueError("Full training must be 5 to 9 hours")
    waves=len(tasks)//gpus
    return dict(mode=mode,source=digest(),seeds=seeds,gpus=gpus,waves=waves,seconds=budget/waves,
        n=n,tasks=[list(t) for t in tasks],arms=list(ARMS),hours=hours)
def pack(root):
    partial=root/"X20.partial"
    with zipfile.ZipFile(partial,"w",zipfile.ZIP_DEFLATED) as archive:
        for f in sorted(root.rglob("*")):
            if f.is_file() and f.suffix in (".md",".csv",".json",".jsonl"):
                archive.write(f,f.relative_to(root).as_posix())
    partial.replace(root/"XAVIER20_RESULTS.zip")

def transfer(data,rate,policy):
    return mean(data[f"{key}/{rate}/{policy}"]["correct"]/data[f"{key}/{rate}/{policy}"]["n"]
                for key in ("rare","third","alternating"))

def summarize(plan,root):
    rows=[]
    for size,seed in plan["tasks"]:
        tag=f"x20-{size}-{seed}"
        p=root/tag
        done=read(p/"complete.json")
        before=read(p/"boundary.json")
        if done["seconds"]<plan["seconds"] or done["boundary"]!=before["weights"]:raise ValueError(tag)
        reports=[]
        for arm in ARMS:
            data=read(p/(arm+".json"))
            if not data["reload"]:raise ValueError("Reload missing")
            current=data["skills"]
            def avg(obj,ks):return mean(obj[k]["exact"] for k in ks)
            row=dict(size=size,seed=seed,arm=arm,parameters=done["parameters"],common=done["warm"],
                     extra=done["tail"],old_before=avg(before["skills"],OLD),old_after=avg(current,OLD),
                     new_before=avg(before["skills"],NEW),new_after=avg(current,NEW),
                     lost=sum(data["lost"][k] for k in OLD),peak_MB=round(done["peak"]/1e6))
            for rate in (0,15,30):
                for policy in ["fixed","random","active"]:
                    row[f"{policy}{rate}"]=transfer(data["native"],rate,policy)
            for k,v in current.items():row["task_"+k]=v["correct"]/v["n"]
            row["balanced"]=(row["old_after"]+row["new_after"])/2
            row["worst_old"]=min(current[k]["exact"] for k in OLD)
            for k,v in data["challenge"].items():
                if isinstance(v,dict) and "exact" in v:row["test_"+k]=v["exact"]
            row["random_distinct"]=mean(data["challenge"]["random_distinct"])
            for key,record in data["combined"].items():
                panel,noise,policy=key.split("/")
                if sum(record["direct"]["hits"])!=data["native"][key]["correct"]:
                    raise ValueError("Transfer results disagree")
                for method in ["hybrid","solver"]:
                    col=f"{method}_{policy}_{noise}"
                    row[col]=row.get(col,0)+record[method]["exact"]/3
            rows.append(row)
            outcomes={f"{k}/{i}":bool(h) for k in OLD+NEW for i,h in enumerate(current[k]["hits"])}
            updates=done["warm"]+done["tail"]
            reports.append(dict(model_id=tag+"-"+arm,device="cuda:0",case_outcomes=outcomes,
                training_metadata=dict(effective_batch_size=48,attempted_updates=updates,
                successful_updates=updates,n_seeds=1,seed=seed)))
        dest=p/"stage2"
        dest.mkdir(exist_ok=True)
        res=Bridge.run_v4_stage2_campaign(reports,out_dir=dest)
        save(dest/"score.json",res)
        print(tag,"stage 2",res["counts"],flush=True)
        if res["has_adapter_error"]:raise RuntimeError("Campaign check failed")
    with (root/"scores.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    agg=[]
    for size in (20,50):
        for arm in ARMS:
            block=[r for r in rows if r["size"]==size and r["arm"]==arm]
            agg.append(dict(size=size,arm=arm,**{k:mean(r[k] for r in block)
                                 for k in rows[0] if k not in ("size","seed","arm")}))
    save(root/"SUMMARY.json",dict(plan=plan,rows=rows,means=agg,sealed=False,
          solver={str(r):transfer(read(root/"solver.json"),r,"fixed") for r in (0,15,30)},
          training_seconds=sum(read(root/f"x20-{s}-{i}"/"complete.json")["seconds"] for s,i in plan["tasks"])))

def run(root,mode,hours,resume):
    torch.set_num_threads(1)
    ndev=min(torch.cuda.device_count(),2)
    if not ndev:raise RuntimeError("Select a CUDA accelerator, preferably T4 x2.")
    plan=design(mode,ndev,hours)
    ids=os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if not ids[0]:ids=list(map(str,range(ndev)))
    root.mkdir(exist_ok=True,parents=True)
    if resume:
        src=Path(resume).resolve()
        if read(src/"plan.json")!=plan:raise ValueError("Match source, device count, hours and mode to resume")
        if src!=root and not (root/"plan.json").exists():
            for f in src.rglob("*"):
                if f.is_file() and not f.is_symlink() and f.suffix in (".pt",".csv",".json",".jsonl",".md"):
                    dst=root/f.relative_to(src)
                    dst.parent.mkdir(exist_ok=True,parents=True)
                    shutil.copyfile(f,dst)
    if (root/"plan.json").exists() and read(root/"plan.json")!=plan:
        raise ValueError("Use another output folder for this study")
    save(root/"plan.json",plan)
    save(root/"STATUS.json",dict(completed=False,mode=mode))
    print("Devices",ndev,"waves",plan["waves"],"per job",plan["seconds"],"seconds",flush=True)
    started=time.monotonic()
    try:
        calibrate(root/"calibration")
        pack_lock=threading.Lock()
        def lane(i):
            for size,seed in plan["tasks"][i::ndev]:
                pack_lock.acquire()
                try:pack(root)
                finally:pack_lock.release()
                cmd=[sys.executable,"-B","-u",str(Path(__file__).with_name("train20.py")),
                    str(root),str(size),str(seed),str(plan["seconds"]),str(plan["n"]),mode]
                subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=ids[i]),check=True)
        with ThreadPoolExecutor(max_workers=ndev) as pool:list(pool.map(lane,range(ndev)))
        save(root/"solver.json",native_suite(None,plan["n"],True))
        summarize(plan,root)
        from discovery20 import run_discovery
        run_discovery(root,mode)
        import hashlib
        files={}
        for path in sorted(root.rglob("*.pt")):
            h=hashlib.sha256()
            with path.open("rb") as f:
                for block in iter(lambda:f.read(2**20),b""):
                    h.update(block)
            files[path.relative_to(root).as_posix()]=dict(sha256=h.hexdigest(),size=path.stat().st_size)
        if len(files)!=len(plan["tasks"])*(1+len(ARMS))+1:raise RuntimeError("Check weights inventory")
        save(root/"WEIGHTS.json",files)
        save(root/"STATUS.json",dict(completed=True,mode=mode,training_only_hours=hours if mode=="full" else None))
        print("Completed in this session",round(time.monotonic()-started,1),"s",flush=True)
    finally:pack(root)

if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],float(sys.argv[3]),sys.argv[4] if len(sys.argv)>4 else None)
