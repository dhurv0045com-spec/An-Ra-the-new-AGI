"""An offline, paired, checkpointed campaign for Kaggle or a single local GPU."""
import os,sys,subprocess,json,zipfile,time,shutil,statistics
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch
import gates
from worker import digest

MODES={"smoke":([1701],16,4),"pilot":([1701],1536,32),
       "full":([1701,1709,1721],16384,32)}
ARMS=("rehearsal","focus","isolated")

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def summarize(root,seeds):
    pairs=[];table=[];contrasts=[]
    for seed in seeds:
        arms=[]
        for arm in ARMS:
            p=root/f"x17-{seed}-{arm}"
            row=read(p/"final.json")
            mid=read(p/"boundary.json")
            cfg=row["cfg"]
            if row["boundary"]!=mid["weights"] or not row["cold_reload"] or not read(p/"replay.json")["exact"]:
                raise ValueError("Checkpoint verification failed")
            arms.append(row)
            pairs.append(dict(model_id=cfg["name"],device="cuda:0",
                case_outcomes={r["case"]:r["hit"]["neural"] for r in row["rows"]},
                training_metadata=dict(seed=seed,n_seeds=1,effective_batch_size=64,
                    attempted_updates=cfg["steps"],successful_updates=cfg["steps"])))
            g=row["groups"]
            data=dict(seed=seed,arm=arm,logic=g["logic"],text=g["text"],
                native=row["native_exact"],native_before=mid["native_exact"],
                logic_delta=row["delta"]["logic"],text_delta=row["delta"]["text"],
                lost_logic=sum(k.startswith("logic/") for k in row["lost"]),
                seconds=row["seconds"])
            print(cfg["name"],"logic",g["logic"]["neural"],"/",g["logic"]["n"],
                  "text",g["text"]["neural"],"/",g["text"]["n"],"native at 15%",round(row["native_exact"]["15"],4))
            table.append(data)
        a,b,c=arms
        if c["boundary"]!=b["boundary"]:raise RuntimeError("Isolated branch diverged early")
        if a["boundary"]!=b["boundary"]:raise RuntimeError("The paired arms diverged before intervention")
        if [(r["case"],r["target"],r["questions"]) for r in a["rows"]]!=[(r["case"],r["target"],r["questions"]) for r in b["rows"]]:
            raise RuntimeError("Test evidence differs between arms")
        contrasts.append(dict(seed=seed,native15=a["native_exact"]["15"]-b["native_exact"]["15"],
            logic=a["groups"]["logic"]["neural"]-b["groups"]["logic"]["neural"],
            text=a["groups"]["text"]["neural"]-b["groups"]["text"]["neural"],
            isolated_vs_focus_text=c["groups"]["text"]["neural"]-b["groups"]["text"]["neural"]))
    dest=root/"stage2";dest.mkdir(exist_ok=True)
    stage=gates.Bridge.run_v4_stage2_campaign(pairs,out_dir=dest)
    gates.save(dest/"stage2.json",stage)
    print("Stage 2",stage["counts"])
    flags=[(v["test_id"],v["status"]) for v in stage["verdicts"] if v["status"]!="PASS"]
    gates.save(root/"SUMMARY.json",dict(scientifically_complete=False,sealed=False,
        stage2=stage["counts"],other_verdicts=flags,runs=table,paired_rehearsal_minus_focus=contrasts,
        mean_paired={k:statistics.mean(r[k] for r in contrasts) for k in ["native15","logic","text","isolated_vs_focus_text"]}))
    if stage["has_adapter_error"]:raise RuntimeError("Stage 2 adapter failure")

def archive(root):
    target=root/"XAVIER17_RESULTS.zip"
    with zipfile.ZipFile(target.with_suffix(".partial"),"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix in (".json",".jsonl",".md",".csv",".log"):
                z.write(p,p.relative_to(root).as_posix())
    target.with_suffix(".partial").replace(target)

def launch(mode,root,hours,resume=None):
    torch.set_num_threads(1)
    seeds,steps,per=MODES[mode]
    root.mkdir(exist_ok=True,parents=True)
    limit=time.time()+hours*3600
    plan=dict(mode=mode,source=digest(),seeds=seeds,steps=steps,per=per,arms=list(ARMS))
    path=root/"PLAN.json"
    if path.exists() and read(path)!=plan:raise ValueError("Choose a fresh output folder for this study")
    gates.save(path,plan)
    n=min(torch.cuda.device_count(),2)
    if not n:raise RuntimeError("Enable a GPU. Kaggle T4 x2 is recommended.")
    ids=os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if not ids[0]:ids=list(map(str,range(n)))
    print("GPUs",n,"arms",len(seeds)*len(ARMS),"updates per arm",steps,flush=True)
    try:
        gates.calibrate(root/"calibration")
        def queue(slot):
            for i,(seed,arm) in enumerate([(s,a) for s in seeds for a in ARMS]):
                if i%n!=slot:continue
                name=f"x17-{seed}-{arm}"
                p=root/name
                if time.time()>=limit:raise TimeoutError("Time limit reached")
                if resume and not (p/"resume.pt").exists():
                    src=Path(resume)
                    if read(src/"PLAN.json")!=plan:raise ValueError("Resume plan does not match")
                    p.mkdir(exist_ok=True)
                    for key in ["boundary.json","resume.pt","replay.json","curve.jsonl"]:
                        if (src/name/key).is_file():shutil.copyfile(src/name/key,p/key)
                cmd=[sys.executable,"-B","-u","worker.py",str(root),str(seed),arm,str(steps),str(per),str(limit)]
                subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=ids[slot]),check=True,
                    cwd=Path(__file__).resolve().parent)
        with ThreadPoolExecutor(max_workers=n) as ex:
            list(ex.map(queue,range(n)))
        summarize(root,seeds)
    finally:archive(root)

if __name__=="__main__":
    launch(sys.argv[1],Path(sys.argv[2]).resolve(),float(sys.argv[3]),sys.argv[4] if len(sys.argv)>4 else None)
