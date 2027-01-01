"""Two balanced lanes. On a slower GPU resume the same work, never truncate a model."""
import os,sys,shutil,zipfile,subprocess,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
from check20 import calibrate,digest,save,read
from model21 import milestones,BATCH
from report22 import summarize


def design(mode):
    jobs = [[20,2003,"x22"],[50,2003,"x22"]]
    if mode=="full":
        jobs += [[50,2011,"x22"],[20,2011,"x22"],[20,2017,"x22"],[50,2017,"x22"],
                 [50,2003,"x21"],[20,2003,"x21"]]
    return dict(mode=mode,n=dict(smoke=8,pilot=32,full=128)[mode],jobs=jobs,
            tasks=[[s,i] for s,i,k in jobs if k=="x22"],arms=["last"],
            source=digest(),batch=BATCH,steps=milestones(mode))


def pack(root):
    tmp = root/"partial.zip"
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(root.rglob("*")):
            if p.suffix in (".json",".jsonl",".md",".csv") and p.is_file():
                z.write(p,p.relative_to(root).as_posix())
    tmp.replace(root/"XAVIER22_RESULTS.zip")


def inventory(root,plan):
    files = {}
    expected = {f"x22-{s}-{i}/{r}/{k}.pt" for s,i,r in plan["jobs"] for k in ("protected","last")}
    expected.update(("janus.pt","linear.pt","temporal.pt","messages.pt"))
    for key in sorted(expected):
        path = root/key
        h = hashlib.sha256()
        with path.open("rb") as f:
            for b in iter(lambda:f.read(2**20),b""):
                h.update(b)
        files[key] = dict(size=path.stat().st_size,sha256=h.hexdigest())
    save(root/"WEIGHTS.json",files)


def run(root,mode,resume):
    torch.set_num_threads(1)
    count = min(2,torch.cuda.device_count())
    if not count:
        raise RuntimeError("Select GPU T4 x2")
    plan = design(mode)
    ids = os.getenv("CUDA_VISIBLE_DEVICES","").split(",")
    if not ids[0]:
        ids = list(map(str,range(count)))
    root.mkdir(exist_ok=True,parents=True)
    if resume and Path(resume).resolve()!=root:
        src = Path(resume).resolve()
        if read(src/"plan.json")!=plan:
            raise ValueError("Wrong source or mode for resume")
        if not (root/"plan.json").exists():
            for p in src.rglob("*"):
                if p.is_file() and not p.is_symlink() and p.suffix in (".pt",".json",".md",".jsonl",".csv") and p.name!="plan.json":
                    dst = root/p.relative_to(src)
                    dst.parent.mkdir(exist_ok=True,parents=True)
                    shutil.copyfile(p,dst)
    if (root/"plan.json").exists() and read(root/"plan.json")!=plan:
        raise ValueError("Mismatched campaign configuration")
    save(root/"plan.json",plan)
    save(root/"STATUS.json",dict(completed=False,scientifically_complete=False))
    print("Visible GPUs",count,plan,flush=True)
    try:
        calibrate(root/"calibration")
        def lane(i):
            for size,seed,key in plan["jobs"][i::count]:
                subprocess.run([sys.executable,"-B","-u",str(Path(__file__).with_name("train22.py")),
                    str(root),str(size),str(seed),key,str(plan["n"]),mode],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=ids[i]),check=True)
        with ThreadPoolExecutor(max_workers=count) as pool:
            list(pool.map(lane,range(count)))
        summarize(plan,root)
        pack(root)
        for lab in ("temporal21","student22","field21","skills21","neon21"):
            print(lab,flush=True)
            __import__(lab).run(root,mode) if lab in ("neon21","temporal21","student22") else __import__(lab).run(root)
            pack(root)
        from fresh22 import evaluate
        evaluate(root,plan)
        inventory(root,plan)
        save(root/"STATUS.json",dict(completed=True,scientifically_complete=False,mode=mode))
    finally:
        pack(root)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3])
