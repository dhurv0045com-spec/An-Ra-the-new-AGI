"""Offline Xavier 18 study with a protected reference model and grouped comparisons."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from pathlib import Path
import json,subprocess,sys,time,zipfile,hashlib
import numpy as np
import torch
from fit18 import fit,setup
from xavier17 import load_model
from neural18 import restore_model
from worker import digest,write,fingerprint
from protocol18 import run_suite,TRANSFER,RATES,trial,assess
from stream18 import stream_test
from gates import save,Bridge,calibrate
from score import report

MODES={"smoke":([1801],8,8,16),"pilot":([1801],256,64,1536),
       "full":([1801,1811,1823],512,256,1536)}
ARMS=["shared","features"]

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def prepare(root,steps):
    folder=root/"reference"
    path=folder/"REFERENCE_1701.pt"
    if path.exists():return path
    subprocess.run([sys.executable,"-B","-u",str(Path(__file__).with_name("worker.py")),
        str(folder),"1701","isolated",str(steps),str(4 if steps==16 else 32),
        str(time.time()+3600*6)],check=True)
    base=folder/"x17-1701-isolated"
    data=torch.load(base/"xavier17.pt",map_location="cpu",weights_only=True)
    data["model"]={k:v for k,v in data["model"].items() if not k.startswith("text_transfer.")}
    data["cfg"].update(name="x17-1701-reference",regime="pre_text",steps=steps//2)
    write(path,data)
    if fingerprint(load_model(path))!=read(base/"boundary.json")["weights"]:
        raise RuntimeError("Reference recovery failed")
    return path

def compare(a,b):
    # Resample paired histories. Eight queries from one history stay together.
    d=(np.array(a,dtype=float)-np.array(b,dtype=float))/8
    rng=np.random.default_rng(88101)
    boot=np.array([rng.choice(d,size=(128,len(d)),replace=True).mean(1) for _ in range(32)])
    return dict(delta_pp=float(100*d.mean()),interval_pp=(100*np.quantile(boot,[.025,.975])).tolist(),
                histories=len(d))

def summarize(rows,arms):
    def vector(name,rate,policy):
        keys=[key for key in arms if key.startswith(name+"-")] if name in ARMS else [name]
        return np.mean([np.array([h for rec in rows if rec["panel"] in TRANSFER and rec["rate"]==rate
                for h in rec["results"][key+"/"+policy]["hits"]]) for key in keys],axis=0)
    summary={}
    for rate in RATES:
        for policy in ["fixed","random","active"]:
            vs={k:vector(k,rate,policy) for k in ["reference","context",*ARMS,*arms]}
            summary[f"{rate}/{policy}"]=dict(
                exact={k:float(np.mean(v)/8) for k,v in vs.items()},
                vs_reference=compare(vs["shared"],vs["reference"]),
                vs_context=compare(vs["shared"],vs["context"]),
                vs_features=compare(vs["shared"],vs["features"]))
    return summary

def stage2(rows,root,seeds,steps):
    pairs=[]
    for seed in seeds:
        for arm in ARMS:
            outcomes={}
            for row in rows:
                if row["panel"] not in TRANSFER or row["rate"]!=15:continue
                values=row["results"][f"{arm}-{seed}/fixed"]["word_mask"]
                for j,m in enumerate(values):
                    for q in range(8):outcomes[f"{row['panel']}/{j}/{q}"]=bool(m&(1<<q))
            pairs.append(dict(model_id=f"{arm}-{seed}",device="cuda:0",case_outcomes=outcomes,
                       training_metadata=dict(seed=seed,n_seeds=1,effective_batch_size=32,
                                         attempted_updates=steps,successful_updates=steps)))
    d=root/"stage2"
    d.mkdir(exist_ok=True)
    stage=Bridge.run_v4_stage2_campaign(pairs,out_dir=d)
    save(d/"score.json",stage)
    print("Stage 2",stage["counts"],flush=True)
    if stage["has_adapter_error"]:raise RuntimeError("Stage 2 adapter failure")
    return stage["counts"]

def archive(root):
    tmp=root/"archive.tmp"
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(root.rglob("*")):
            if f.is_file() and (f.suffix in (".md",".json",".jsonl",".log") or f.name=="adapter.pt"):
                z.write(f,f.relative_to(root).as_posix())
    tmp.replace(root/"XAVIER18_RESULTS.zip")

def campaign(mode,root,ref=None):
    setup(1801)
    seeds,steps,n,warm=MODES[mode]
    root.mkdir(exist_ok=True,parents=True)
    if not torch.cuda.is_available():raise RuntimeError("Enable one CUDA GPU")
    calibrate(root/"calibration")
    if ref is None:ref=prepare(root,warm)
    before=load_model(ref)
    source=fingerprint(before)
    plan=dict(mode=mode,steps=steps,seeds=seeds,reference=source,source=digest(),
              eval_histories_per_panel=n,arms=ARMS,torch=str(torch.__version__),device=torch.cuda.get_device_name())
    if (root/"plan.json").exists() and read(root/"plan.json")!=plan:
        raise ValueError("Use a separate output directory for this configuration")
    save(root/"plan.json",plan)
    learners={}
    for seed in seeds:
        for arm in ARMS:
            folder=root/f"{seed}-{arm}"
            learners[f"{arm}-{seed}"]=fit(ref,folder,seed,arm,steps)
    # Retest the original tasks against the actual protected base in each trained model.
    size=4 if mode=="smoke" else 32
    previous=report(before,size)
    save(root/"original.json",previous)
    for key,net in learners.items():
        if fingerprint(net.base)!=source:raise RuntimeError(key+" damaged an established weight")
    net=learners["shared-1801"]
    if report(net.base,size)!=previous:raise RuntimeError("Established predictions changed")
    save(root/"retention.json",dict(unchanged_weights=list(learners),exact_replay="shared-1801",
                                   logic=previous["groups"]["logic"],text=previous["groups"]["text"]))
    # One portable model includes the frozen base, configuration and trainable adapter.
    state=torch.load(root/"1801-shared"/"adapter.pt",map_location="cpu",weights_only=True)
    checkpoint=root/"XAVIER18.pt"
    write(checkpoint,dict(reference=torch.load(ref,map_location="cpu",weights_only=True),adapter=state))
    cold=load_xavier(checkpoint)
    if fingerprint(cold)!=fingerprint(net):raise RuntimeError("Portable model mismatch")
    del cold
    test_seed=721007000 if mode=="full" else 631004000
    methods=dict(learners)
    methods["disabled"]=lambda ev:net(ev,disable_backbone=True)
    rows=run_suite({"reference":before},methods,"cuda",test_seed,n)
    save(root/"trials.json",rows)
    main=summarize(rows,list(learners))
    save(root/"transfer.json",main)
    stream={}
    for seed in seeds:
        rec=stream_test(learners[f"shared-{seed}"],test_seed+500,8 if mode=="smoke" else 96)
        save(root/f"stream-{seed}.json",rec)
        stream[str(seed)]={k:v["correct"]/v["n"] for k,v in rec["results"].items()}
    stress={}
    for kind in ("stuck","burst","paired"):
        trials=[]
        for i,panel in enumerate(TRANSFER):
            t=trial(test_seed+800+i,n,panel,15,"cuda",kind)
            trials.append(assess(t,{"reference":before},learners,active=False,ablate=False))
        save(root/f"stress-{kind}.json",trials)
        stress[kind]={k:sum(r["results"][k]["correct"] for r in trials)/(len(trials)*8*n)
                      for k in trials[0]["results"]}
    verdict=stage2(rows,root,seeds,steps)
    save(root/"SUMMARY.json",dict(plan=plan,transfer=main,changing_stream=stream,stress=stress,
        stage2=verdict,scientifically_complete=False,sealed=False))
    print("Primary",main["15/fixed"],flush=True)
    print("Stream",stream,flush=True)

def load_xavier(path,device="cuda"):
    from xavier17 import Xavier17
    data=torch.load(path,map_location="cpu",weights_only=True)
    base=Xavier17()
    base.load_state_dict(data["reference"]["model"])
    if fingerprint(base)!=data["adapter"]["cfg"]["base"]:raise ValueError("Incorrect base")
    return restore_model(base,data["adapter"]["state"],device)

if __name__=="__main__":
    mode=sys.argv[1]
    root=Path(sys.argv[2]).resolve()
    root.mkdir(exist_ok=True,parents=True)
    try:campaign(mode,root,Path(sys.argv[3]).resolve() if len(sys.argv)>3 else None)
    finally:archive(root)
