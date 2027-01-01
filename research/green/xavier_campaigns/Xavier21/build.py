"""Pinned X20 sources plus three Neon modules. Offline runtime is self-contained."""
import base64,hashlib,json,lzma,runpy,subprocess
from pathlib import Path
here = Path(__file__).resolve().parent
old = here.parent/"Xavier20"
up = runpy.run_path(str(old/"build.py"))
book = up["books"]/"XAVIER21_MATCHED_20M_50M_OFFLINE.ipynb"
neon = "15441f4ea3025f6425f9f09ef4527771c81ff726"


def sources():
    files,meta = up["sources"]()
    for f in sorted(here.glob("*21.py")):
        files[f.name] = f.read_text(encoding="utf-8-sig")
    for module in ("calibrated_wide","neural_audit","temporal_world_model"):
        key = f"experiments/nova/{module}.py"
        files[key] = subprocess.check_output(["git","show",neon+":"+key],cwd=here).decode("utf8")
    for name in ("field","skills"):
        text = (old/(name+".py")).read_text(encoding="utf-8-sig")
        text = text.replace("from train20","from train21").replace("x20-","x21-")
        text = text.replace('key=f"x21-{size}-{seed}/{arm}"','key=f"x21-{size}-{seed}/x21/{arm}"')
        text = text.replace('root/name/"uniform.pt"','root/name/"x21"/"last.pt"')
        text = text.replace('root.parent/("XAVIER20_"+plan["mode"].upper()+"_', 'root/("')
        files[name+"21.py"] = text
    files["check20.py"] = (files["check20.py"].replace('"xavier20"','type(model).__name__.lower()')
                         .replace('"Xavier 20"','type(model).__name__'))
    for name,text in files.items():
        if name.endswith(".py"):
            compile(text,name,"exec")
    return files,meta


INTRO = """# Xavier 21   /   Does more training help?
**Offline GPU experiment • Dual T4 recommended • 20M and 50M**

Run all with Internet off. Each full run trains three paired seeds plus one paired Xavier 20 recipe control. Compare 34,500, 69,000 and 80,000 updates at 48 examples each. No wall-clock cutoff. Budget roughly 7–10 hours on two T4s based on Xavier 20 throughput. Speed may vary. A single GPU may need multiple sessions.

Save **XAVIER21_FULL_MODELS.zip**. It includes the evaluation archive. **X21_full/XAVIER21_RESULTS.zip** is the lightweight report. For an interruption keep the entire X21_full folder, including resume.pt. These are development results on simulated tasks.
"""
CONFIG = '''MODE = "full"   # "smoke" or "pilot" for short checks
RESUME = ""     # Trusted path to a previous X21_full folder, including plan.json
from pathlib import Path
import sys, os, json, hashlib, subprocess, base64, lzma, zipfile
BASE = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
ROOT = BASE / ("X21_" + MODE)
'''
RUN = '''env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1", PYTHONPATH=str(SRC))
subprocess.run([sys.executable,"-B","-u",str(SRC/"launch21.py"),str(ROOT),MODE,RESUME],cwd=SRC,env=env,check=True)
'''
REPORT = '''assert json.loads((ROOT/"STATUS.json").read_text())["completed"]
summary=json.loads((ROOT/"SUMMARY.json").read_text())
print("Matched learning curves at",json.loads((ROOT/"plan.json").read_text())["steps"][1::2], "and final")
for r in summary["means"]:
    print(r["size"],"M   routed", [f"{s:.2%}" for s in r["standard"]], "backbone", [f"{s:.2%}" for s in r["backbone"]])
    print("Fresh last / selected",f'{r["fresh"]:.2%}',f'{r["protected"]:.2%}')
print(summary["coverage_summary"],summary["warnings"])
for r in summary["comparisons"]:
    print(r["recipe"],r["seed"],"50M minus 20M",r["delta50minus20"],"stage 2",r["stage2"])
print("Results",ROOT/"XAVIER21_RESULTS.zip")
'''


def build():
    files,meta = sources()
    raw = json.dumps(files,sort_keys=True,separators=(",",":")).encode()
    blob = base64.b85encode(lzma.compress(raw,preset=7)).decode()
    payload = f"source_hash={hashlib.sha256(raw).hexdigest()!r}\npayload={blob!r}\n"+up["EXTRACT"].replace("x20_","x21_")
    export = up["EXPORT"].replace("XAVIER20_","XAVIER21_").replace('"STATUS.json"):','"STATUS.json","XAVIER21_RESULTS.zip"):')
    # Evaluator runs outside the signed training tree. Include its source with the results.
    fresh = (here/"fresh.py").read_text().split('if __name__==')[0]
    estimation = (here/"curate.py").read_text().split('def main(')[0]
    extra = fresh+estimation+"""
from launch21 import pack
torch.set_num_threads(1)
root = Path(sys.argv[2])
plan = read(root/"plan.json")
n = 512 if plan["mode"]!="smoke" else 16
for seed,key in sorted({(i,k) for s,i,k in plan["jobs"]}):
    data = compare(root,seed,key,n)
    paired = {name:estimates(data,name) for name in ("last","protected","backbone")}
    print("Independent cases",seed,key,n,"per domain",paired["last"]["delta"],paired["last"]["case_interval_95"])
    save(root/f"extra-{seed}-{key}.json",dict(n=n,metrics=paired,receipts=data))
pack(root)
"""
    compile(extra,"fresh","exec")
    supplement = ("# Extra paired evaluation, never used for selection. Rerunnable independently.\n"
        "extra="+repr(extra)+"\n"
        "(ROOT/'EXTRA_SOURCE.md').write_text('~~~python\\n'+extra+'\\n~~~\\n',encoding='utf8')\n"
        "subprocess.run([sys.executable,'-B','-u','-c',extra,str(SRC),str(ROOT)],cwd=SRC,env=env,check=True)\n")
    cells = []
    for name,body in (("intro",INTRO),("config",CONFIG),("unpack",payload),("train",RUN),("report",REPORT),("paired",supplement),("models",export)):
        cell = dict(cell_type="markdown",source=body.splitlines(True),id=name,metadata={})
        if name!="intro":
            compile(body,name,"exec")
            cell.update(cell_type="code",execution_count=None,outputs=[])
        cells.append(cell)
    out = json.dumps(dict(nbformat=4,nbformat_minor=5,metadata=meta,cells=cells),indent=1).encode()+b"\n"
    if len(out)>=900000:
        raise ValueError("Offline notebook size")
    book.write_bytes(out)
    print(book,len(files),len(out),hashlib.sha256(out).hexdigest())


if __name__=="__main__":
    build()
