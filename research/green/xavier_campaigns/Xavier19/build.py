from pathlib import Path
import nbformat as nb,json,hashlib,lzma,base64,zipfile
r=Path(__file__).parent.resolve()
src=r/"runtime"
files={p.relative_to(src).as_posix():p.read_text(encoding="utf-8-sig") for p in sorted(src.rglob("*"))
       if p.is_file() and (p.suffix==".py" or p.name=="LICENSE")}
data=lzma.compress(json.dumps(files,ensure_ascii=False,separators=(",",":")).encode(),preset=9)
packed=base64.b85encode(data).decode()
b=nb.v4.new_notebook(metadata=dict(kernelspec=dict(display_name="Python 3",name="python3",language="python"),
    language_info=dict(name="python"),kaggle=dict(isInternetEnabled=False,isGpuEnabled=True,language="python",sourceType="notebook")))
def md(s):b.cells.append(nb.v4.new_markdown_cell(s.strip()))
def code(s,hidden=False):
    c=nb.v4.new_code_cell(s.strip())
    if hidden:c.metadata.update(dict(jupyter=dict(source_hidden=True),collapsed=True))
    b.cells.append(c)

md("""
# Xavier 19   /   Learning beyond known rules

**Full offline study · 20.16M and 50.10M · 3 seeds · 3 adaptation strategies · 18 final models**

Choose **GPU T4 x2** on Kaggle and **Run All**. One GPU also works. No Internet, repository clone, credentials, pretrained weights or datasets are required. Keep the default full setting for the long experiment. All training examples are generated on the machine.

| Mode | Total scheduled training time | Evaluated models | Intended use |
|---|---|---|---|
| full | 5 h 24 min minimum by default | 18 | Main experiment |
| pilot | 6 min minimum | 6 | Check learning and memory |
| smoke | Small step budget | 6 | Verify every path |

Training time is measured inside synchronized update loops. Setup, saving and evaluation add wall time. One GPU shares the same overall time target across six jobs. Two GPUs run two jobs concurrently, giving each more training. This is a time-matched size comparison. Use the recorded update counts for interpretation. An interrupted run can be resumed. No scheduler can guarantee a platform session will last long enough.
""")
code("""
from pathlib import Path
import json, os, sys, tempfile, subprocess
MODE = "full"
TRAIN_HOURS = 5.4
RESUME = None
work = Path("/kaggle/working") if os.name!="nt" and Path("/kaggle/working").is_dir() else Path.cwd()
output = work / ("XAVIER19_"+MODE)
assert MODE in ("smoke","pilot","full") and 5<=TRAIN_HOURS<=8
""")
md("""
## 1   Study design

The new neural predictor sees public demonstrations and a query. A learned relation module compares input and output positions. It never receives a permutation list or the true rule. Xavier 18's exhaustive inference is evaluated separately as a solver baseline.

* **Foundation.** Learn noisy bit reordering, composition of logic operations, overwritten bindings, graph transitions and four-symbol string transformations.
* **Adaptation.** Learn causal interventions, anonymous tool effects, a small command language, shifted bit worlds and changes in source reliability.
* **Retention.** Branch from the same weights and optimizer state. Focus trains only on new domains. Uniform spends one in four updates on freshly generated earlier tasks. Adaptive also spends one in four updates on older domains, prioritizing weaker domains and revisiting high-loss examples from a bounded bank of up to 1,280 items. The optimizer updates the full network.
* **Stress tests.** Wider 16-bit worlds, held-out operations, mistaken teachers, conflicting sources, changes of rule, direct versus repeated prediction up to 12 hops, missing causal evidence, paired interventions, three-step tool goals, confidence and abstention.

This study builds on BALAH Janus, Xavier 17–18, Elendril's retention and overwrite studies, and Hitchhiker's feedback comparisons. It tests structured synthetic tasks. The command vocabulary and tool simulator are deliberately bounded. No desktop or external actions are performed.

The folded cell contains the complete offline source. Its checksum is verified before launch.
""")
code("import hashlib, lzma, base64\nencoded=(\n"+"\n".join(repr(packed[i:i+2400]) for i in range(0,len(packed),2400))+
   "\n)\nraw=base64.b85decode(encoded)\nif hashlib.sha256(raw).hexdigest()!='"+hashlib.sha256(data).hexdigest()+"':raise ValueError('Source damaged')\n"+"""
source=Path(tempfile.mkdtemp(prefix="x19-")).resolve()
files=json.loads(lzma.decompress(raw))
for k,v in files.items():
    f=(source/k).resolve()
    if source not in f.parents or (f.suffix!=".py" and f.name!="LICENSE"):raise ValueError(k)
    f.parent.mkdir(exist_ok=True,parents=True)
    f.write_bytes(v.encode())
print("Verified",len(files),"offline source files")
del files,encoded,raw
""",True)
md("""
## 2   Train and evaluate

The runner calibrates Gauntlet and IVIL, runs live Palantiri checks, saves progress, reloads final models, compares equal update counts within each fork and writes the evidence archive. The stage checks use the numeric adapter and a binding fixture. They are distinct from capability scores.

The runner writes a rolling optimizer checkpoint about every 15 training minutes and at phase boundaries. Run All again in the same workspace to resume. Across sessions attach your trusted saved output as a private Kaggle input and set RESUME to the folder containing plan.json and job subfolders. Match mode, hours, code and GPU count. The compact results ZIP excludes model weights and optimizer files.
""")
code("""
cmd=[sys.executable,"-B","-u",str(source/"launch19.py"),str(output),MODE,str(TRAIN_HOURS)]
if RESUME is not None:cmd.append(str(Path(RESUME).resolve()))
subprocess.run(cmd,cwd=source,check=True)
""")
md("""
## 3   What changed?

The first table compares three unfamiliar histories with 15% corruption. Active choices use model uncertainty, so different models may purchase different examples. Use fixed questions for the primary comparison. Lost counts previously correct foundation cases that became incorrect. Old and new are unweighted domain averages. Check individual tasks because their chance rates differ.
""")
code("""
summary=json.loads((output/"SUMMARY.json").read_text(encoding="utf8"))
print("Total GPU training hours across workers",round(summary["training_seconds"]/3600,3))
print("Xavier 18 solver, fixed questions",summary["solver"])
print("Size   Strategy     Fixed15 Random15 Active15   Old before -> after    Lost    New")
for r in summary["means"]:
    print(f"{r['size']:2d}M    {r['arm']:10s}   {r['fixed15']:6.2%}   {r['random15']:6.2%}   {r['active15']:6.2%}     "
          f"{r['old_before']:6.2%} -> {r['old_after']:6.2%}   {r['lost']:6.1f}  {r['new_after']:6.2%}")
print("Compact evidence",output/"XAVIER19_RESULTS.zip")
print("All scores",output/"scores.csv")
""")
code("""
print("Size Strategy     12 hop direct / loop   Tool goal   Intervention / hidden   New strings   Source reversal")
for r in summary["means"]:
    print(f"{r['size']}M  {r['arm']:10s}   {r['task_direct_12']:6.2%} / {r['task_loop_12']:6.2%}        "
          f"{r['task_tools_reach']:6.2%}        {r['task_causal_intervene']:6.2%} / {r['task_causal_stress']:6.2%}       "
          f"{r['task_strings_stress']:6.2%}        {r['task_trust_stress']:6.2%}")
""")
md("""
## 4   Try a saved model

The small language uses integers modulo 16. Add and subtract move by one, double multiplies by two, and reflect maps a value to 15 minus itself. The following cell uses the adaptive 20M checkpoint, selected in advance. An incorrect preview is an experimental result. The smoke run barely trains.
""")
code("""
sys.path.insert(0,str(source))
import torch
from train19 import load_checkpoint
from tasks19 import instruction
model=load_checkpoint(output/"x19-20-1901"/"adaptive.pt")
commands=["start 7 add","start 2 double then add","start 4 reflect then subtract then double"]
with torch.inference_mode():
    for command in commands:
        result=model(instruction(command,"cuda"))[0]
        print(command,"->",int(result[:16].argmax()),"estimated confidence",round(float(result[16].sigmoid()),3))
""")
for i,c in enumerate(b.cells):
    c.id=f"x19-{i:02}"
    if c.cell_type=="code":compile(c.source,c.id,"exec")
nb.validate(b)
out=r.parent/"XAVIER19_FULL_20M_50M_OFFLINE.ipynb"
out.write_bytes(json.dumps(b,ensure_ascii=False,separators=(",",":")).encode())
nb.validate(nb.read(out,as_version=4))
print(out,out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
assert out.stat().st_size<900000
with zipfile.ZipFile(r/"XAVIER19_SOURCE.zip","w",zipfile.ZIP_DEFLATED) as z:
    for k,v in files.items():z.writestr("runtime/"+k,v)
    for k in ("README.md","build.py","verify.py","tests19.py","VALIDATION.md","restart_check.py","audit_output.py"):
        if (r/k).exists():z.write(r/k,k)
