"""Rebuild the standalone offline notebook from the readable sources."""
from pathlib import Path
import hashlib,lzma,base64,json,zipfile
import nbformat as nb
root=Path(__file__).resolve().parent
src=root/"runtime"
files={p.relative_to(src).as_posix():p.read_text(encoding="utf-8-sig") for p in sorted(src.rglob("*"))
       if p.is_file() and (p.suffix==".py" or p.name=="LICENSE")}
blob=lzma.compress(json.dumps(files,ensure_ascii=False,separators=(",",":")).encode(),preset=9)
data=base64.b85encode(blob).decode()
sha=hashlib.sha256(blob).hexdigest()
book=nb.v4.new_notebook(metadata=dict(kernelspec=dict(display_name="Python 3",language="python",name="python3"),
    language_info=dict(name="python"),kaggle=dict(accelerator="nvidiaTeslaT4",isInternetEnabled=False,
    language="python",sourceType="notebook",isGpuEnabled=True)))
cells=book.cells
def md(s):cells.append(nb.v4.new_markdown_cell(s.strip()))
def code(s,hide=False):
    cell=nb.v4.new_code_cell(s.strip())
    if hide:cell.metadata.update(dict(jupyter=dict(source_hidden=True),collapsed=True))
    cells.append(cell)
md("""
# Xavier 18 &nbsp; / &nbsp; When old evidence stops working

**Offline Kaggle experiment** · 20,253,953 parameters · 92,038 trainable in the shared component · CUDA

Select a GPU, keep internet off and **Run All**. This notebook uses one GPU to keep the arms comparable. No data upload is required. Set REFERENCE to your trusted Xavier 17 REFERENCE_1701.pt if you already have it. Otherwise the notebook trains the reference from scratch and recovers the common checkpoint before text adaptation.

| Mode | Learning seeds | Updates per arm | Test histories per panel |
|---|---|---:|---:|
| smoke | 1 | 8 | 8 |
| pilot | 1 | 256 | 64 |
| full | 3 | 512 | 256 |

Full trains six adapters on the same frozen reference. Repeat Run All in the same directory to resume compatible local checkpoints. For another Kaggle session preserve the output folder with its checkpoints. A saved results ZIP contains measurements and learned components. The portable XAVIER18.pt file separately includes the base.
""")
code("""
import json, sys, tempfile, subprocess, os
from pathlib import Path
MODE = "full"
REFERENCE = None
work = Path("/kaggle/working") if os.name!="nt" and Path("/kaggle/working").is_dir() else Path.cwd()
output = work / ("XAVIER18_"+MODE)
assert MODE in ("full","pilot","smoke")
""")
md("""
## 1 &nbsp; Reproduce the study

BALAH's Janus task uses eight-bit transformations. The new solver considers all 40,320 bit permutations, possible groupings of four old demonstrations, and six noise levels. The learned prior estimates which old context still applies by predicting observed replies. The neural update gets no clean test answers. The original backbone was trained with supervision.

The shared arm uses representations from the frozen Xavier backbone. A smaller arm only uses summary statistics. Compare both to the same inference without learning. A second ablation disables the backbone in the shared arm after training. The transformer itself stays frozen during adaptation.

The next cell verifies and unpacks the included source and MIT license.
""")
code('import base64, hashlib, lzma\npayload = (\n'+'\n'.join(repr(data[k:k+3200]) for k in range(0,len(data),3200))+
    '\n)\npacked = base64.b85decode(payload)\nif hashlib.sha256(packed).hexdigest() != "'+sha+'": raise ValueError("Embedded source damaged")\n'+"""
source = Path(tempfile.mkdtemp(prefix="xavier18-")).resolve()
files = json.loads(lzma.decompress(packed))
for name, body in files.items():
    path = (source / name).resolve()
    if source not in path.parents or (path.suffix != ".py" and name != "LICENSE"):
        raise ValueError(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body.encode("utf8"))
print("Verified and extracted", len(files), "files to", source)
del files, packed, payload
""",True)
md("""
## 2 &nbsp; Train, reload and evaluate

The runner checks Gauntlet calibration, causal behavior, gradients and live checkpoints. It also checks that protected weights and earlier task outputs are unchanged. The numerical interface is tested separately from the task benchmark. There is no sealed certification.
""")
code("""
command=[sys.executable,"-u","-B",str(source/"campaign18.py"),MODE,str(output)]
if REFERENCE is not None:command.append(str(Path(REFERENCE).resolve()))
subprocess.run(command,cwd=source,check=True)
""")
md("""
## 3 &nbsp; Read the evidence

The primary comparison uses the first three demonstrations at 15% corruption, with equal numbers of rare, alternating and third-rule histories. Random and active policies get the same budget. All models see the same chosen examples. Active uses the generative disagreement policy. Scores measure complete eight-bit answers. Bootstrap intervals resample histories after averaging training seeds.
""")
code("""
summary=json.loads((output/"SUMMARY.json").read_text(encoding="utf8"))
print("Noise / selection    Reference    Solver    Shared    Features")
for k,r in summary["transfer"].items():
    print(f"{k:18s}",*(f"{r['exact'][a]:10.2%}" for a in ("reference","context","shared","features")))
print("Primary comparison, percentage points")
for k,v in summary["transfer"]["15/fixed"].items():
    if k.startswith("vs_"):
        lo,hi=v["interval_pp"]
        print(k,round(v["delta_pp"],2), "95% interval",round(lo,2),round(hi,2))
print("Campaign checks",summary["stage2"])
""")
md("""
## 4 &nbsp; Changing teachers and correlated errors

The stream crosses eight blocks with changing histories and teacher reliability. The adaptive filter updates its beliefs using only paid replies. The static filter starts over every episode, while cumulative evidence uses no change allowance. This is a separate online test. The stress checks use persistent, whole-word or paired-bit errors.
""")
code("""
for seed,values in summary["changing_stream"].items():
    print("Stream",seed,{k:round(100*v,2) for k,v in values.items()})
for kind,values in summary["stress"].items():
    print(kind,{k:round(100*v,2) for k,v in values.items()})
print("Model",output/"XAVIER18.pt")
print("Evidence",output/"XAVIER18_RESULTS.zip")
""")
md("""
## 5 &nbsp; Try your own evidence

Edit four old pairs and up to three recent observations. Old examples may belong to different contexts. Each maps the eight bits into some new order. Remove one recent example to see the next suggested question. The confidence threshold is illustrative. These synthetic results do not demonstrate open-ended reasoning or desktop autonomy.
""")
code((root/"preview.py").read_text(encoding="utf-8-sig"))
for i,cell in enumerate(cells):
    cell.id=f"x18-{i:02}"
    if cell.cell_type=="code":compile(cell.source,cell.id,"exec")
nb.validate(book)
out=root.parent/"XAVIER18_BALAH_20M_KAGGLE.ipynb"
out.write_text(json.dumps(book,ensure_ascii=False,separators=(",",":")),encoding="utf8")
assert out.stat().st_size<900000
nb.validate(nb.read(out,as_version=4))
print(out,out.stat().st_size,sha)
with zipfile.ZipFile(root/"XAVIER18_SOURCE.zip","w",zipfile.ZIP_DEFLATED) as z:
    for name,body in files.items():z.writestr("runtime/"+name,body.encode())
    for name in ["build.py","preview.py","README.md","verify.py","PLAN.md","REPORT.md","compact.py","pack_small.py","dashboard.py","RESULTS.html"]:
        if (root/name).exists():z.write(root/name,name)
    for p in sorted((root/"tests").glob("*.py")):z.write(p,"tests/"+p.name)
