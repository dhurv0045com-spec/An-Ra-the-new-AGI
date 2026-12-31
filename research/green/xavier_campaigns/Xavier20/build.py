"""Reproducible offline builder. Only the Python standard library is required."""
import ast, base64, hashlib, json, lzma, sys
from pathlib import Path

here = Path(__file__).resolve().parent
repo = here.parents[3]
books = repo / "notebooks"
book = books / "XAVIER20_FULL_20M_50M_OFFLINE.ipynb"


def sources():
    baseline = books / "XAVIER19_FULL_20M_50M_OFFLINE.ipynb"
    raw = baseline.read_bytes().replace(b"\r\n", b"\n")
    manifest = json.loads((here.parent/"manifest.json").read_text())
    assert hashlib.sha256(raw).hexdigest() == manifest["Xavier19"]["sha256"]
    original = json.loads(raw)
    blobs = []
    for c in original["cells"]:
        if c["cell_type"] == "code":
            for node in ast.parse("".join(c["source"])).body:
                if isinstance(node,ast.Assign) and getattr(node.targets[0],"id","") in ("payload","encoded"):
                    blobs.append(ast.literal_eval(node.value))
    assert len(blobs)==1
    files = json.loads(lzma.decompress(base64.b85decode(blobs[0])))
    for key in ("train19.py","launch19.py"):
        files.pop(key)
    for f in sorted(here.glob("*20.py")):
        files[f.name]=f.read_text(encoding="utf-8-sig")
        # Preserve the pilot payload digest when rebuilding from a normalized checkout.
        if f.name in ("train20.py","discovery20.py"):
            files[f.name]=files[f.name].rstrip()+"\n\n"
    files["experiments/__init__.py"]=""
    for name in ("__init__","neuro_bma","continual_hbma","meta_hbma","hbma_v2","hbma","bma","routes","model","scout"):
        k=f"experiments/nova/{name}.py"
        files[k]=(repo/k).read_text(encoding="utf-8-sig")
    for key,source in files.items():
        if key.endswith(".py"):compile(source,key,"exec")
    return files,original["metadata"]


INTRO = """# Xavier 20   /   Continual reasoning lab
**Hexcore • Offline GPU campaign • 20M and 50M • 24 final models**

Choose T4 ×2 if available and run all cells. Default training time is 6 hours per GPU plus setup, validation, discovery and export. A single GPU shares that budget across six jobs. No external data or network is required.

The four branches share each foundation. They compare uniform and adaptive schedules with and without a bounded replay bank. Direct neural answers, explicit reasoning, verification, and Janus-assisted decisions are reported separately. This is a development experiment with open benchmarks. Save the results ZIP, models ZIP, CSV_TASKS.json and SKILLS.json.
"""
CONFIG = '''MODE = "full"  # "smoke" and "pilot" are shorter diagnostic runs
TRAIN_HOURS = 6.0  # 5 to 9 for full
RESUME = ""  # Optional trusted, mounted X20_full folder containing plan.json and job folders
from pathlib import Path
import sys, os, json, hashlib, subprocess, base64, lzma, zipfile
BASE = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
ROOT = BASE / ("X20_" + MODE)
'''
EXTRACT = '''
raw=lzma.decompress(base64.b85decode(payload))
if hashlib.sha256(raw).hexdigest()!=source_hash: raise ValueError("Damaged notebook payload")
SRC=BASE/("x20_runtime_"+source_hash[:12])
for name,text in json.loads(raw).items():
    path=(SRC/name).resolve()
    if SRC.resolve() not in path.parents: raise ValueError(name)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(text.encode())
print("Offline sources verified",source_hash,flush=True)
'''
RUN = '''env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1", PYTHONPATH=str(SRC))
subprocess.run([sys.executable,"-B","-u",str(SRC/"launch20.py"),str(ROOT),MODE,str(TRAIN_HOURS),RESUME],cwd=SRC,env=env,check=True)
'''
REPORT = '''assert json.loads((ROOT/"STATUS.json").read_text())["completed"]
summary=json.loads((ROOT/"SUMMARY.json").read_text())
print("Size | policy | retained | new | neural tool goals | assisted tool goals | hybrid fixed 15%")
for row in summary["means"]:
    print(row["size"],row["arm"],*(f"{row[k]:.2%}" for k in ("old_after","new_after","task_tools_reach","test_repair","hybrid_fixed_15")))
print("Download", ROOT/"XAVIER20_RESULTS.zip")
print("Keep the .pt files too. They are listed in",ROOT/"WEIGHTS.json")
'''
EXPORT = '''# Standalone export. Rerun only this cell if disk space interrupted model packaging.
import shutil
inventory=json.loads((ROOT/"WEIGHTS.json").read_text())
assert shutil.disk_usage(BASE).free > sum(r["size"] for r in inventory.values())+100_000_000, "Keep individual weights from the output folder if space is low."
archive=BASE/("XAVIER20_"+MODE.upper()+"_MODELS.zip")
tmp=archive.with_suffix(".partial")
with zipfile.ZipFile(tmp,"w",allowZip64=True) as z:
    for name,r in inventory.items():
        h=hashlib.sha256()
        with (ROOT/name).open("rb") as inp,z.open(name,"w",force_zip64=True) as out:
            for block in iter(lambda:inp.read(2**20),b""):
                h.update(block)
                out.write(block)
        if h.hexdigest()!=r["sha256"]:raise ValueError(name)
    for name in ("WEIGHTS.json","plan.json","SUMMARY.json","STATUS.json"):
        z.write(ROOT/name,name)
    for f in SRC.rglob("*.py"):z.write(f,"runtime/"+f.relative_to(SRC).as_posix())
tmp.replace(archive)
print("Model bundle",archive,archive.stat().st_size)
'''


def build():
    files,meta=sources()
    raw=json.dumps(files,sort_keys=True,separators=(",",":")).encode()
    blob=base64.b85encode(lzma.compress(raw,preset=7)).decode()
    payload=f"source_hash={hashlib.sha256(raw).hexdigest()!r}\npayload={blob!r}\n"+EXTRACT
    # Run outside the training subtree so diagnostics never invalidate a resume digest.
    field=(here/"field.py").read_text(encoding="utf-8-sig")+"\n"
    field_cell=("# Temporary CSV workflow tests. Save the separate CSV_TASKS.json receipt.\n"
                "field_source="+repr(field)+"\n"
                "subprocess.run([sys.executable,'-B','-u','-c',field_source,str(ROOT)],cwd=SRC,env=env,check=True)\n")
    skills=(here/"skills.py").read_text(encoding="utf-8-sig")+"\n"
    skill_cell=("# Separate bounded symbolic memory. Save the SKILLS.json receipt.\n"
                "skill_source="+repr(skills)+"\n"
                "subprocess.run([sys.executable,'-B','-u','-c',skill_source,str(ROOT)],cwd=SRC,env=env,check=True)\n")
    cells=[]
    for name,body in [("intro",INTRO),("config",CONFIG),("unpack",payload),("train",RUN),("summary",REPORT),("models",EXPORT),("csv-lab",field_cell),("skills-lab",skill_cell)]:
        c=dict(cell_type="code",source=body.splitlines(True),id=name,metadata={})
        if name=="intro":c["cell_type"]="markdown"
        else:c.update(execution_count=None,outputs=[])
        cells.append(c)
    out=json.dumps(dict(nbformat=4,nbformat_minor=5,metadata=meta,cells=cells),ensure_ascii=True,indent=1).encode()+b"\n"
    if len(out)>=900000:raise RuntimeError("Notebook size budget exceeded")
    book.write_bytes(out)
    print(book,len(files),len(out),hashlib.sha256(out).hexdigest())


if __name__=="__main__":build()
