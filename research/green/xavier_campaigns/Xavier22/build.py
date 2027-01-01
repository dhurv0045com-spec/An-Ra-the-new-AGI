"""X22 offline bundle. Pin X21 and Neon through the existing X21 builder."""
import base64,hashlib,json,lzma,runpy
from pathlib import Path

here = Path(__file__).resolve().parent
prior = here.parent/"Xavier21"
up = runpy.run_path(str(prior/"build.py"))
book = up["book"].with_name("XAVIER22_MATCHED_20M_50M_OFFLINE.ipynb")


def sources():
    files,meta = up["sources"]()
    for f in sorted(here.glob("*22.py")):
        files[f.name] = f.read_text(encoding="utf-8-sig")
    files["paired_stats.py"] = (prior/"curate.py").read_text(encoding="utf8").split("def main(")[0]
    for name in ("field21.py","skills21.py","neon21.py"):
        files[name] = (files[name].replace("from train21 import","from train22 import")
                       .replace("x21-","x22-").replace("/x21/","/x22/").replace('name/"x21"','name/"x22"'))
    for key,val in files.items():
        if key.endswith(".py"):
            compile(val,key,"exec")
    return files,meta


INTRO = """# Xavier 22   /   What does the transformer actually learn?
**20M and 50M • Offline • Choose dual T4 GPUs and run all**

Full trains three matched Xavier 22 pairs plus one Xavier 21 control pair. Each path processes 3,840,000 examples in 80,000 optimizer updates. Allow roughly 8–11 hours on two T4s, with possible continuation if the session expires. A single GPU has twice the work. Runtime is an estimate.

Compare the structured readout, transformer with internal evidence, and transformer with the new evidence removed. Keep the separate planner and calibration diagnostics distinct. These are open development tasks.

Download **XAVIER22_FULL_MODELS.zip** including the results archive. Keep X22_full for recovery if interrupted. The smaller X22_full/XAVIER22_RESULTS.zip is sufficient for analysis.
"""
REPORT = '''assert json.loads((ROOT/"STATUS.json").read_text())["completed"]
summary=json.loads((ROOT/"SUMMARY.json").read_text())
print("Matched updates",json.loads((ROOT/"plan.json").read_text())["steps"][1::2],"and final")
for r in summary["means"]:
    for k in ("standard","backbone","plain"):
        print(r["size"],"M",k,[f"{v:.2%}" for v in r[k]])
    print("Fresh last / selected",f'{r["fresh"]:.2%}',f'{r["protected"]:.2%}')
for r in summary["comparisons"]:
    print(r["recipe"],r["seed"],"50M minus 20M",r["delta50minus20"],"stage 2",r["stage2"])
print(summary["coverage_summary"],summary["warnings"])
print(ROOT/"XAVIER22_RESULTS.zip")
'''


def build():
    files,meta = sources()
    raw = json.dumps(files,sort_keys=True,separators=(",",":")).encode()
    blob = base64.b85encode(lzma.compress(raw,preset=7)).decode()
    unpack = up["up"]["EXTRACT"].replace("x20_","x22_")
    payload = f"source_hash={hashlib.sha256(raw).hexdigest()!r}\npayload={blob!r}\n"+unpack
    export = up["up"]["EXPORT"].replace("XAVIER20_","XAVIER22_").replace('"STATUS.json"):','"STATUS.json","XAVIER22_RESULTS.zip"):')
    config = up["CONFIG"].replace("X21_","X22_")
    run = up["RUN"].replace("launch21.py","launch22.py")
    repair = (here/"repair.py").read_text(encoding="utf8")
    compile(repair,"repair.py","exec")
    fallback = (here/"fallback.py").read_text(encoding="utf8")
    compile(fallback,"fallback.py","exec")
    demo = (here/"predict.py").read_text(encoding="utf8")
    compile(demo,"predict.py","exec")
    consolidate = ("# Train a separate tool head from existing demonstrations, then verify cold replay.\n"
                   "(ROOT/'predict.py').write_bytes("+repr(demo)+".encode())\n"
                   "(ROOT/'fallback.py').write_bytes("+repr(fallback)+".encode())\n"
                   "repair_source="+repr(repair)+"\n"
                   "(ROOT/'repair.py').write_bytes(repair_source.encode())\n"
                   "subprocess.run([sys.executable,'-B','-u',str(ROOT/'repair.py'),str(ROOT)],cwd=SRC,env=env,check=True)\n")
    export = export.replace('"XAVIER22_RESULTS.zip"):', '"XAVIER22_RESULTS.zip","repair.py","fallback.py","predict.py"):')
    cells = []
    for name,body in (("intro",INTRO),("config",config),("unpack",payload),("train",run),("report",REPORT),("consolidate",consolidate),("models",export)):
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
