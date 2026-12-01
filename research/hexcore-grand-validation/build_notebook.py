"""Build a self-contained Kaggle notebook from immutable Git objects (works offline)."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile
from register import ELF, HEX

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SUB=HERE.relative_to(ROOT).as_posix()
PLATFORM=("anra_v5/elendril/codec.py","anra_v5/planthir/archives.py","anra_v5/planthir/custody.py",
          "anra_v5/planthir/design.py","anra_v5/planthir/execution.py","v5_training/checkpoint_lock.py","tools/elendril_v6_export.py")

def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT)

def zipped(files):
    output=io.BytesIO()
    with zipfile.ZipFile(output,"w") as archive:
        for name,data in sorted(files.items()):
            info=zipfile.ZipInfo(name,(2026,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            archive.writestr(info,data)
    return output.getvalue()

def code(source):
    return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":source.splitlines(keepends=True)}

def build_notebook(commit):
    commit=git("rev-parse",commit+"^{commit}").decode().strip()
    subprocess.run(["git","merge-base","--is-ancestor",HEX,commit],cwd=ROOT,check=True)
    files={}
    manifest={}
    def add(rev,src,dest):
        data=git("show",rev+":"+src)
        files[dest]=data
        manifest[dest]={"revision":rev,"path":src,"sha256":hashlib.sha256(data).hexdigest(),
                        "git_blob":hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()}
    for src in git("ls-tree","-r","--name-only",commit,"--",SUB).decode().splitlines():
        if Path(src).suffix in (".py",".json",".md") and not src.endswith("build_notebook.py"):
            add(commit,src,src)
    for src in ("anra/core/hexcore_state.py","training/hexcore_muon.py","training/hexcore_curator.py"):
        add(HEX,src,src)
    for src in git("ls-tree","-r","--name-only",HEX,"--","research/xfactor_discovery_007","research/c4_priorities_and_retention").decode().splitlines():
        if src.endswith((".py",".mjs",".json")) and "/checkpoints/" not in src:
            add(HEX,src,src)
    for src in PLATFORM:
        add(ELF,src,src)
    # Isolate pinned leaf modules from unrelated namespace initializers in both legacy branches.
    for p in ("anra","anra/core","training","anra_v5","anra_v5/elendril","anra_v5/planthir","v5_training"):
        files[p+"/__init__.py"]=b""
    files["SOURCE_MANIFEST.json"]=json.dumps({"implementation":commit,"hexcore":HEX,"elendril":ELF,"files":manifest},sort_keys=True).encode()
    payload=zipped(files)
    encoded=base64.b64encode(payload).decode()
    sha=hashlib.sha256(payload).hexdigest()
    bootstrap=f"""import base64, hashlib, io, json, os, pathlib, subprocess, sys, zipfile
root = pathlib.Path('/kaggle/working/hexcore_source')
payload = base64.b64decode('{encoded}')
assert hashlib.sha256(payload).hexdigest() == '{sha}'
root.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    for member in archive.infolist():
        dest = (root / member.filename).resolve()
        if root.resolve() not in dest.parents:
            raise ValueError('Invalid packaged path')
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(archive.read(member))
manifest = json.loads((root/'SOURCE_MANIFEST.json').read_text())
assert manifest['implementation'] == '{commit}'
for name,meta in manifest['files'].items():
    data = (root/name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == meta['sha256'], name
    assert hashlib.sha1(('blob '+str(len(data))).encode()+bytes([0])+data).hexdigest() == meta['git_blob'], name
campaign = root/'{SUB}'
os.environ['PYTHONPATH'] = os.pathsep.join([str(campaign),str(root)])
print('Verified',len(manifest['files']),'source objects at',manifest['implementation'])
"""
    cells=[{"cell_type":"markdown","metadata":{},"source":["# Hexcore acquisition pilot (partial campaign)\n","Owner-launched dual-T4 session. Review the available account quota before Run All. The job ledger and receipts distinguish scientific evidence, engineering checks and deferred coverage."]},
           code("SESSION_MINUTES = 660  # set to the actual owner-available minutes, maximum 720\nRESUME_ARCHIVE = None  # optional verified prior FULL.zip under /kaggle/input\n"),
           code(bootstrap),code("""args = [sys.executable,str(campaign/'campaign.py'),'--out','/kaggle/working/hexcore_results','--minutes',str(SESSION_MINUTES)]
if RESUME_ARCHIVE: args += ['--resume',str(RESUME_ARCHIVE)]
subprocess.run(args,cwd=root,check=True)
"""),code("""from IPython.display import FileLink, display
for path in sorted(pathlib.Path('/kaggle/working/hexcore_results/delivery').glob('*')):
    if path.is_file(): display(FileLink(str(path)))
""")]
    return {"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":4}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--commit",default="HEAD")
    p.add_argument("--output",type=Path,default=HERE/"HEXCORE_DUAL_T4.ipynb")
    a=p.parse_args()
    a.output.write_text(json.dumps(build_notebook(a.commit),indent=1)+"\n",encoding="utf-8")



